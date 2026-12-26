"""Stage 5, step 1: translate MedDialog English sentences to Catalan with vLLM (GPU).

Model: BSC-LT/salamandraTA-7b-instruct (v3), greedy decoding. Its ~15.5 GB of bf16 weights
leave no KV-cache room on one 16 GB GPU, so the default is --tensor_parallel_size 2.

Input : data/meddialog_en_sentences.jsonl   (from synthetic/prepare_sentences.py)
Output: data/meddialog_ca_shard_{shard_id}_of_{num_shards}.jsonl, one line per sentence:
    {"id": "meddialog_0000001", "row_idx": 0, "speaker": "patient", "en": "...", "ca": "..."}

Sharding: row i goes to shard (i % num_shards). Crash-safe: output is appended and fsync'd
after every chunk; re-running the same command skips ids already translated (a truncated last
line from a kill is repaired). Rows whose translation is empty are written with "ca": "" so
they count as done; the downstream stage filters them.

    python -m lsc_slt.synthetic.translate --dry_run                      # no model, prints 5 prompts
    python -m lsc_slt.synthetic.translate --max_samples 2000             # benchmark / smoke test
    sbatch --array=0-1 slurm/synthetic/translate.sh --num_shards 2      # 2 parallel 2-GPU jobs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from typing import TYPE_CHECKING

from lsc_slt.utils.paths import BASE_DIR

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

MODEL = "BSC-LT/salamandraTA-7b-instruct"
USER_TEMPLATE = "Translate the following text from English into Catalan.\nEnglish: {en} \nCatalan: "  # trailing spaces are required

BUILTIN_SAMPLES = [
    "I have had a headache for three days.",
    "Take paracetamol twice a day after food.",
    "Should I give my son antibiotics or just wait and watch?",
    "Please get an ECG done and consult a cardiologist.",
    "The pain gets worse when I climb the stairs.",
    "Is there anything I can do to reduce the swelling?",
    "You should drink plenty of water and take some rest.",
    "How long should I continue this medication?",
]


def build_messages(en: str) -> list[dict[str, str]]:
    """Chat messages of the SalamandraTA translation prompt."""
    return [{"role": "system", "content": ""}, {"role": "user", "content": USER_TEMPLATE.format(en=en)}]


def build_prompt(tokenizer: PreTrainedTokenizerBase | StandInTokenizer, en: str) -> str:
    """Rendered chat prompt of one sentence."""
    return tokenizer.apply_chat_template(build_messages(en), tokenize=False, add_generation_prompt=True)


class StandInTokenizer:
    """ChatML rendering for --dry_run when the real tokenizer is not available (display only)."""
    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False,
                            add_generation_prompt: bool = True) -> str:
        """ChatML text, as rendered by the real tokenizer."""
        assert not tokenize
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def load_rows(path: str) -> list[dict]:
    """Rows of the English sentence file."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def select_shard(rows: list[dict], num_shards: int, shard_id: int) -> list[dict]:
    """Every num_shards-th row, starting at shard_id."""
    assert num_shards >= 1 and 0 <= shard_id < num_shards, f"bad shard {shard_id}/{num_shards}"
    return [r for i, r in enumerate(rows) if i % num_shards == shard_id]


def clean_ca(text: str) -> str:
    """Translation with collapsed whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def read_done_ids(path: str) -> set[str]:
    """Ids already in `path`. A truncated/corrupt last line (killed mid-write) is cut off the file."""
    done = set()
    if not os.path.exists(path):
        return done
    good_bytes = 0
    with open(path, "rb") as f:
        for raw in f:
            try:
                rec = json.loads(raw.decode("utf-8"))
                assert raw.endswith(b"\n")
                done.add(rec["id"])
            except (ValueError, AssertionError, KeyError):
                break
            good_bytes += len(raw)
    if good_bytes != os.path.getsize(path):
        print(f"Repairing {path}: truncating {os.path.getsize(path) - good_bytes} trailing bytes")
        with open(path, "r+b") as f:
            f.truncate(good_bytes)
    return done


def append_records(path: str, records: list[dict]) -> None:
    """Append JSON lines and fsync, so a crash loses at most the current chunk."""
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        f.flush()
        os.fsync(f.fileno())


def dry_run(args: argparse.Namespace) -> None:
    """Print the prompts of 5 sentences and check sharding and resume; no model is loaded."""
    try:  # real tokenizer if transformers + cached/hub access happen to be available
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        print(f"[dry_run] using real tokenizer for {args.model}")
    except Exception as e:
        tok = StandInTokenizer()
        print(f"[dry_run] real tokenizer unavailable ({type(e).__name__}); using ChatML stand-in (display only)")

    if os.path.exists(args.input):
        rows = load_rows(args.input)
    else:
        print(f"[dry_run] {args.input} not found; using built-in samples")
        rows = [{"id": f"meddialog_{i:07d}", "row_idx": i, "speaker": "patient", "en": s}
                for i, s in enumerate(BUILTIN_SAMPLES, 1)]
    shard = select_shard(rows, args.num_shards, args.shard_id)
    if args.max_samples:
        shard = shard[:args.max_samples]
    out_path = os.path.join(args.output_dir, f"meddialog_ca_shard_{args.shard_id}_of_{args.num_shards}.jsonl")
    print(f"[dry_run] input rows: {len(rows):,} | shard {args.shard_id}/{args.num_shards}: {len(shard):,} rows "
          f"| already done: {len(read_done_ids(out_path)):,} | output: {out_path}")
    print(f"[dry_run] tensor_parallel_size={args.tensor_parallel_size} dtype={args.dtype} "
          f"gpu_memory_utilization={args.gpu_memory_utilization} max_tokens={args.max_tokens} chunk_size={args.chunk_size}")

    for r in shard[:5]:
        print("  PROMPT:", repr(build_prompt(tok, r["en"])))

    # --- invariants ---
    for r in shard[:5]:
        msgs = build_messages(r["en"])
        assert msgs[0] == {"role": "system", "content": ""}
        assert msgs[1]["content"] == f"Translate the following text from English into Catalan.\nEnglish: {r['en']} \nCatalan: "
        assert msgs[1]["content"].endswith("Catalan: ") and f"{r['en']} \nCatalan" in msgs[1]["content"]
        assert repr(r["en"] + " \nCatalan: ")[1:-1] in repr(build_prompt(tok, r["en"]))
    parts = [select_shard(rows, 3, k) for k in range(3)]
    ids = [r["id"] for p in parts for r in p]
    assert len(ids) == len(set(ids)) == len(rows), "shards must be disjoint and complete"
    with tempfile.TemporaryDirectory() as d:  # resume + truncated-line repair
        p = os.path.join(d, "x.jsonl")
        append_records(p, [{"id": "a", "ca": "x"}, {"id": "b", "ca": "y"}])
        with open(p, "ab") as f:
            f.write(b'{"id": "c", "ca": "tru')
        assert read_done_ids(p) == {"a", "b"}
        assert open(p, "rb").read().endswith(b"}\n")
    assert clean_ca("  hola\n\n  món \t") == "hola món"
    print("\nDRY RUN OK (no model loaded, nothing written)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--input", default=None, help="default: <base_dir>/data/meddialog_en_sentences.jsonl")
    ap.add_argument("--output_dir", default=None, help="default: <base_dir>/data")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tensor_parallel_size", type=int, default=2)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"],
                    help="float16 on V100/T4, bfloat16 on Ampere/Ada")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=1024, help="prompts are short; keeps KV reservation small")
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=2048)
    ap.add_argument("--max_samples", type=int, default=None, help="only the first N rows of this shard")
    ap.add_argument("--dry_run", action="store_true", help="print 5 prompts + run invariants; no model, no writes")
    args = ap.parse_args()
    args.input = args.input or os.path.join(args.base_dir, "data", "meddialog_en_sentences.jsonl")
    args.output_dir = args.output_dir or os.path.join(args.base_dir, "data")

    if args.dry_run:
        return dry_run(args)

    rows = select_shard(load_rows(args.input), args.num_shards, args.shard_id)
    if args.max_samples:
        rows = rows[:args.max_samples]
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"meddialog_ca_shard_{args.shard_id}_of_{args.num_shards}.jsonl")
    done = read_done_ids(out_path)
    pending = [r for r in rows if r["id"] not in done]
    print(f"Shard {args.shard_id}/{args.num_shards}: {len(rows):,} rows, {len(done):,} already done, "
          f"{len(pending):,} pending -> {out_path}", flush=True)
    if not pending:
        print("Nothing to do.")
        return

    from vllm import LLM, SamplingParams  # lazy: only needed on the real path
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size, dtype=args.dtype,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len)
    tokenizer = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    t0, n_done, n_empty, n_trunc = time.time(), 0, 0, 0
    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start:start + args.chunk_size]
        outs = llm.generate([build_prompt(tokenizer, r["en"]) for r in chunk], sp, use_tqdm=False)
        records = []
        for r, o in zip(chunk, outs):
            comp = o.outputs[0]
            ca = clean_ca(comp.text)
            n_empty += not ca
            n_trunc += comp.finish_reason == "length"
            records.append({"id": r["id"], "row_idx": r["row_idx"], "speaker": r["speaker"], "en": r["en"], "ca": ca})
        append_records(out_path, records)
        n_done += len(chunk)
        el = time.time() - t0
        print(f"[{n_done:,}/{len(pending):,}] {n_done / el:.1f} sent/s | elapsed {el / 60:.1f} min "
              f"| empty {n_empty} | hit max_tokens {n_trunc}", flush=True)
    print(f"Done. Wrote {n_done:,} translations -> {out_path}")


if __name__ == "__main__":
    main()
