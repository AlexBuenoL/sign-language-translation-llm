"""
Stage 5: MedDialog Catalan translations -> synthetic Sign2Text training pairs (stitched canonical 3D pose, ca).

  data/meddialog_ca_shard_{0,1}_of_2.jsonl   (synthetic/translate.py: {id, row_idx, speaker, en, ca})
    --text filter: empty / untranslated (ca == en) / outside 3..35 words / duplicate normalized ca-->
    --seeded shuffle (the first N kept rows are spread over all dialogues; larger runs process a superset)-->
    --T2G: fine-tuned M2M100 (models/m2m_t2g, src_lang ca, forced BOS __lsc__), batched beam search, bf16/fp16;
      cached + resumable in data/meddialog_t2g_cache.jsonl-->
    --gate: >= 0.85 of the predicted glosses have a split=="train" clip, >= 3 stitched lemmas-->
    --signer-anchored, train-split-only clip selection (stitching/selection.py; deterministic per-row rng, anchor
      sampled uniformly among the signers covering >= anchor_slack x the best signer's lemma count)-->
    --interp_butterworth stitching--> (T, 76, 3) float32 canonical (shoulder widths), kept if 15 <= T <= 512

Outputs:  data/lsc_upf_poses_3d/meddialog_stitched/shard_<id_number // 10000:03d>/<id>.npy
          data/meddialog_stitched[_50k].json   (JSON list, one row per line; loadable by s2t.data.load_manifest)
          data/meddialog_stitched[_50k].funnel.json   (filtering funnel + selection statistics)
Usage (cluster):  sbatch slurm/synthetic/generate.sh --max_kept 50000
Local check:      python -m lsc_slt.synthetic.generate --dry_run --base_dir .
Design notes:     docs/synthetic_data.md
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.clip_bank import ClipBank
from lsc_slt.stitching.config import StitchConfig
from lsc_slt.stitching.metrics import rnd
from lsc_slt.stitching.pipeline import stitch_glosses
from lsc_slt.stitching.selection import choose_anchor, resolve_tokens
from lsc_slt.synthetic.t2g_cache import T2GDecoder, check_cache_meta, ensure_cache_meta, read_cache
from lsc_slt.synthetic.translate import append_records
from lsc_slt.t2g.inference import resolve_t2g_checkpoint, to_gloss_tokens
from lsc_slt.utils.io import load_json
from lsc_slt.utils.paths import BASE_DIR

MODE = "interp_butterworth"
SOURCE = "meddialog_t2g_stitched"
DEFAULT_INPUTS = ["data/meddialog_ca_shard_0_of_2.jsonl", "data/meddialog_ca_shard_1_of_2.jsonl"]
DEFAULT_CACHE = "data/meddialog_t2g_cache.jsonl"
POSE_SUBDIR = "data/lsc_upf_poses_3d/meddialog_stitched"
FILES_PER_SHARD = 10000

# --------------------------------------------------------------------------- #
# Input loading + text pre-filter
# --------------------------------------------------------------------------- #
def id_num(rid: str) -> int:
    """'meddialog_0001234' -> 1234."""
    tail = rid.rsplit("_", 1)[-1]
    assert tail.isdigit(), f"unexpected id {rid!r}"
    return int(tail)


def norm_ca(s: str) -> str:
    """Dedup key: NFC, lowercase, punctuation -> space (Unicode-aware: keeps à, é, ç, ï), collapsed whitespace."""
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a translation shard. An unparsable *last* line (shard still being written / killed) is skipped."""
    rows, bad = [], []
    with open(path, encoding="utf-8") as f:
        for k, line in enumerate(f):
            if not line.strip():
                continue
            if bad:
                raise ValueError(f"{path}: corrupt line {bad[0] + 1} is not the last line")
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad.append(k)
    if bad:
        print(f"WARNING: {path}: skipped a truncated last line ({bad[0] + 1})")
    return rows


def load_inputs(paths: list[Path]) -> list[dict]:
    """Rows of all translation shards."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        sys.exit(f"Missing input shard(s): {missing}")
    rows = []
    for p in paths:
        part = read_jsonl(p)
        print(f"Loaded {len(part):,} rows from {p}")
        rows += part
    return rows


def text_filter(raw_rows: list[dict], args: argparse.Namespace) -> tuple[list[dict], Counter]:
    """-> (rows in processing order, Counter funnel). Rows are deduplicated in id order (first id wins) and then
    shuffled with --seed (--order shuffle) or kept in id order (--order id)."""
    f = Counter(input=len(raw_rows))
    by_id = {}
    for r in raw_rows:
        if r["id"] in by_id:
            f["drop_duplicate_id"] += 1
            continue
        by_id[r["id"]] = r
    if f["drop_duplicate_id"]:
        print(f"WARNING: {f['drop_duplicate_id']} rows repeat an id already seen (first one kept)")
    out, seen = [], set()
    for r in sorted(by_id.values(), key=lambda r: id_num(r["id"])):    # restores the sentence order of synthetic/prepare_sentences.py
        ca, en = (r.get("ca") or "").strip(), (r.get("en") or "").strip()
        if not ca:
            f["drop_empty"] += 1
            continue
        if ca.lower() == en.lower():
            f["drop_untranslated"] += 1
            continue
        if not args.min_words <= len(ca.split()) <= args.max_words:
            f["drop_length"] += 1
            continue
        key = norm_ca(ca)
        if key in seen:
            f["drop_duplicate_ca"] += 1
            continue
        seen.add(key)
        out.append({**r, "ca": ca})
    f["text_filtered"] = len(out)
    if args.order == "shuffle":
        perm = np.random.default_rng(args.seed).permutation(len(out))
        out = [out[i] for i in perm]
    return out, f

# --------------------------------------------------------------------------- #
# Clip bank, anchor sampling, stitching
# --------------------------------------------------------------------------- #
def build_bank(base: str | Path, cfg: StitchConfig, synthetic_missing: bool) -> tuple[ClipBank, set[str]]:
    """-> (train-only ClipBank, set of the pose_path of every split=="train" clip) for the leak check."""
    manifest = load_json(Path(base) / "data" / "raw_gloss_to_poses.json")
    bank = ClipBank(base, cfg, manifest, synthetic_missing=synthetic_missing)
    train_paths = {c["pose_path"] for clips in manifest.values() for c in clips if c["split"] == "train"}
    assert all(c["split"] == "train" for cs in bank.by_lemma.values() for c in cs), "bank holds non-train clips"
    return bank, train_paths


def sample_anchor(lemmas: list[str], bank: ClipBank, rng: np.random.Generator, slack: float) -> str | None:
    """Anchor signer drawn uniformly among the signers whose train clips cover >= slack x the lemma count of the
    best-covering signer (spreads synthetic sentences over bodies / handedness). slack >= 1: the existing rule
    (best signer; rng only breaks ties)."""
    if slack >= 1.0:
        return choose_anchor(lemmas, bank, rng)
    cov = Counter()
    for lemma in set(lemmas):
        cov.update(bank.any_signers[lemma])
    if not cov:
        return None
    thr = slack * max(cov.values()) - 1e-9
    eligible = sorted(s for s, n in cov.items() if n >= thr)
    return eligible[int(rng.integers(len(eligible)))]


def shard_rel_path(rid: str) -> str:
    """Pose file of a row, relative to the base directory (10,000 files per folder)."""
    return f"{POSE_SUBDIR}/shard_{id_num(rid) // FILES_PER_SHARD:03d}/{rid}.npy"


def save_pose(path: Path, poses: np.ndarray, overwrite: bool) -> bool:
    """tmp + atomic replace; an identical existing file is left alone (as in stitching/generate_train.py). -> True if written."""
    if not overwrite and path.exists() and np.array_equal(np.load(path), poses):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, poses)
    tmp.replace(path)
    return True


def write_manifest(path: Path, rows: list[dict]) -> None:
    """JSON list with one compact object per line (stays manageable at ~1.9M rows), written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("[\n")
        f.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n]\n")
    tmp.replace(path)


def default_manifest_name(max_kept: int | None) -> str:
    """meddialog_stitched[_<N/1000>k].json."""
    if not max_kept:
        return "meddialog_stitched.json"
    return f"meddialog_stitched_{max_kept // 1000}k.json" if max_kept % 1000 == 0 else f"meddialog_stitched_{max_kept}.json"


def _pct(v, q):
    return round(float(np.percentile(v, q)), 1) if len(v) else None


def generate(args: argparse.Namespace, rows: list[dict], ftext: Counter, bank: ClipBank, train_paths: set[str],
             out_base: Path, cache_path: Path, make_decoder: Callable[[], Callable[[list[dict]], list[str]]],
             want_meta: dict, manifest_path: Path) -> dict:
    """Chunked T2G (cached) -> gates -> stitching -> .npy + manifest + funnel. Returns the funnel dict."""
    cfg = bank.cfg
    t0 = time.time()
    meta_path = cache_path.with_name(cache_path.stem + ".meta.json")
    cache = read_cache(cache_path)
    check_cache_meta(meta_path, want_meta, bool(cache))
    print(f"T2G cache {cache_path}: {len(cache):,} decoded rows")

    decoder = None
    drops, oov_tok, oov_why = Counter(), Counter(), Counter()
    anchors, levels = Counter(), Counter()
    n_proc = n_tok = n_oov = n_hits = n_decoded = n_written = n_clips = n_from_anchor = 0
    out_rows, covs, frames = [], [], []
    stop = "input exhausted"
    max_kept = args.max_kept or None
    for c0 in range(0, len(rows), args.chunk_size):
        if max_kept and len(out_rows) >= max_kept:
            break
        chunk = rows[c0:c0 + args.chunk_size]
        todo = [r for r in chunk if (cache.get(r["id"]) or {}).get("ca") != r["ca"]]
        n_hits += len(chunk) - len(todo)
        if todo:
            if decoder is None:
                decoder = make_decoder()
                ensure_cache_meta(meta_path, want_meta, decoder.dtype_name)
            recs = []
            for r, dec in zip(todo, decoder(todo)):
                toks = to_gloss_tokens(dec)
                lem, oov = resolve_tokens(toks, bank)
                recs.append({"id": r["id"], "ca": r["ca"], "t2g": dec, "n_glosses": len(toks), "n_lemmas": len(lem),
                             "coverage": rnd((len(toks) - len(oov)) / len(toks)) if toks else 0.0})
            append_records(str(cache_path), recs)          # append + fsync: a crash loses at most this chunk
            cache.update((x["id"], x) for x in recs)
            n_decoded += len(recs)

        for r in chunk:
            if max_kept and len(out_rows) >= max_kept:
                stop = f"max_kept={max_kept} reached"
                break
            n_proc += 1
            rid = r["id"]
            tokens = to_gloss_tokens(cache[rid]["t2g"])
            if not tokens:
                drops["empty_t2g"] += 1
                continue
            lemmas, oov = resolve_tokens(tokens, bank)
            n_tok += len(tokens)
            n_oov += len(oov)
            oov_tok.update(oov)
            oov_why.update(why for _, why in oov)
            cov = (len(tokens) - len(oov)) / len(tokens)
            if cov < args.min_coverage:
                drops["coverage"] += 1
                continue
            if len(lemmas) < args.min_glosses:
                drops["min_glosses"] += 1
                continue
            rng = np.random.default_rng([args.seed, id_num(rid)])    # per row: independent of processing order
            anchor = sample_anchor(lemmas, bank, rng, args.anchor_slack)
            out = stitch_glosses(tokens, bank, mode=MODE, cfg=cfg, rng=rng, anchor=anchor)
            if out["coverage"] < args.min_coverage or len(out["lemmas"]) < args.min_glosses:
                drops["degenerate"] += 1                             # degenerate clips became OOV
                continue
            poses = out["poses"]
            T = len(poses)
            if not args.min_frames <= T <= args.max_frames:
                drops["frames"] += 1
                continue
            assert poses.ndim == 3 and poses.shape[1:] == (N_KP, 3) and poses.dtype == np.float32, poses.shape
            assert np.isfinite(poses).all(), f"NaN/inf in stitched {rid}"
            for c in out["clips"]:                                   # independent leak check
                assert c["pose_path"] in train_paths, f"leak: {rid} uses non-train clip {c['pose_path']}"
                levels[c["level"]] += 1
                n_from_anchor += c["signer"] == out["anchor_signer"]
            n_clips += len(out["clips"])
            anchors[out["anchor_signer"]] += 1
            rel = shard_rel_path(rid)
            n_written += save_pose(out_base / rel, poses, args.overwrite)
            covs.append(out["coverage"])
            frames.append(T)
            out_rows.append({
                "id": rid, "sentence_idx": -id_num(rid), "row_idx": r.get("row_idx"), "speaker": r.get("speaker"),
                "en": r.get("en"), "ca": r["ca"], "lsc": " ".join(tokens), "split": "train", "source": SOURCE,
                "mode": MODE, "canonical": True, "pose_path": rel, "num_frames": T, "fps": cfg.fps,
                "coverage": rnd(out["coverage"]), "oov": out["oov"], "lemmas": out["lemmas"],
                "anchor_signer": out["anchor_signer"]})
        rate = f", T2G {decoder.n / decoder.seconds:.1f} sent/s" if decoder and decoder.seconds else ""
        print(f"  rows {min(c0 + len(chunk), len(rows)):,}/{len(rows):,}: processed {n_proc:,}, kept {len(out_rows):,}"
              f", decoded {n_decoded:,} (cache hits {n_hits:,}){rate}, {time.time() - t0:.0f}s, "
              f"{bank.n_loaded} clips loaded", flush=True)

    write_manifest(manifest_path, out_rows)
    gates = {"t2g_processed": n_proc, "drop_empty_t2g": drops["empty_t2g"],
             f"drop_coverage_lt_{args.min_coverage}": drops["coverage"],
             f"drop_lemmas_lt_{args.min_glosses}": drops["min_glosses"],
             "drop_degenerate_clips": drops["degenerate"],
             f"drop_frames_outside_{args.min_frames}_{args.max_frames}": drops["frames"], "kept": len(out_rows)}
    assert n_proc == sum(drops.values()) + len(out_rows), "funnel does not add up"
    funnel = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "t2g_meta": want_meta,
        "text": {k: ftext[k] for k in ("input", "drop_duplicate_id", "drop_empty", "drop_untranslated",
                                       "drop_length", "drop_duplicate_ca", "text_filtered")},
        "gates": gates, "stop_reason": stop,
        "t2g": {"decoded_this_run": n_decoded, "cache_hits": n_hits,
                "sent_per_s": round(decoder.n / decoder.seconds, 1) if decoder and decoder.seconds else None},
        "kept": {"n": len(out_rows), "coverage_mean": rnd(np.mean(covs)) if covs else None,
                 "frames_mean": round(float(np.mean(frames)), 1) if frames else None,
                 "frames_p50": _pct(frames, 50), "frames_p95": _pct(frames, 95),
                 "frames_min": min(frames, default=None), "frames_max": max(frames, default=None),
                 "npy_written": n_written},
        "selection": {"anchor_signers": dict(anchors.most_common()), "pool_levels": dict(levels),
                      "frac_clips_from_anchor": rnd(n_from_anchor / max(n_clips, 1)), "n_clips": n_clips},
        "oov_processed_rows": {"token_coverage": rnd((n_tok - n_oov) / max(n_tok, 1)), "n_tokens": n_tok,
                               "oov_by_reason": dict(oov_why),
                               "top_oov": [[t, why, k] for (t, why), k in oov_tok.most_common(30)]},
        "manifest": str(manifest_path), "runtime_s": round(time.time() - t0, 1)}
    funnel_path = manifest_path.with_name(manifest_path.stem + ".funnel.json")
    funnel_path.write_text(json.dumps(funnel, ensure_ascii=False, indent=2), encoding="utf-8")
    print_funnel(funnel, manifest_path, funnel_path)
    return funnel


def print_funnel(fn: dict, manifest_path: Path, funnel_path: Path) -> None:
    """Print the filtering funnel and the selection statistics."""
    t, g, k = fn["text"], fn["gates"], fn["kept"]
    lines = [("input rows (all shards)", t["input"])]
    lines += [(f"  - {name}", t[key]) for name, key in (
        ("repeated id", "drop_duplicate_id"), ("empty translation", "drop_empty"),
        ("untranslated (ca == en)", "drop_untranslated"), ("word count out of range", "drop_length"),
        ("duplicate normalized ca", "drop_duplicate_ca"))]
    lines += [("= text-filtered", t["text_filtered"]), (f"T2G-processed ({fn['stop_reason']})", g["t2g_processed"])]
    lines += [(f"  - {key[5:]}", v) for key, v in g.items() if key.startswith("drop_")]
    lines += [("= stitched kept", g["kept"])]
    print("\nFiltering funnel:")
    for name, v in lines:
        print(f"  {name:42s} {v:>12,}")
    print(f"Kept: mean coverage {k['coverage_mean']}, frames mean {k['frames_mean']} / p50 {k['frames_p50']} / "
          f"p95 {k['frames_p95']}; {k['npy_written']:,} .npy written")
    print(f"Anchor signers: {fn['selection']['anchor_signers']}; clips from anchor "
          f"{fn['selection']['frac_clips_from_anchor']}; pool levels {fn['selection']['pool_levels']}")
    print(f"T2G: {fn['t2g']}; OOV token coverage of processed rows {fn['oov_processed_rows']['token_coverage']}")
    print(f"Wrote {manifest_path} and {funnel_path} ({fn['runtime_s']:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS, help="Translation shards (relative to base_dir).")
    ap.add_argument("--min_words", type=int, default=3)
    ap.add_argument("--max_words", type=int, default=35)
    ap.add_argument("--order", choices=["shuffle", "id"], default="shuffle",
                    help="Processing order after dedup: seeded shuffle (default) or numeric id order.")
    ap.add_argument("--seed", type=int, default=42, help="Shuffle seed and per-row stitching rng seed.")
    ap.add_argument("--t2g_ckpt", default=None, help="Default: best checkpoint under <base_dir>/models/m2m_t2g.")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="auto: bf16 on Ampere+, fp16 on older GPUs, fp32 on CPU.")
    ap.add_argument("--chunk_size", type=int, default=4096, help="Rows decoded (and fsync'd to the cache) per step.")
    ap.add_argument("--t2g_cache", default=DEFAULT_CACHE, help="T2G cache JSONL (relative to base_dir).")
    ap.add_argument("--min_coverage", type=float, default=0.85,
                    help="Min fraction of predicted glosses with a split=='train' clip.")
    ap.add_argument("--min_glosses", type=int, default=3, help="Min number of stitched (in-vocabulary) lemmas.")
    ap.add_argument("--min_frames", type=int, default=15)
    ap.add_argument("--max_frames", type=int, default=512)
    ap.add_argument("--max_kept", type=int, default=None, help="Stop after N kept sequences (default: all).")
    ap.add_argument("--anchor_slack", type=float, default=0.9,
                    help="Anchor signer drawn among signers covering >= slack x the best signer's lemmas "
                         "(1.0 = the existing best-signer rule).")
    ap.add_argument("--manifest", default=None,
                    help="Output manifest (relative to base_dir). Default data/meddialog_stitched[_<N/1000>k].json")
    ap.add_argument("--overwrite", action="store_true", help="Rewrite .npy files even if unchanged.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Built-in rows, dummy T2G, real stitching (synthetic skeletons); writes to a temp dir only.")
    args = ap.parse_args()
    assert 0 < args.min_coverage <= 1 and args.min_glosses >= 1 and 1 <= args.min_frames <= args.max_frames
    assert 0 <= args.anchor_slack and args.chunk_size >= 1
    if args.dry_run:
        from lsc_slt.synthetic.dry_run import dry_run  # imports this module
        return dry_run(args)

    base = Path(args.base_dir)
    rel = lambda p: Path(p) if Path(p).is_absolute() else base / p   # noqa: E731
    t0 = time.time()
    ckpt = Path(args.t2g_ckpt) if args.t2g_ckpt else resolve_t2g_checkpoint(base)[0]
    want = {"ckpt": str(Path(ckpt).resolve()), "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens}
    cache_path = rel(args.t2g_cache)
    manifest_path = rel(args.manifest or f"data/{default_manifest_name(args.max_kept)}")
    print(f"T2G checkpoint: {want['ckpt']}\nManifest: {manifest_path}")

    rows, ftext = text_filter(load_inputs([rel(p) for p in args.inputs]), args)
    print(f"Text filter: {dict(ftext)} ({time.time() - t0:.0f}s)")
    bank, train_paths = build_bank(base, StitchConfig(), synthetic_missing=False)
    generate(args, rows, ftext, bank, train_paths, base, cache_path, lambda: T2GDecoder(ckpt, args), want,
             manifest_path)


if __name__ == "__main__":
    main()
