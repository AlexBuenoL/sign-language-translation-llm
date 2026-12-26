"""
Stage 5: MedDialog Catalan translations -> synthetic Sign2Text training pairs (stitched canonical 3D pose, ca).

  data/meddialog_ca_shard_{0,1}_of_2.jsonl   (11_translate_meddialog_vllm.py: {id, row_idx, speaker, en, ca})
    --text filter: empty / untranslated (ca == en) / outside 3..35 words / duplicate normalized ca-->
    --seeded shuffle (the first N kept rows are spread over all dialogues; larger runs process a superset)-->
    --T2G: fine-tuned M2M100 (models/m2m_t2g, src_lang ca, forced BOS __lsc__), batched beam search, bf16/fp16;
      cached + resumable in data/meddialog_t2g_cache.jsonl-->
    --gate: >= 0.85 of the predicted glosses have a split=="train" clip, >= 3 stitched lemmas-->
    --signer-anchored, train-split-only clip selection (8_stitch_and_eval.py; deterministic per-row rng, anchor
      sampled uniformly among the signers covering >= anchor_slack x the best signer's lemma count)-->
    --interp_butterworth stitching--> (T, 76, 3) float32 canonical (shoulder widths), kept if 15 <= T <= 512

Outputs:  data/lsc_upf_poses_3d/meddialog_stitched/shard_<id_number // 10000:03d>/<id>.npy
          data/meddialog_stitched[_50k].json   (JSON list, one row per line; loadable by s2t_dataset.load_manifest)
          data/meddialog_stitched[_50k].funnel.json   (filtering funnel + selection statistics)
Usage (cluster):  sbatch 12_run_generate_meddialog_slt.sh --max_kept 50000
Local check:      python 12_generate_meddialog_slt.py --dry_run --base_dir .
Design notes:     docs/3_openmed_synthetic_data.md
"""
import argparse
import importlib.util
import json
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
REPO = Path(__file__).resolve().parent
MODE = "interp_butterworth"
SOURCE = "meddialog_t2g_stitched"
DEFAULT_INPUTS = ["data/meddialog_ca_shard_0_of_2.jsonl", "data/meddialog_ca_shard_1_of_2.jsonl"]
DEFAULT_CACHE = "data/meddialog_t2g_cache.jsonl"
POSE_SUBDIR = "data/lsc_upf_poses_3d/meddialog_stitched"
FILES_PER_SHARD = 10000
CACHE_KEYS = ("ckpt", "num_beams", "max_new_tokens")   # decoding settings a cache is only valid for
HALF_CHECK_N = 32                                       # sentences decoded in fp32 vs. half once, as a sanity check


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


st = _load_module("stitch", REPO / "8_stitch_and_eval.py")                    # ClipBank, select/render, T2G
tr = _load_module("translate_meddialog", REPO / "11_translate_meddialog_vllm.py")   # append_records (fsync)


# --------------------------------------------------------------------------- #
# Input loading + text pre-filter
# --------------------------------------------------------------------------- #
def id_num(rid):
    """'meddialog_0001234' -> 1234."""
    tail = rid.rsplit("_", 1)[-1]
    assert tail.isdigit(), f"unexpected id {rid!r}"
    return int(tail)


def norm_ca(s):
    """Dedup key: NFC, lowercase, punctuation -> space (Unicode-aware: keeps à, é, ç, ï), collapsed whitespace."""
    s = unicodedata.normalize("NFC", s).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def read_jsonl(path):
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


def load_inputs(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        sys.exit(f"Missing input shard(s): {missing}")
    rows = []
    for p in paths:
        part = read_jsonl(p)
        print(f"Loaded {len(part):,} rows from {p}")
        rows += part
    return rows


def text_filter(raw_rows, args):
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
    for r in sorted(by_id.values(), key=lambda r: id_num(r["id"])):    # restores the sentence order of script 10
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
# T2G cache (append-only JSONL, resumable by id)
# --------------------------------------------------------------------------- #
def read_cache(path):
    """id -> record (the last line wins for a repeated id). A truncated/corrupt tail (job killed mid-write) is cut
    off the file, as in script 11's read_done_ids."""
    cache = {}
    if not path.exists():
        return cache
    good = 0
    with open(path, "rb") as f:
        for raw in f:
            try:
                rec = json.loads(raw.decode("utf-8"))
                assert raw.endswith(b"\n")
                cache[rec["id"]] = rec
            except (ValueError, AssertionError, KeyError, TypeError):
                break
            good += len(raw)
    size = path.stat().st_size
    if good != size:
        print(f"Repairing {path}: truncating {size - good} trailing bytes")
        with open(path, "r+b") as f:
            f.truncate(good)
    return cache


def check_cache_meta(meta_path, want, cache_nonempty):
    """Exit if the cache was decoded with another checkpoint / beam size / length limit."""
    if meta_path.exists():
        have = st.load_json(meta_path)
        bad = {k: {"cache": have.get(k), "now": want[k]} for k in CACHE_KEYS if have.get(k) != want[k]}
        if bad:
            sys.exit(f"T2G cache {meta_path} was built with other decoding settings: {bad}. "
                     f"Pass a new --t2g_cache path (or delete the cache) to decode again.")
    elif cache_nonempty:
        print(f"WARNING: cache without {meta_path.name}; assuming it was decoded with {want}")


def ensure_cache_meta(meta_path, want, dtype):
    if meta_path.exists():
        have = st.load_json(meta_path).get("dtype")
        if have != dtype:
            print(f"WARNING: the cache was started with dtype {have}, this run decodes with {dtype}")
        return
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({**want, "dtype": dtype, "created": time.strftime("%Y-%m-%d %H:%M:%S")},
                                    ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_dtype(name, torch, device):
    if not str(device).startswith("cuda"):
        if name not in ("auto", "fp32"):
            print(f"WARNING: --dtype {name} on {device}; using fp32")
        return "fp32"
    if name == "auto":       # compute capability >= 8 (Ampere+) for native bf16; V100/T4 -> fp16
        return "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return name


class T2GDecoder:
    """Batched M2M100 T2G (st.T2G: src_lang 'ca', forced BOS '__lsc__') in half precision, length-sorted
    batches. rows -> raw decoded (lowercase) gloss strings, in input order."""

    def __init__(self, ckpt, args):
        import torch
        self.torch = torch
        self.t2g = st.T2G(ckpt, num_beams=args.num_beams, batch_size=args.batch_size,
                          max_new_tokens=args.max_new_tokens)
        self.dtype_name = resolve_dtype(args.dtype, torch, self.t2g.device)
        self._check_pending = self.dtype_name != "fp32"
        self.n, self.seconds = 0, 0.0
        print(f"T2G dtype {self.dtype_name}, batch_size {args.batch_size}, num_beams {args.num_beams}, "
              f"max_new_tokens {args.max_new_tokens}")

    def _half_check(self, texts):
        """Decode a few sentences in fp32, cast the model to half precision, decode again, report agreement."""
        ref = self.t2g.translate(texts)
        dtype = {"fp16": self.torch.float16, "bf16": self.torch.bfloat16}[self.dtype_name]
        self.t2g.model.to(dtype)
        half = self.t2g.translate(texts)
        agree = float(np.mean([a == b for a, b in zip(ref, half)]))
        print(f"T2G {self.dtype_name} vs fp32 on {len(texts)} sentences: {agree:.0%} identical outputs")
        if agree < 0.8:
            print("WARNING: low half-precision agreement; consider --dtype fp32")
        self._check_pending = False

    def __call__(self, rows):
        texts = [r["ca"] for r in rows]
        if self._check_pending:
            self._half_check(texts[:HALF_CHECK_N])
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))   # longest first: OOM shows up early
        t0 = time.time()
        dec = self.t2g.translate([texts[i] for i in order])
        self.seconds += time.time() - t0
        self.n += len(texts)
        out = [None] * len(texts)
        for j, i in enumerate(order):
            out[i] = dec[j]
        return out


# --------------------------------------------------------------------------- #
# Clip bank, anchor sampling, stitching
# --------------------------------------------------------------------------- #
def build_bank(base, cfg, synthetic_missing):
    """-> (train-only ClipBank, set of the pose_path of every split=="train" clip) for the leak check."""
    manifest = st.load_json(Path(base) / "data" / "raw_gloss_to_poses.json")
    bank = st.ClipBank(base, cfg, manifest, synthetic_missing=synthetic_missing)
    train_paths = {c["pose_path"] for clips in manifest.values() for c in clips if c["split"] == "train"}
    assert all(c["split"] == "train" for cs in bank.by_lemma.values() for c in cs), "bank holds non-train clips"
    return bank, train_paths


def sample_anchor(lemmas, bank, rng, slack):
    """Anchor signer drawn uniformly among the signers whose train clips cover >= slack x the lemma count of the
    best-covering signer (spreads synthetic sentences over bodies / handedness). slack >= 1: the existing rule
    (best signer; rng only breaks ties)."""
    if slack >= 1.0:
        return st.choose_anchor(lemmas, bank, rng)
    cov = Counter()
    for lemma in set(lemmas):
        cov.update(bank.any_signers[lemma])
    if not cov:
        return None
    thr = slack * max(cov.values()) - 1e-9
    eligible = sorted(s for s, n in cov.items() if n >= thr)
    return eligible[int(rng.integers(len(eligible)))]


def shard_rel_path(rid):
    return f"{POSE_SUBDIR}/shard_{id_num(rid) // FILES_PER_SHARD:03d}/{rid}.npy"


def save_pose(path, poses, overwrite):
    """tmp + atomic replace; an identical existing file is left alone (as in 8b). -> True if written."""
    if not overwrite and path.exists() and np.array_equal(np.load(path), poses):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, poses)
    tmp.replace(path)
    return True


def write_manifest(path, rows):
    """JSON list with one compact object per line (stays manageable at ~1.9M rows), written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("[\n")
        f.write(",\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        f.write("\n]\n")
    tmp.replace(path)


def default_manifest_name(max_kept):
    if not max_kept:
        return "meddialog_stitched.json"
    return f"meddialog_stitched_{max_kept // 1000}k.json" if max_kept % 1000 == 0 else f"meddialog_stitched_{max_kept}.json"


def _pct(v, q):
    return round(float(np.percentile(v, q)), 1) if len(v) else None


def generate(args, rows, ftext, bank, train_paths, out_base, cache_path, make_decoder, want_meta, manifest_path):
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
                toks = st.to_gloss_tokens(dec)
                lem, oov = st.resolve_tokens(toks, bank)
                recs.append({"id": r["id"], "ca": r["ca"], "t2g": dec, "n_glosses": len(toks), "n_lemmas": len(lem),
                             "coverage": st._rnd((len(toks) - len(oov)) / len(toks)) if toks else 0.0})
            tr.append_records(str(cache_path), recs)          # append + fsync: a crash loses at most this chunk
            cache.update((x["id"], x) for x in recs)
            n_decoded += len(recs)

        for r in chunk:
            if max_kept and len(out_rows) >= max_kept:
                stop = f"max_kept={max_kept} reached"
                break
            n_proc += 1
            rid = r["id"]
            tokens = st.to_gloss_tokens(cache[rid]["t2g"])
            if not tokens:
                drops["empty_t2g"] += 1
                continue
            lemmas, oov = st.resolve_tokens(tokens, bank)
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
            out = st.stitch_glosses(tokens, bank, mode=MODE, cfg=cfg, rng=rng, anchor=anchor)
            if out["coverage"] < args.min_coverage or len(out["lemmas"]) < args.min_glosses:
                drops["degenerate"] += 1                             # degenerate clips became OOV
                continue
            poses = out["poses"]
            T = len(poses)
            if not args.min_frames <= T <= args.max_frames:
                drops["frames"] += 1
                continue
            assert poses.ndim == 3 and poses.shape[1:] == (st.N_KP, 3) and poses.dtype == np.float32, poses.shape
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
                "coverage": st._rnd(out["coverage"]), "oov": out["oov"], "lemmas": out["lemmas"],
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
        "kept": {"n": len(out_rows), "coverage_mean": st._rnd(np.mean(covs)) if covs else None,
                 "frames_mean": round(float(np.mean(frames)), 1) if frames else None,
                 "frames_p50": _pct(frames, 50), "frames_p95": _pct(frames, 95),
                 "frames_min": min(frames, default=None), "frames_max": max(frames, default=None),
                 "npy_written": n_written},
        "selection": {"anchor_signers": dict(anchors.most_common()), "pool_levels": dict(levels),
                      "frac_clips_from_anchor": st._rnd(n_from_anchor / max(n_clips, 1)), "n_clips": n_clips},
        "oov_processed_rows": {"token_coverage": st._rnd((n_tok - n_oov) / max(n_tok, 1)), "n_tokens": n_tok,
                               "oov_by_reason": dict(oov_why),
                               "top_oov": [[t, why, k] for (t, why), k in oov_tok.most_common(30)]},
        "manifest": str(manifest_path), "runtime_s": round(time.time() - t0, 1)}
    funnel_path = manifest_path.with_name(manifest_path.stem + ".funnel.json")
    funnel_path.write_text(json.dumps(funnel, ensure_ascii=False, indent=2), encoding="utf-8")
    print_funnel(funnel, manifest_path, funnel_path)
    return funnel


def print_funnel(fn, manifest_path, funnel_path):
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


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
DRY_ROWS = [   # 6 valid sentences + 4 edge cases; ids span pose shards 000 and 001
    ("meddialog_0000003", "doctor", "I recommend taking paracetamol every eight hours.",
     "Et recomano que prenguis paracetamol cada vuit hores."),
    ("meddialog_0000005", "patient", "What should I do?", ""),                                        # empty
    ("meddialog_0000007", "patient", "Okay thank you doctor.", "okay thank you doctor."),             # ca == en
    ("meddialog_0000010", "patient", "I have had a headache and fever for three days.",
     "Tinc mal de cap i febre des de fa tres dies."),
    ("meddialog_0000011", "patient", "Thank you doctor.", "Gràcies doctor."),                         # 2 words
    ("meddialog_0000042", "doctor", "A blood test is needed to rule out an infection.",
     "Cal fer una analítica de sang per descartar una infecció."),                                   # -> OOV
    ("meddialog_0010007", "patient", "My daughter has a cough and a sore throat.",
     "La meva filla té tos i mal de coll."),                                                          # -> 2 lemmas
    ("meddialog_0010011", "doctor", "If the pain continues, go to the emergency room right away.",
     "Si el dolor continua, ves a urgències de seguida."),
    ("meddialog_0010020", "patient", "I have a headache and fever, for three days",
     "tinc MAL de cap i febre, des de fa tres dies"),                                                 # duplicate
    ("meddialog_0012345", "patient", "Can I take ibuprofen if I am pregnant?",
     "Puc prendre ibuprofè si estic embarassada?"),
]
DRY_KIND = {"meddialog_0000042": "oov", "meddialog_0010007": "few"}


class DummyT2G:
    """--dry_run stand-in for T2GDecoder: per id, 3-6 distinct in-vocabulary lemmas (whose train clips all have
    >= 8 frames, so the frame gate passes) as a lowercase string; 'oov' rows get 2 unknown tokens appended
    (coverage <= 0.75), 'few' rows only 2 lemmas."""
    dtype_name = "dry_run"

    def __init__(self, bank, seed):
        self.vocab = sorted(l for l, cs in bank.by_lemma.items()
                            if l in bank.clean_to_raw and min(c["num_frames"] for c in cs) >= 8)
        assert len(self.vocab) >= 10, "too few lemmas for the dry run"
        self.seed, self.n, self.seconds = seed, 0, 0.0

    def __call__(self, rows):
        out = []
        for r in rows:
            rng = np.random.default_rng([self.seed, 7, id_num(r["id"])])
            kind = DRY_KIND.get(r["id"])
            n = 2 if kind == "few" else int(rng.integers(3, 7))
            toks = [self.vocab[i] for i in rng.choice(len(self.vocab), n, replace=False)]
            if kind == "oov":
                toks += ["DRYRUN-OOV-A", "DRYRUN-OOV-B"]
            out.append(" ".join(toks).lower())
        self.n += len(rows)
        return out


def selftest_anchor(bank):
    lemmas = sorted(bank.by_lemma)[:6]
    for s in range(5):
        a, b = np.random.default_rng(s), np.random.default_rng(s)
        assert sample_anchor(lemmas, bank, a, 1.0) == st.choose_anchor(lemmas, bank, b), "slack 1 != existing rule"
    cov = Counter()
    for lemma in set(lemmas):
        cov.update(bank.any_signers[lemma])
    picks = {sample_anchor(lemmas, bank, np.random.default_rng(s), 0.0) for s in range(200)}
    assert picks == set(cov), (picks, set(cov))          # slack 0: every signer with a clip is reachable
    print(f"Anchor self-test OK (slack 1 == choose_anchor; slack 0 reaches all {len(cov)} signers)")


def dry_run(args):
    base = Path(args.base_dir)
    cfg = st.StitchConfig()
    print("DRY RUN: built-in rows, dummy T2G, real interp_butterworth stitching with synthetic skeletons for "
          "missing clip arrays; everything is written to a temporary directory.")
    bank, train_paths = build_bank(base, cfg, synthetic_missing=True)
    selftest_anchor(bank)
    want = {"ckpt": "dry_run", "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        shards = [tmp / "data" / f"meddialog_ca_shard_{i}_of_2.jsonl" for i in range(2)]
        for i, p in enumerate(shards):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"id": rid, "row_idx": id_num(rid) // 8, "speaker": spk, "en": en,
                                             "ca": ca}, ensure_ascii=False) + "\n"
                                 for k, (rid, spk, en, ca) in enumerate(DRY_ROWS) if k % 2 == i), encoding="utf-8")
        rows, ftext = text_filter(load_inputs(shards), args)
        assert (ftext["input"], ftext["drop_empty"], ftext["drop_untranslated"], ftext["drop_length"],
                ftext["drop_duplicate_ca"], ftext["text_filtered"]) == (10, 1, 1, 1, 1, 6), dict(ftext)
        assert "meddialog_0000010" in {r["id"] for r in rows}, "dedup must keep the first id"
        rows2, _ = text_filter(load_inputs(shards[::-1]), args)
        assert [r["id"] for r in rows2] == [r["id"] for r in rows], "order must not depend on the shard order"
        print(f"Text filter OK: {dict(ftext)}")

        cache = tmp / "data" / "meddialog_t2g_cache.jsonl"
        man1, man2, man3 = (tmp / "data" / n for n in ("m1.json", "m2.json", "m3.json"))
        dummy = DummyT2G(bank, args.seed)
        fn = generate(args, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man1)
        g = fn["gates"]
        assert g["t2g_processed"] == 6 and fn["t2g"]["decoded_this_run"] == 6, g
        assert g[f"drop_coverage_lt_{args.min_coverage}"] == 1 and g[f"drop_lemmas_lt_{args.min_glosses}"] == 1, g
        assert g["kept"] == 4, g
        out = json.loads(man1.read_text(encoding="utf-8"))
        shard_dirs = set()
        for r in out:
            arr = np.load(tmp / r["pose_path"])
            assert arr.shape == (r["num_frames"], st.N_KP, 3) and arr.dtype == np.float32 and np.isfinite(arr).all()
            assert args.min_frames <= r["num_frames"] <= args.max_frames
            assert r["split"] == "train" and r["sentence_idx"] == -id_num(r["id"]) and r["coverage"] >= args.min_coverage
            assert r["pose_path"] == shard_rel_path(r["id"])
            shard_dirs.add(Path(r["pose_path"]).parent.name)
        assert shard_dirs == {"shard_000", "shard_001"}, shard_dirs
        print(f"Run 1 OK: {len(out)} rows, shards {sorted(shard_dirs)}")

        with open(cache, "ab") as f:                       # simulate a job killed mid-write
            f.write(b'{"id": "meddialog_99')
        dummy.n = 0
        fn = generate(args, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man2)
        assert fn["t2g"]["decoded_this_run"] == 0 and fn["t2g"]["cache_hits"] == 6 and dummy.n == 0, fn["t2g"]
        assert json.loads(man2.read_text(encoding="utf-8")) == out, "resume run is not identical"
        assert fn["kept"]["npy_written"] == 0, "identical arrays must not be rewritten"
        print("Run 2 OK: truncated cache repaired, 6/6 cache hits, identical manifest, 0 .npy rewritten")

        args3 = argparse.Namespace(**{**vars(args), "max_kept": 2})
        fn = generate(args3, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy, want, man3)
        assert fn["gates"]["kept"] == 2 and fn["stop_reason"].startswith("max_kept"), fn["gates"]
        out3 = json.loads(man3.read_text(encoding="utf-8"))
        assert out3 == out[:2], "a --max_kept run must be a prefix of the unlimited run"
        print("Run 3 OK: --max_kept 2 stops after 2 kept rows (prefix of run 1)")

        bad = argparse.Namespace(**{**vars(args), "num_beams": args.num_beams + 1})
        try:
            generate(bad, rows, ftext, bank, train_paths, tmp, cache, lambda: dummy,
                     {**want, "num_beams": bad.num_beams}, man3)
            raise AssertionError("a cache built with other decoding settings must be rejected")
        except SystemExit as e:
            print(f"Cache-settings guard OK ({str(e)[:70]}...)")
    print(f"\nDry run OK ({bank.n_synthetic} synthetic clip arrays); nothing written under {base / 'data'}.")


# --------------------------------------------------------------------------- #
def main():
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
        return dry_run(args)

    base = Path(args.base_dir)
    rel = lambda p: Path(p) if Path(p).is_absolute() else base / p   # noqa: E731
    t0 = time.time()
    ckpt = Path(args.t2g_ckpt) if args.t2g_ckpt else st.resolve_t2g_checkpoint(base)[0]
    want = {"ckpt": str(Path(ckpt).resolve()), "num_beams": args.num_beams, "max_new_tokens": args.max_new_tokens}
    cache_path = rel(args.t2g_cache)
    manifest_path = rel(args.manifest or f"data/{default_manifest_name(args.max_kept)}")
    print(f"T2G checkpoint: {want['ckpt']}\nManifest: {manifest_path}")

    rows, ftext = text_filter(load_inputs([rel(p) for p in args.inputs]), args)
    print(f"Text filter: {dict(ftext)} ({time.time() - t0:.0f}s)")
    bank, train_paths = build_bank(base, st.StitchConfig(), synthetic_missing=False)
    generate(args, rows, ftext, bank, train_paths, base, cache_path, lambda: T2GDecoder(ckpt, args), want,
             manifest_path)


if __name__ == "__main__":
    main()
