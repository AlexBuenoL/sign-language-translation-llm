"""
Stitched 3D pose sequences for the 2,232 `train` sentences of data/t2g_dataset.jsonl (stitched-data side
experiment of the Sign2Text baselines).

For every train sentence i: ground-truth `lsc` glosses -> signer-anchored clip selection from the
`split == "train"` clips only -> `interp_butterworth` stitching, all via the stitching package (ClipBank,
select_clips, render; canonical coordinates in shoulder widths, NOT the raw extractor units of train_gt).

Anti-leakage: while stitching sentence i, every clip taken from sentence i itself (same source_eaf and a
[start_ms, end_ms] overlapping the sentence's [start_ms, end_ms]) is removed from the clip bank view, so
other recordings are always preferred. Overlap (not equality) is used because a gloss span never equals
the sentence span; this is a superset of the midpoint rule that assigns clips to splits.

Own-clip fallback (--own_clip_fallback, default on; --no-own_clip_fallback = strict): about half of the
train lemmas have a single clip, so strict exclusion removes those signs from the stitched set altogether.
With the fallback, a lemma that has NO clip outside sentence i keeps its own clips (still train split only);
every other lemma stays filtered. The manifest records n_fallback_clips / fallback_lemmas per sentence.

Outputs:  data/lsc_upf_poses_3d/train_stitched/<eaf_stem>__<start>_<end>.npy   (same names as train_gt/)
          data/train_stitched_poses.json   (+ data/train_stitched_failures.json)
Usage (cluster):  sbatch slurm/stitching/generate_train.sh [--max_items N] [--no-own_clip_fallback] [--overwrite]
Local check:      python -m lsc_slt.stitching.generate_train --dry_run --base_dir . [--max_items 5]
"""
import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.clip_bank import ClipBank
from lsc_slt.stitching.config import StitchConfig
from lsc_slt.stitching.metrics import rnd
from lsc_slt.stitching.render import render
from lsc_slt.stitching.selection import resolve_tokens, select_clips
from lsc_slt.utils.io import load_json
from lsc_slt.utils.paths import BASE_DIR
from lsc_slt.utils.splits import load_t2g, split_indices

MODE = "interp_butterworth"
N_TRAIN = 2232


class BankView:
    """Read-only view of a ClipBank without the clips matched by `exclude` (those of one sentence).

    Only the lemmas of the sentence are materialised (select_clips / resolve_tokens only look those up);
    everything else (clean_to_raw, features cache, signer_clips, cfg, ...) is delegated to the real bank.
    A lemma whose train clips are all excluded keeps them if fallback (recorded in fallback_lemmas),
    else drops out of by_lemma -> OOV 'no_train_clip'.
    """

    def __init__(self, bank: ClipBank, lemmas: list[str], exclude: Callable[[dict], bool], fallback: bool = False):
        self._bank = bank
        self.by_lemma, self.good_signers, self.any_signers = {}, {}, {}
        self.n_excluded, self.fallback_lemmas = 0, set()
        for lemma in set(lemmas):
            clips = [c for c in bank.by_lemma[lemma] if not exclude(c)]
            if not clips and fallback:                 # no clip anywhere else: restore the own ones
                clips = bank.by_lemma[lemma]
                self.fallback_lemmas.add(lemma)
            self.n_excluded += len(bank.by_lemma[lemma]) - len(clips)
            if clips:
                self.by_lemma[lemma] = clips
                self.good_signers[lemma] = {c["signer"] for c in clips if c["good"]}
                self.any_signers[lemma] = {c["signer"] for c in clips}

    def __getattr__(self, name):          # only called for attributes not set above
        return getattr(self._bank, name)


def overlaps(clip: dict, meta: dict) -> bool:
    """True if the clip was cut from the sentence itself (same eaf, overlapping time span)."""
    return (clip["source_eaf"] == meta["file"]
            and clip["start_ms"] < meta["end_ms"] and clip["end_ms"] > meta["start_ms"])


def stitch_train_sentence(meta: dict, bank: ClipBank,
                          fallback: bool = True) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """-> (plan, poses, labels, info) for one train sentence. Own-recording clips are only used for lemmas
    without any other clip (fallback=True), never otherwise."""
    tokens = meta["lsc"].split()
    lemmas, _ = resolve_tokens(tokens, bank)
    view = BankView(bank, lemmas, lambda c: overlaps(c, meta), fallback)
    plan = select_clips(tokens, view)
    used_fallback = []
    for c in plan["clips"]:   # independent leak check on the selection itself
        src = source_clip(bank, c)
        assert src["split"] == "train", f"leak: {src['split']!r} clip {c['pose_path']}"
        if overlaps(src, meta):
            assert fallback and all(overlaps(x, meta) for x in bank.by_lemma[c["lemma"]]), \
                f"leak: {c['pose_path']} for {meta['file']} although other clips of {c['lemma']!r} exist"
            used_fallback.append(c["lemma"])
    poses, labels = render(plan, MODE, bank.cfg)
    info = {"n_excluded_clips": view.n_excluded, "n_fallback_clips": len(used_fallback),
            "fallback_lemmas": sorted(set(used_fallback))}
    return plan, poses, labels, info


def source_clip(bank: ClipBank, pick: dict) -> dict:
    """Manifest entry of a selected clip."""
    return next(x for x in bank.by_lemma[pick["lemma"]] if x["pose_path"] == pick["pose_path"])


def exclusion_selftest(bank: ClipBank, metas: list[dict], idxs: list[int]) -> bool:
    """The filter must be active: on a sentence that has own-recording clips, the unfiltered selection picks
    at least one of them for some sentence (otherwise the check proves nothing and we say so)."""
    for i in idxs:
        m = metas[i]
        plan = select_clips(m["lsc"].split(), bank)
        own = [c for c in plan["clips"] if overlaps(source_clip(bank, c), m)]
        if own:
            plan2, *_ = stitch_train_sentence(m, bank, fallback=False)
            assert all(c["pose_path"] not in {o["pose_path"] for o in own} for c in plan2["clips"])
            print(f"Exclusion self-test OK: sentence {i}: {len(own)} self-retrieved clip(s) without the "
                  f"filter, 0 with the strict filter.")
            return True
    print("Exclusion self-test: no self-retrieval found in the checked sentences (filter not exercised).")
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--max_items", type=int, default=None,
                    help="Only the first N train sentences (by index). Manifest gets a .max<N> suffix. "
                         "Default 5 with --dry_run.")
    ap.add_argument("--min_coverage", type=float, default=0.0,
                    help="Skip sentences whose gloss coverage is below this (default 0: keep any non-empty).")
    ap.add_argument("--own_clip_fallback", action=argparse.BooleanOptionalAction, default=True,
                    help="Use a sentence's own clip for lemmas that have no clip elsewhere (default: on).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Rewrite existing .npy files even if their content is unchanged.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Synthetic skeletons for missing clip .npy files; checks only, nothing is written.")
    args = ap.parse_args()

    base = Path(args.base_dir)
    data = base / "data"
    out_dir = data / "lsc_upf_poses_3d" / "train_stitched"
    cfg = StitchConfig()
    t0 = time.time()

    metas = load_t2g(data / "t2g_dataset.jsonl")
    train_idx, _, _ = split_indices(len(metas))
    train_idx = sorted(train_idx)
    if len(train_idx) != N_TRAIN:
        print(f"WARNING: expected {N_TRAIN} train sentences, got {len(train_idx)}")
    max_items = args.max_items or (5 if args.dry_run else None)
    idxs = train_idx[:max_items] if max_items else train_idx

    manifest = load_json(data / "raw_gloss_to_poses.json")
    bank = ClipBank(base, cfg, manifest, synthetic_missing=args.dry_run)
    del manifest
    assert all(c["split"] == "train" for cs in bank.by_lemma.values() for c in cs), "bank holds non-train clips"

    if args.dry_run:
        print("DRY RUN: synthetic skeletons for missing clip arrays; nothing is written.")
        exclusion_selftest(bank, metas, train_idx[:200])

    rows, failures = [], []
    tot_excl, tot_fallback, tot_clips, n_fallback_sent, frames = 0, 0, 0, 0, []
    for n, i in enumerate(idxs):
        m = metas[i]
        out = out_dir / f"{Path(m['file']).stem}__{m['start_ms']}_{m['end_ms']}.npy"
        plan, poses, labels, info = stitch_train_sentence(m, bank, fallback=args.own_clip_fallback)
        tot_excl += info["n_excluded_clips"]
        if not len(poses) or plan["coverage"] < args.min_coverage:
            failures.append({"sentence_idx": i, "file": m["file"], "start_ms": m["start_ms"],
                             "end_ms": m["end_ms"], "coverage": plan["coverage"], "n_clips": len(plan["clips"])})
            continue
        assert poses.ndim == 3 and poses.shape[1:] == (N_KP, 3) and poses.dtype == np.float32, poses.shape
        assert np.isfinite(poses).all(), f"NaN/inf in stitched sentence {i}"
        # skip only identical files: arrays from a run with other settings must not survive under a new manifest
        if not args.dry_run and (args.overwrite or not out.exists() or not np.array_equal(np.load(out), poses)):
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.npy")
            np.save(tmp, poses)
            tmp.replace(out)
        frames.append(len(poses))
        tot_fallback += info["n_fallback_clips"]
        tot_clips += len(plan["clips"])
        n_fallback_sent += info["n_fallback_clips"] > 0
        rows.append({"sentence_idx": i, "file": m["file"], "start_ms": m["start_ms"], "end_ms": m["end_ms"],
                     "ca": m["ca"], "lsc": m["lsc"], "split": "train", "source": "stitched_gt_glosses",
                     "mode": MODE, "canonical": True, "pose_path": out.relative_to(base).as_posix(),
                     "num_frames": len(poses), "fps": cfg.fps, "coverage": rnd(plan["coverage"]),
                     "oov": plan["oov"], "lemmas": plan["lemmas"], "anchor_signer": plan["anchor_signer"],
                     **info})
        if (n + 1) % 200 == 0 or n + 1 == len(idxs):
            print(f"  {n + 1}/{len(idxs)} sentences ({time.time() - t0:.0f}s, {bank.n_loaded} clips loaded)",
                  flush=True)

    cov = [r["coverage"] for r in rows]
    print(f"\nStitched {len(rows)}/{len(idxs)} train sentences ({len(failures)} skipped); "
          f"mean coverage {np.mean(cov) if cov else float('nan'):.3f}; mean frames "
          f"{np.mean(frames) if frames else float('nan'):.1f}; own-recording clips excluded: {tot_excl} "
          f"(leak check: 0 violations, asserted)")
    print(f"Own-clip fallback {'on' if args.own_clip_fallback else 'off'}: {tot_fallback}/{tot_clips} stitched "
          f"clips ({tot_fallback / max(tot_clips, 1):.1%}) come from the sentence itself, in {n_fallback_sent} "
          f"sentences")
    if args.dry_run:
        print(f"Dry run OK ({time.time() - t0:.0f}s, {bank.n_synthetic} synthetic clip arrays); nothing written.")
        return

    sfx = f".max{args.max_items}" if args.max_items else ""
    name = f"train_stitched_poses{sfx}.json"
    (data / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {data / name}")
    if failures:
        fname = f"train_stitched_failures{sfx}.json"
        (data / fname).write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(failures)} skipped sentences listed in {data / fname}")


if __name__ == "__main__":
    main()
