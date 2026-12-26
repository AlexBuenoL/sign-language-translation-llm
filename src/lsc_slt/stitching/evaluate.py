"""
Part B: clean LSC gloss sequence -> stitched canonical 3D pose sequence (T, 76, 3) float32, and the
validation ablation of the stitching modes on the 279 LSC-UPF validation sentences.

  Catalan text --T2G (M2M100, forced BOS __lsc__, uppercased)--> clean glosses
    --signer-anchored, train-split-only clip selection (data/raw_gloss_to_poses.json)--> clips
    --canonical normalization (per-clip median hip midpoint -> origin, shoulder width -> 1)-->
    --mode: raw | interp (rest-frame trim + transition bridges) | interp_butterworth (+ zero-phase low-pass)

Report:  logs/stitching_eval_report.json      Visuals: logs/stitch_visuals/val_<idx>.gif (+ .png)
Design and metric definitions: docs/stitching_and_eval.md

Usage (cluster):  sbatch slurm/stitching/evaluate.sh [--max_samples 20] [--sources oracle]
Local check:      python -m lsc_slt.stitching.evaluate --dry_run --base_dir . [--max_samples 5]
Library use (e.g. Stage 5 synthetic generation):
    from lsc_slt.stitching.pipeline import stitch_catalan_sentence
    out = stitch_catalan_sentence("Et fa mal el cap?")       # out["poses"]: (T, 76, 3) float32
"""
import argparse
import json
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.canonical import canonicalize, synthetic_clip
from lsc_slt.stitching.clip_bank import ClipBank
from lsc_slt.stitching.config import MANUAL, MODES, StitchConfig
from lsc_slt.stitching.metrics import (
    add_jerk,
    coverage_summary,
    dtw_mje,
    gt_labels,
    index_val_clips,
    jerk_split,
    jerk_summary,
    mode_summary,
    new_acc,
    rnd,
    selection_summary,
    text_scores,
    window_jerk,
)
from lsc_slt.stitching.render import render
from lsc_slt.stitching.selection import public, resolve_tokens, select_clips
from lsc_slt.stitching.self_tests import self_tests
from lsc_slt.stitching.visuals import render_gif
from lsc_slt.t2g.inference import T2G, resolve_t2g_checkpoint, to_gloss_tokens
from lsc_slt.utils.io import load_json
from lsc_slt.utils.paths import BASE_DIR
from lsc_slt.utils.splits import load_t2g, split_indices


def check_val_rows(rows: list[dict], metas: list[dict]) -> None:
    """Split invariant: every val GT row is a validation sentence of the deterministic 80/10/10 split
    (train_test_split(random_state=42), as in t2g/train_m2m.py) with identical file / text / glosses."""
    _, val_idx, _ = split_indices(len(metas))
    val_idx = set(val_idx)
    if len(val_idx) != 279:
        print(f"WARNING: expected 279 validation sentences, got {len(val_idx)}")
    for r in rows:
        i = r["sentence_idx"]
        assert i in val_idx, f"val_gt row {i} is not a validation sentence"
        m = metas[i]
        assert (m["file"], m["ca"], m["lsc"]) == (r["file"], r["ca"], r["lsc"]), f"val_gt row {i} != t2g line {i}"
    print(f"Split check OK: {len(rows)} val GT rows belong to the {len(val_idx)} validation sentences.")


def load_pose(path: Path, num_frames: int, synthetic: bool) -> np.ndarray:
    """Ground-truth pose array; with synthetic=True a missing file is replaced by a synthetic skeleton."""
    if path.exists():
        arr = np.load(path)
    elif synthetic:
        arr = synthetic_clip(num_frames, zlib.crc32(path.name.encode()))
    else:
        raise FileNotFoundError(path)
    assert arr.ndim == 3 and arr.shape[1:] == (N_KP, 3) and np.isfinite(arr).all(), (path, arr.shape)
    return arr


def evaluate(args: argparse.Namespace) -> None:
    """Validation ablation (gloss sources x stitching modes) -> JSON report, GIFs and a summary table."""
    cfg = StitchConfig(alpha_crop=args.alpha_crop, bridge=args.bridge, min_bridge=args.min_bridge,
                       max_bridge=args.max_bridge, cutoff_hz=args.cutoff_hz)
    assert 1 <= cfg.min_bridge <= cfg.max_bridge, "need 1 <= --min_bridge <= --max_bridge"
    assert 0 < cfg.cutoff_hz < cfg.fps / 2, f"--cutoff_hz must be below Nyquist ({cfg.fps / 2} Hz)"
    base = Path(args.base_dir)
    data, logs = base / "data", base / "logs"
    t_start = time.time()
    print(f"Config: {asdict(cfg)}")
    if args.dry_run:
        print("DRY RUN: no T2G model; missing .npy files are replaced by synthetic skeletons.")
        self_tests(cfg)

    metas = load_t2g(data / "t2g_dataset.jsonl")
    rows_all = load_json(data / "val_gt_poses.json")
    check_val_rows(rows_all, metas)
    manifest = load_json(data / "raw_gloss_to_poses.json")
    bank = ClipBank(base, cfg, manifest, synthetic_missing=args.dry_run)
    val_clips = index_val_clips(manifest)
    del manifest

    # Oracle (GT gloss) coverage on all val sentences: needs no pose arrays.
    oracle_all = []
    for r in rows_all:
        toks = r["lsc"].split()
        _, oov = resolve_tokens(toks, bank)
        oracle_all.append({"glosses": toks, "oov": oov, "coverage": (len(toks) - len(oov)) / max(len(toks), 1)})
    oracle_cov_all = coverage_summary(oracle_all)
    print(f"Oracle coverage on all {len(rows_all)} val sentences (train clips only): "
          f"{oracle_cov_all['token_coverage']:.3f} of tokens, {oracle_cov_all['n_full']} sentences fully covered")

    max_samples = args.max_samples or (5 if args.dry_run else None)
    rows = rows_all[:max_samples] if max_samples else rows_all
    sources = ["oracle", "t2g"] if args.sources == "both" else [args.sources]
    glosses = {"oracle": [r["lsc"].split() for r in rows]}
    t2g_info = None
    if "t2g" in sources:
        if args.dry_run:
            decoded = [" ".join(g[:-1] + ["DRYRUN-OOV"]).lower() for g in glosses["oracle"]]
            t2g_info = {"checkpoint": "dry_run (simulated: oracle glosses minus the last + 1 OOV token)"}
        else:
            ckpt, best = (Path(args.t2g_ckpt), None) if args.t2g_ckpt else resolve_t2g_checkpoint(base)
            model = T2G(ckpt, num_beams=args.num_beams, batch_size=args.batch_size)
            t0 = time.time()
            decoded = model.translate([r["ca"] for r in rows])
            t2g_info = {"checkpoint": str(ckpt), "best_metric_in_trainer_state": best,
                        "num_beams": args.num_beams, "seconds": round(time.time() - t0, 1)}
            del model
        glosses["t2g"] = [to_gloss_tokens(s) for s in decoded]
        t2g_info.update(text_scores(decoded, [r["lsc"] for r in rows]))
        print(f"T2G on {len(rows)} val sentences: {t2g_info} (training log: best val BLEU 15.83)")

    # Visual examples: fully covered sentences with >= 3 glosses first (fixed seed).
    vis_src = sources[0]
    n_vis = min(1 if args.dry_run else args.n_visuals, len(rows))
    full = [k for k in range(len(rows)) if oracle_all[k]["coverage"] == 1.0 and len(glosses["oracle"][k]) >= 3]
    rest = [k for k in range(len(rows)) if k not in set(full) and oracle_all[k]["coverage"] > 0]
    rng_vis = np.random.default_rng(0)
    vis_idx = {int(k) for k in (list(rng_vis.permutation(full)) + list(rng_vis.permutation(rest)))[:max(n_vis, 0)]}

    acc = {s: {m: new_acc() for m in MODES} for s in sources}
    real = new_acc()
    real_all = []
    plans = {s: [] for s in sources}
    per_sentence, visuals = [], {}
    print(f"Stitching {len(rows)} val sentences x {sources} x {list(MODES)} ...")
    for k, row in enumerate(rows):
        gt = canonicalize(load_pose(base / row["pose_path"], row["num_frames"], args.dry_run))
        gt_m = gt[:, MANUAL]
        lab_gt, names_gt = gt_labels(row, val_clips, len(gt), cfg.fps)
        add_jerk(real, *jerk_split(gt_m, lab_gt, cfg.fps))
        real_all.append(window_jerk(gt_m, cfg.fps))
        rec = {"sentence_idx": row["sentence_idx"], "ca": row["ca"], "lsc": row["lsc"], "frames_gt": len(gt)}
        if k in vis_idx:
            visuals[k] = {"gt": (gt, lab_gt, names_gt)}
        for src in sources:
            plan = select_clips(glosses[src][k], bank)
            plans[src].append(public(plan))
            srec = {"glosses": " ".join(plan["glosses"]), "coverage": rnd(plan["coverage"]),
                    "oov": plan["oov"], "anchor_signer": plan["anchor_signer"],
                    "clips": [f"{c['raw_gloss']}@{c['signer']}:{Path(c['pose_path']).stem}" for c in plan["clips"]],
                    "modes": {}}
            for mode in MODES:
                poses, labels = render(plan, mode, cfg)
                a = acc[src][mode]
                if not len(poses):
                    a["n_empty"] += 1
                    continue
                x = poses[:, MANUAL]
                b, i = jerk_split(x, labels, cfg.fps)
                add_jerk(a, b, i)
                d = dtw_mje(x, gt_m)
                a["dtw"].append(d)
                a["dur"].append(len(poses) / len(gt))
                a["T"].append(len(poses))
                srec["modes"][mode] = {
                    "frames": len(poses), "duration_ratio": rnd(len(poses) / len(gt), 3), "dtw_mje": rnd(d),
                    "boundary_jerk_ratio": rnd(b.mean() / i.mean(), 3) if len(b) and len(i) and i.mean() > 0 else None}
                if k in vis_idx and src == vis_src:
                    visuals[k][mode] = (poses, labels, [c["raw_gloss"] for c in plan["clips"]])
            rec[src] = srec
        per_sentence.append(rec)
        if (k + 1) % 25 == 0 or k + 1 == len(rows):
            print(f"  {k + 1}/{len(rows)} sentences ({time.time() - t_start:.0f}s, {bank.n_loaded} clips loaded)",
                  flush=True)

    results = {}
    for src in sources:
        raw_jerk = jerk_summary(acc[src]["raw"])
        results[src] = {"coverage": coverage_summary(plans[src]), "selection": selection_summary(plans[src]),
                        "modes": {m: mode_summary(acc[src][m], raw_jerk) for m in MODES}}
    real_windows = np.concatenate(real_all) if real_all else np.zeros(0)
    real_ref = {**jerk_summary(real), "mean_jerk_all_windows": rnd(real_windows.mean(), 2) if len(real_windows) else None,
                "n_sentences": len(rows),
                "note": "same joints/windows as the stitched metrics; boundaries = gaps between the active-tier "
                        "annotations of each val sentence; lead-in/out frames ignored"}

    # ---------------- visuals ----------------
    n_written = 0
    if visuals:
        out_dir = logs / "stitch_visuals"
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, v in sorted(visuals.items()):
            if not all(key in v for key in ("gt", "raw", "interp_butterworth")):
                continue
            row = rows[k]
            gif = out_dir / f"{'dry_run_' if args.dry_run else ''}val_{row['sentence_idx']:04d}.gif"
            render_gif(gif, [("real GT", *v["gt"]), (f"{vis_src} raw", *v["raw"]),
                                (f"{vis_src} interp_butterworth", *v["interp_butterworth"])],
                        title=f"[val {row['sentence_idx']}] {row['ca'][:90]}\nGT: {row['lsc'][:110]}")
            n_written += 1
            print(f"Wrote {gif}")

    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": args.dry_run,
        "config": {**asdict(cfg), "sources": sources, "n_val_sentences": len(rows), "max_samples": max_samples,
                   "metric_joints": "pose + both hands (53 of 76 keypoints; face excluded)",
                   "units": "canonical shoulder widths; jerk in shoulder widths / s^3",
                   "selection": "signer-anchored: anchor signer -> its most frequent raw variant -> clip nearest "
                                "to the previous clip's end (first gloss: median length); train split only"},
        "t2g": t2g_info,
        "oracle_coverage_all_val": oracle_cov_all,
        "real_gt_reference": real_ref,
        "results": results,
        "clips_loaded": bank.n_loaded,
        "synthetic_clip_arrays": bank.n_synthetic,
        "n_visuals": n_written,
        "runtime_s": round(time.time() - t_start, 1),
        "per_sentence": per_sentence,
    }
    out = logs / ("stitching_eval_report.dry_run.json" if args.dry_run else "stitching_eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(v, w=8, nd=3):
        return f"{v:{w}.{nd}f}" if v is not None else f"{'-':>{w}}"

    print(f"\n{'source':7s} {'mode':19s} {'cov':>6s} {'jerkR':>8s} {'jerkR~':>8s} {'bnd/raw':>8s} {'int/raw':>8s} "
          f"{'DTW-MJE':>8s} {'T/Treal':>8s}")
    for src in sources:
        cov = results[src]["coverage"]["token_coverage"]
        for m in MODES:
            r = results[src]["modes"][m]
            print(f"{src:7s} {m:19s} {cov:6.3f} {fmt(r['boundary_jerk_ratio'])} "
                  f"{fmt(r['boundary_jerk_ratio_median_sentence'])} {fmt(r['boundary_jerk_vs_raw'])} "
                  f"{fmt(r['interior_jerk_vs_raw'])} {fmt(r['dtw_mje_mean'])} {fmt(r['duration_ratio_mean'])}")
    print(f"{'real':7s} {'GT (annotations)':19s} {'':6s} {fmt(real_ref['boundary_jerk_ratio'])} "
          f"{fmt(real_ref['boundary_jerk_ratio_median_sentence'])}")
    print(f"\nReport written to {out} ({time.time() - t_start:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--t2g_ckpt", default=None,
                    help="Default: best checkpoint under <base_dir>/models/m2m_t2g (from trainer_state.json).")
    ap.add_argument("--sources", choices=["oracle", "t2g", "both"], default="both",
                    help="Gloss sources: GT validation glosses (oracle) and/or T2G predictions.")
    ap.add_argument("--max_samples", type=int, default=None,
                    help="Only the first N val sentences (default: all 279; 5 with --dry_run).")
    ap.add_argument("--n_visuals", type=int, default=10, help="GIFs written to logs/stitch_visuals/ (0 = none).")
    ap.add_argument("--alpha_crop", type=float, default=0.05, help="Rest-frame crop fraction (0 = no trimming).")
    ap.add_argument("--bridge", choices=["cubic", "linear"], default="cubic")
    ap.add_argument("--min_bridge", type=int, default=2)
    ap.add_argument("--max_bridge", type=int, default=8)
    ap.add_argument("--cutoff_hz", type=float, default=8.0)
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true",
                    help="No T2G model; synthetic skeletons for missing .npy files; self-tests; writes "
                         "logs/stitching_eval_report.dry_run.json and one GIF.")
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
