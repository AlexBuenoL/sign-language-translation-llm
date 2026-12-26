"""
Stage 4/6: evaluate a saved Sign2Text checkpoint (s2t/train.py output) on the REAL LSC-UPF splits.

  models/<run_name>/  (s2t_config.json, pose_encoder.pt, lora_adapter/ | backbone/, tokenizer/, norm_stats.pt)
    -> decode data/val_gt_poses.json (279) and / or data/test_gt_poses.json (279) with beam search
    -> <ckpt>/{val,test}_predictions_beam<N>.jsonl + <ckpt>/results.json (sacreBLEU, chrF, exact match)

Every checkpoint is evaluated on the same real sentences, whatever it was trained on (real, synthetic-only
Stage 1, joint merge, Stage-2 fine-tune), so the numbers are directly comparable.
Input processing follows the checkpoint, not CLI flags: features / max_pose_frames from s2t_config.json and,
for a checkpoint trained with --standardize, the feature mean / std from <ckpt>/norm_stats.pt (checked against the
pose encoder's stored buffers). Checkpoints written before norm_stats.pt existed (the sweep runs) fall back to
those buffers with a warning; --strict_norm_stats makes a missing norm_stats.pt an error instead.

Decoding (default = plain beam search, as during training): --no_repeat_ngram_size N blocks any repeated token
N-gram, --repetition_penalty r > 1 down-weights already generated tokens; --tag names the prediction / results
files so the default ones are not overwritten. --decoding_grid decodes val + test with every setting of
s2t.evaluate.DECODING_GRID (model loaded once), SELECTS ON VAL (BLEU, ties chrF) and writes <ckpt>/decoding_grid.json
(results.json untouched); test is decoded for every setting but never used for the choice.

Usage (cluster, normally chained by the slurm/s2t/*.sh scripts):
  python -m lsc_slt.s2t.evaluate --checkpoint models/q07_1.5b_conv_rel_meddialog50k_ft --splits val test
  python -m lsc_slt.s2t.evaluate --checkpoint models/<run> --decoding_grid               (slurm/s2t/decoding_grid.sh)
  python -m lsc_slt.s2t.evaluate --checkpoint models/<run> --no_repeat_ngram_size 3 --tag nr3
Local check:
  python -m lsc_slt.s2t.evaluate --dry_run      (= s2t/train.py --dry_run --dry_run_pipeline: fake data, tiny backbone)
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from lsc_slt.s2t import data as sd, models as sm
from lsc_slt.s2t.loaders import make_loader
from lsc_slt.s2t.metrics import output_stats, text_metrics
from lsc_slt.s2t.runtime import autocast, quiet_http_logs, setup_logging, to_device
from lsc_slt.utils.paths import BASE_DIR

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

logger = logging.getLogger("s2t")


# Decoding settings compared by decoding_grid() (name, no_repeat_ngram_size, repetition_penalty); "base" = the
# original decoding (plain beam search), so its numbers reproduce results.json.
DECODING_GRID = [("base", 0, 1.0), ("nr3", 3, 1.0), ("nr4", 4, 1.0), ("rp1.1", 0, 1.1), ("rp1.2", 0, 1.2),
                 ("nr3_rp1.1", 3, 1.1)]


def gen_kwargs_of(no_repeat_ngram_size: int = 0, repetition_penalty: float = 1.0) -> dict:
    """Decoding options of model.generate, with normalized types (they are stored in the results files)."""
    return {"no_repeat_ngram_size": int(no_repeat_ngram_size), "repetition_penalty": float(repetition_penalty)}


@torch.no_grad()
def evaluate(model: sm.S2TBase, loader: DataLoader, device: torch.device, bf16: bool, num_beams: int,
             compute_loss: bool = True, max_new_tokens: int | None = None,
             gen_kwargs: dict | None = None) -> tuple[dict, list[dict]]:
    """Teacher-forced loss (mean over batches) + decoded hypotheses -> metrics, rows.
    gen_kwargs: decoding options of model.generate (no_repeat_ngram_size, repetition_penalty)."""
    model.eval()
    losses, rows = [], []
    for batch in loader:
        poses, mask = to_device(batch, device)
        with autocast(device, bf16):
            if compute_loss:
                loss, _ = model(poses, mask, batch["texts"])
                losses.append(loss.float().item())
            hyps = model.generate(poses, mask, num_beams=num_beams, max_new_tokens=max_new_tokens, **(gen_kwargs or {}))
        rows += [{"sentence_idx": i, "ref": r, "hyp": h} for i, r, h in zip(batch["sentence_idx"], batch["texts"], hyps)]
    metrics = text_metrics([r["hyp"] for r in rows], [r["ref"] for r in rows])
    if compute_loss:
        metrics["loss"] = round(float(np.mean(losses)), 5)
    return metrics, rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """One JSON object per line, UTF-8."""
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_for_eval(ckpt_dir: str | Path,
                  no_bf16: bool = False) -> tuple[sm.S2TBase, dict, torch.device, bool, dict | None]:
    """Checkpoint -> (model, cfg, device, bf16, norm_info), with the checkpoint's norm_stats.pt applied."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = (not no_bf16) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    out = Path(ckpt_dir)
    model, cfg = sm.load_s2t(out, backbone_dtype=torch.bfloat16 if bf16 else torch.float32, device=device)
    norm_info = None
    if cfg.get("standardize", False):
        norm_info = sm.apply_checkpoint_norm_stats(model, out)
        logger.info(f"standardization: {norm_info.get('file')} ({norm_info.get('source', 'computed')})")
    return model, cfg, device, bf16, norm_info


def eval_loaders(cfg: dict, base_dir: str | Path, splits: Sequence[str], eval_batch_size: int, num_workers: int,
                 seed: int, max_samples: int | None = None) -> dict[str, DataLoader]:
    """Real val / test loaders with the checkpoint's own feature mode / frame cap (s2t_config.json)."""
    max_frames = cfg.get("max_pose_frames", 512)
    features = cfg.get("features", "canonical")           # the checkpoint's feature mode, not a CLI default
    loader_args = argparse.Namespace(seed=seed, num_workers=num_workers)
    loaders = {}
    for split in splits:
        rows = sd.load_manifest(base_dir, sd.EVAL_MANIFESTS[split], expected_split=sd.EXPECTED_SPLIT[split])
        rows = rows[:max_samples] if max_samples and split != "test" else rows     # debug cut: never on test
        ds = sd.PoseTextDataset(rows, base_dir, max_frames, name=f"{split}[real]", features=features)
        loaders[split] = make_loader(ds, eval_batch_size, False, loader_args)
    return loaders


def _free(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_checkpoint(ckpt_dir: str | Path, base_dir: str | Path, splits: Sequence[str] = ("val",),
                        num_beams: int = 5, eval_batch_size: int = 16, num_workers: int = 2, seed: int = 42,
                        no_bf16: bool = False, max_samples: int | None = None, results_name: str = "results.json",
                        gen_kwargs: dict | None = None, tag: str = "") -> dict:
    """Reload a saved checkpoint, decode the REAL val / test split(s) -> <ckpt>/<split>_predictions_beam<N>[_<tag>].jsonl
    + <ckpt>/<results_name>. Uses the checkpoint's own feature mode / frame cap (s2t_config.json), and with
    standardization its norm_stats.pt (shared by final_eval and s2t/evaluate.py). gen_kwargs: decoding options."""
    out = Path(ckpt_dir)
    model, cfg, device, bf16, norm_info = load_for_eval(out, no_bf16)
    gen_kwargs = gen_kwargs_of(**(gen_kwargs or {}))
    results = {"checkpoint": str(out), "epoch": cfg.get("epoch"), "samples": cfg.get("samples"), "num_beams": num_beams,
               "features": cfg.get("features", "canonical"), "standardize": cfg.get("standardize", False),
               "norm_stats": norm_info, "init_from": cfg.get("init_from"),
               "train_composition": cfg.get("train_composition"), "decoding": gen_kwargs}
    for split, loader in eval_loaders(cfg, base_dir, splits, eval_batch_size, num_workers, seed, max_samples).items():
        metrics, preds = evaluate(model, loader, device, bf16, num_beams, gen_kwargs=gen_kwargs)
        metrics.update(n=len(preds), **output_stats(preds))
        write_jsonl(out / f"{split}_predictions_beam{num_beams}{'_' + tag if tag else ''}.jsonl", preds)
        results[split] = metrics
        logger.info(f"[final] {split}: {metrics}")
    (out / results_name).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _free(model)
    return results


def decoding_grid(ckpt_dir: str | Path, base_dir: str | Path, configs: list[tuple[str, int, float]] = DECODING_GRID,
                  num_beams: int = 5, eval_batch_size: int = 16, num_workers: int = 2, seed: int = 42,
                  no_bf16: bool = False, max_samples: int | None = None, out_name: str = "decoding_grid.json") -> dict:
    """Decode real val + test with every decoding setting in configs (model loaded once). The setting is SELECTED
    ON VAL ONLY (BLEU, ties -> chrF); test is decoded for every setting but only reported.
    -> <ckpt>/<out_name> + <ckpt>/{val,test}_predictions_beam<N>_dec-<name>.jsonl. results.json is not touched."""
    out = Path(ckpt_dir)
    model, cfg, device, bf16, norm_info = load_for_eval(out, no_bf16)
    loaders = eval_loaders(cfg, base_dir, ("val", "test"), eval_batch_size, num_workers, seed, max_samples)
    rows, loss = [], {}
    for name, nr, rp in configs:
        g = gen_kwargs_of(nr, rp)
        rec = {"name": name, **g}
        for split, loader in loaders.items():
            metrics, preds = evaluate(model, loader, device, bf16, num_beams, compute_loss=split not in loss,
                                      gen_kwargs=g)
            if "loss" in metrics:                         # teacher-forced loss does not depend on the decoding
                loss[split] = metrics.pop("loss")
            metrics.update(n=len(preds), **output_stats(preds))
            write_jsonl(out / f"{split}_predictions_beam{num_beams}_dec-{name}.jsonl", preds)
            rec[split] = metrics
        rows.append(rec)
        logger.info(f"[decoding {name}] val BLEU {rec['val']['bleu']:.2f} chrF {rec['val']['chrf']:.2f} "
                    f"looped {rec['val']['looped']} len {rec['val']['len_ratio']:.2f} | test BLEU "
                    f"{rec['test']['bleu']:.2f} chrF {rec['test']['chrf']:.2f} looped {rec['test']['looped']}")
    best = max(rows, key=lambda r: (r["val"]["bleu"], r["val"]["chrf"]))
    ref = json.loads((out / "results.json").read_text(encoding="utf-8")) if (out / "results.json").exists() else None
    base = next((r for r in rows if r["name"] == "base"), None)
    report = {"checkpoint": str(out), "epoch": cfg.get("epoch"), "samples": cfg.get("samples"), "num_beams": num_beams,
              "loss": loss,
              "selected": best["name"], "selected_on": "val BLEU (ties -> val chrF); test is never used to select",
              "configs": rows}
    if ref and base and ref.get("num_beams") == num_beams:
        report["base_vs_results_json"] = {s: round(base[s]["bleu"] - ref[s]["bleu"], 4) for s in ("val", "test")
                                          if s in ref}
    (out / out_name).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    head = f"{'decoding':<11} {'nr':>2} {'rp':>4} | {'valBLEU':>7} {'valChrF':>7} {'loop':>4} {'len':>5} | " \
           f"{'tstBLEU':>7} {'tstChrF':>7} {'loop':>4} {'len':>5}"
    lines = [head, "-" * len(head)]
    for r in rows:
        v, t = r["val"], r["test"]
        lines.append(f"{r['name']:<11} {r['no_repeat_ngram_size']:>2} {r['repetition_penalty']:>4.2f} | "
                     f"{v['bleu']:>7.2f} {v['chrf']:>7.2f} {v['looped']:>4} {v['len_ratio']:>5.2f} | "
                     f"{t['bleu']:>7.2f} {t['chrf']:>7.2f} {t['looped']:>4} {t['len_ratio']:>5.2f}"
                     + ("   <- selected on val" if r is best else ""))
    logger.info(f"decoding grid for {out.name} (beam {num_beams}):\n" + "\n".join(lines) +
                (f"\nbase vs results.json BLEU diff: {report['base_vs_results_json']}"
                 if "base_vs_results_json" in report else "") + f"\n-> {out / out_name}")
    _free(model)
    return report


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Evaluation options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--checkpoint", default=None, help="checkpoint directory (relative to base_dir or absolute)")
    ap.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--max_samples", type=int, default=None, help="debug: first N val sentences (test is never cut)")
    ap.add_argument("--results_name", default="results.json", help="results file inside the checkpoint directory")
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0, help="0 = off (original decoding)")
    ap.add_argument("--repetition_penalty", type=float, default=1.0, help="1.0 = off (original decoding)")
    ap.add_argument("--tag", default="", help="suffix of the prediction files; default results file results_<tag>.json")
    ap.add_argument("--decoding_grid", action="store_true",
                    help="compare the DECODING_GRID settings, select on val -> <ckpt>/decoding_grid.json")
    ap.add_argument("--strict_norm_stats", action="store_true",
                    help="a standardized checkpoint without norm_stats.pt is an error (no pose-encoder fallback)")
    ap.add_argument("--dry_run", action="store_true",
                    help="run s2t/train.py's merging / two-stage / evaluation dry run (fake data, CPU)")
    ap.add_argument("--backbone", choices=["byt5", "qwen"], default="qwen", help="--dry_run only")
    args = ap.parse_args(argv)
    if not args.dry_run and not args.checkpoint:
        ap.error("--checkpoint is required")
    if args.tag and args.results_name == "results.json":
        args.results_name = f"results_{args.tag}.json"
    if not args.tag and (args.no_repeat_ngram_size or args.repetition_penalty != 1.0) and not args.decoding_grid:
        ap.error("non-default decoding needs --tag, so the default predictions / results.json are not overwritten")
    if args.checkpoint and not Path(args.checkpoint).is_absolute():
        args.checkpoint = str(Path(args.base_dir) / args.checkpoint)
    return args


def main(argv: list[str] | None = None) -> dict | None:
    """Evaluate one checkpoint (or run the dry run) -> the results dict."""
    setup_logging()
    args = parse_args(argv)
    quiet_http_logs()
    if args.dry_run:
        from lsc_slt.s2t.args import parse_args as parse_train_args
        from lsc_slt.s2t.dry_run import dry_run  # imports this module
        dargs = ["--dry_run", "--dry_run_pipeline", "--backbone", args.backbone] + (["--no_bf16"] if args.no_bf16 else [])
        dry_run(parse_train_args(dargs))
        return None
    ck = Path(args.checkpoint)
    if not (ck / "s2t_config.json").exists():
        sys.exit(f"{ck}: not a checkpoint directory (no s2t_config.json)")
    if args.strict_norm_stats:
        cfg = json.loads((ck / "s2t_config.json").read_text(encoding="utf-8"))
        if cfg.get("standardize") and not (ck / "norm_stats.pt").exists():
            raise FileNotFoundError(f"{ck / 'norm_stats.pt'} missing (--strict_norm_stats)")
    if args.decoding_grid:
        logger.info(f"decoding grid for {ck} on real val + test (beam {args.num_beams})")
        return decoding_grid(ck, args.base_dir, num_beams=args.num_beams, eval_batch_size=args.eval_batch_size,
                             num_workers=args.num_workers, seed=args.seed, no_bf16=args.no_bf16,
                             max_samples=args.max_samples)
    gen = gen_kwargs_of(args.no_repeat_ngram_size, args.repetition_penalty)
    logger.info(f"evaluating {ck} on real {'+'.join(args.splits)} (beam {args.num_beams}, decoding {gen})")
    res = evaluate_checkpoint(ck, args.base_dir, args.splits, args.num_beams, args.eval_batch_size,
                              args.num_workers, args.seed, args.no_bf16, args.max_samples, args.results_name,
                              gen_kwargs=gen, tag=args.tag)
    summary = "  ".join(f"{s}: BLEU {res[s]['bleu']:.2f} chrF {res[s]['chrf']:.2f}" for s in args.splits)
    logger.info(f"RESULT {ck.name} (epoch {res.get('epoch')}): {summary} -> {ck / args.results_name}")
    return res


def cli() -> None:
    """Console-script entry point: main() returns the results, which a script would report as a failure."""
    main()


if __name__ == "__main__":
    main()
