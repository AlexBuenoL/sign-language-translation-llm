"""
Stage 4/6: evaluate a saved Sign2Text checkpoint (9_train_s2t.py output) on the REAL LSC-UPF splits.

  models/<run_name>/  (s2t_config.json, pose_encoder.pt, lora_adapter/ | backbone/, tokenizer/, norm_stats.pt)
    -> decode data/val_gt_poses.json (279) and / or data/test_gt_poses.json (279) with beam search
    -> <ckpt>/{val,test}_predictions_beam<N>.jsonl + <ckpt>/results.json (sacreBLEU, chrF, exact match)

Every checkpoint is evaluated on the same real sentences, whatever it was trained on (real, synthetic-only
Stage 1, joint merge, Stage-2 fine-tune), so the numbers are directly comparable.
Input processing follows the checkpoint, not CLI flags: features / max_pose_frames from s2t_config.json and,
for a checkpoint trained with --standardize, the feature mean / std from <ckpt>/norm_stats.pt (checked against the
pose encoder's stored buffers). Checkpoints written before norm_stats.pt existed (the 9b sweep runs) fall back to
those buffers with a warning; --strict_norm_stats makes a missing norm_stats.pt an error instead.

Decoding (default = plain beam search, as during training): --no_repeat_ngram_size N blocks any repeated token
N-gram, --repetition_penalty r > 1 down-weights already generated tokens; --tag names the prediction / results
files so the default ones are not overwritten. --decoding_grid decodes val + test with every setting of
9_train_s2t.DECODING_GRID (model loaded once), SELECTS ON VAL (BLEU, ties chrF) and writes <ckpt>/decoding_grid.json
(results.json untouched); test is decoded for every setting but never used for the choice.

Usage (cluster, normally chained by the 13_run_s2t_*.sh scripts):
  python 10_eval_s2t.py --checkpoint models/q07_1.5b_conv_rel_meddialog50k_ft --splits val test
  python 10_eval_s2t.py --checkpoint models/<run> --decoding_grid               (14_run_decoding_grid.sh)
  python 10_eval_s2t.py --checkpoint models/<run> --no_repeat_ngram_size 3 --tag nr3
Local check:
  python 10_eval_s2t.py --dry_run      (= 9_train_s2t.py --dry_run --dry_run_pipeline: fake data, tiny backbone)
"""
import argparse
import importlib.util
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
logger = logging.getLogger("s2t")


def _train_module():
    spec = importlib.util.spec_from_file_location("train_s2t", REPO / "9_train_s2t.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv=None):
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
                    help="run 9_train_s2t.py's merging / two-stage / evaluation dry run (fake data, CPU)")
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


def main(argv=None):
    args = parse_args(argv)
    tr = _train_module()
    tr.quiet_http_logs()
    if args.dry_run:
        dargs = ["--dry_run", "--dry_run_pipeline", "--backbone", args.backbone] + (["--no_bf16"] if args.no_bf16 else [])
        tr.dry_run(tr.parse_args(dargs))
        return None
    ck = Path(args.checkpoint)
    if not (ck / "s2t_config.json").exists():
        sys.exit(f"{ck}: not a checkpoint directory (no s2t_config.json)")
    if args.strict_norm_stats:
        import json
        cfg = json.loads((ck / "s2t_config.json").read_text(encoding="utf-8"))
        if cfg.get("standardize") and not (ck / "norm_stats.pt").exists():
            raise FileNotFoundError(f"{ck / 'norm_stats.pt'} missing (--strict_norm_stats)")
    if args.decoding_grid:
        logger.info(f"decoding grid for {ck} on real val + test (beam {args.num_beams})")
        return tr.decoding_grid(ck, args.base_dir, num_beams=args.num_beams, eval_batch_size=args.eval_batch_size,
                                num_workers=args.num_workers, seed=args.seed, no_bf16=args.no_bf16,
                                max_samples=args.max_samples)
    gen = tr.gen_kwargs_of(args.no_repeat_ngram_size, args.repetition_penalty)
    logger.info(f"evaluating {ck} on real {'+'.join(args.splits)} (beam {args.num_beams}, decoding {gen})")
    res = tr.evaluate_checkpoint(ck, args.base_dir, args.splits, args.num_beams, args.eval_batch_size,
                                 args.num_workers, args.seed, args.no_bf16, args.max_samples, args.results_name,
                                 gen_kwargs=gen, tag=args.tag)
    summary = "  ".join(f"{s}: BLEU {res[s]['bleu']:.2f} chrF {res[s]['chrf']:.2f}" for s in args.splits)
    logger.info(f"RESULT {ck.name} (epoch {res.get('epoch')}): {summary} -> {ck / args.results_name}")
    return res


if __name__ == "__main__":
    main()
