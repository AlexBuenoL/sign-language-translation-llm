"""
Stage 4: Sign2Text baseline: canonical LSC 3D poses (T, 76, 3) + task prompt -> Catalan text.

  --backbone byt5 : google/byt5-base encoder-decoder, inputs_embeds = [prompt | pose]  (Zhang et al. 2024, Fig. 2a)
  --backbone qwen : Qwen/Qwen2.5-3B-Instruct + LoRA (r=16, alpha=32, attention + MLP),
                    inputs_embeds = [chat prompt | pose | chat suffix | target], loss on target tokens only
  --pose_encoder linear (2x frame stride + Linear + LayerNorm) | conv1d_mlp (2 strided convs = 4x + LN + MLP)
  --train_data real (data/train_gt_poses.json) | stitched (data/train_stitched_poses.json); validation is always
               the real data/val_gt_poses.json. Test (data/test_gt_poses.json) is used only with --eval_test.
  --features canonical (default) | relative (hands wrist-relative in hand-size units, face nose-relative)
  --standardize  per-dimension z-score with training-set statistics (pose_encoder.pt buffers + norm_stats.pt);
                 computed by streaming over <= --stats_max_sequences sampled training positions

Synthetic data merging (Stage 6; validation and test stay the real 279 + 279 sentences in every mode):
  --extra_train_json M [M ...]  synthetic manifests (e.g. data/meddialog_stitched_50k.json) added to training
  --real_upsample K             the --train_data manifest is repeated K times (default 1); 0 = synthetic only
  --max_total_train N           keep every upsampled real row, cut the synthetic rows to N - K * n_real
  --init_from DIR               Stage 2: start from DIR's pose encoder + LoRA adapter (byt5: full backbone) and
                                reuse DIR/norm_stats.pt; optimizer and lr schedule start fresh
  --run_name NAME               -> <base_dir>/models/NAME/ (required with the options above)

--optimizer adamw (default) | adafactor, --lr_schedule cosine (default) | constant: the Zhang et al. (2024)
fine-tuning recipe is --optimizer adafactor --lr_schedule constant --lr_pose 5e-4 --lr_backbone 5e-4.

Per epoch: train loss, val loss, val generation (greedy by default) with sacreBLEU and chrF. The best epoch
(BLEU, ties -> chrF -> val loss) is saved to models/s2t_<backbone>_<pose_encoder>_<train_data>/; training stops early
after --patience epochs without improvement (not before --min_epochs). Then the best checkpoint is reloaded
and val (+ test with --eval_test) is decoded with --final_num_beams.

Long runs (full MedDialog, slurm/s2t/full_stage1.sh):
  --eval_every_samples N   evaluate every N samples instead of per epoch (--patience counts evaluations,
                           --min_train_samples replaces --min_epochs); --max_train_samples replaces --epochs
  --select_metric          bleu (default) | chrf | loss;  --val_no_repeat_ngram_size 3 = nr3-guarded val decoding
  --save_at_samples N ...  milestone checkpoints <out>/milestones/samples_<N>/ (complete --init_from checkpoints)
  --lr_schedule constant --warmup_samples N   warmup in samples, then a constant lr (length is only an upper bound)
  resume                   after every evaluation <out>/last/ holds weights + optimizer + scheduler + RNG + counters;
                           re-running the same command continues there (time limits); <out>/train_done.json marks a
                           finished run, which is then skipped. --no_resume starts over.

Usage (cluster):  sbatch slurm/s2t/train.sh --backbone qwen --pose_encoder conv1d_mlp --train_data real
Local check:      python -m lsc_slt.s2t.train --dry_run --backbone {byt5,qwen}   (tiny random backbone, CPU, both encoders)
Re-evaluate:      python -m lsc_slt.s2t.evaluate --checkpoint models/<run_name>       (or --eval_only here)
Merging check:    python -m lsc_slt.s2t.train --dry_run --backbone qwen --dry_run_pipeline   (+ manifests, upsampling,
                  synthetic-only Stage 1 -> --init_from Stage 2 -> s2t/evaluate.py, on fake data)
"""
import argparse
import logging
from pathlib import Path

from lsc_slt.s2t import data as sd, models as sm
from lsc_slt.s2t.metrics import SELECT_KEYS
from lsc_slt.utils.paths import BASE_DIR

logger = logging.getLogger("s2t")


BACKBONE_DEFAULTS = {
    "byt5": {"pose_encoder": "linear", "lr_backbone": 1e-4, "max_target_length": 256, "gradient_checkpointing": False},
    "qwen": {"pose_encoder": "conv1d_mlp", "lr_backbone": 2e-5, "max_target_length": 128, "gradient_checkpointing": True},
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Training options with the backbone defaults filled in and inconsistent combinations rejected."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--backbone", choices=["byt5", "qwen"], default="qwen")
    ap.add_argument("--model_name", default=None, help="HF id/path (default: google/byt5-base | Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--pose_encoder", choices=["linear", "conv1d_mlp"], default=None,
                    help="default: linear for byt5, conv1d_mlp for qwen")
    ap.add_argument("--frame_stride", type=int, default=2, help="frame decimation of the linear encoder (1 = off)")
    ap.add_argument("--train_data", choices=["real", "stitched"], default="real")
    ap.add_argument("--output_dir", default=None, help="default: <base_dir>/models/<run_name> | "
                                                       "<base_dir>/models/s2t_<backbone>_<encoder>_<train_data>")
    ap.add_argument("--run_name", default=None, help="output directory name under <base_dir>/models/")
    # synthetic data merging / two-stage training
    ap.add_argument("--extra_train_json", nargs="+", default=[],
                    help="extra (synthetic) training manifests, relative to base_dir, e.g. data/meddialog_stitched_50k.json")
    ap.add_argument("--real_upsample", type=int, default=1,
                    help="repeat the --train_data manifest K times before merging (0 = extra manifests only)")
    ap.add_argument("--max_total_train", type=int, default=None,
                    help="exact training-set size: all upsampled real rows + a seeded subset of the extra rows")
    ap.add_argument("--extra_subset", choices=["random", "prefix"], default="random",
                    help="--max_total_train cut of the extra rows: seeded random subset | first rows in manifest "
                         "order (nested subsets for the data-scaling runs; the MedDialog manifest is pre-shuffled)")
    ap.add_argument("--init_from", default=None,
                    help="checkpoint dir (relative to base_dir or absolute): pose encoder + LoRA adapter + "
                         "norm_stats.pt initialisation; fresh optimizer / scheduler")
    ap.add_argument("--stats_max_sequences", type=int, default=20000,
                    help="--standardize: sample at most this many training positions for mean/std (0 = all)")
    ap.add_argument("--preload_max_rows", type=int, default=100000,
                    help="training sets with more unique rows are read lazily from disk instead of preloaded")
    ap.add_argument("--features", choices=list(sd.FEATURE_MODES), default="canonical",
                    help="relative: hands relative to their own wrist (hand-size units), face relative to the nose")
    ap.add_argument("--standardize", action="store_true",
                    help="z-score each of the 228 input dims with training-set mean/std (applied by the pose encoder)")
    ap.add_argument("--max_pose_frames", type=int, default=512)
    ap.add_argument("--max_target_length", type=int, default=None, help="target tokens (bytes for byt5): 256 | 128")
    ap.add_argument("--max_samples", type=int, default=None, help="debug: first N train / val sentences only")
    # optimisation
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr_pose", type=float, default=1e-4)
    ap.add_argument("--lr_backbone", type=float, default=None, help="LoRA (qwen, 2e-5) / full model (byt5, 1e-4)")
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw",
                    help="adafactor = Zhang et al. 2024 fine-tuning (no momentum, no parameter scaling, fixed lr)")
    ap.add_argument("--lr_schedule", choices=["cosine", "constant"], default="cosine",
                    help="linear warmup (--warmup_ratio) then cosine decay to 0 | constant (Zhang et al. 2024)")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--warmup_samples", type=int, default=None,
                    help="absolute warmup in training samples (overrides --warmup_ratio; for --lr_schedule constant "
                         "with early stopping, where the planned length is only an upper bound)")
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=None,
                    help="default: on for qwen, off for byt5")
    ap.add_argument("--no_bf16", action="store_true", help="disable bf16 autocast (and the bf16 Qwen base weights)")
    # evaluation / selection
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min_epochs", type=int, default=10,
                    help="no early stop before this epoch (BLEU starts near 0); per-epoch evaluation only")
    ap.add_argument("--num_beams", type=int, default=1, help="beams for the per-epoch validation decode")
    ap.add_argument("--select_metric", choices=list(SELECT_KEYS), default="bleu",
                    help="checkpoint selection / early stopping on val: bleu (ties chrF, loss) | chrf (ties BLEU, "
                         "loss) | loss")
    ap.add_argument("--val_no_repeat_ngram_size", type=int, default=0,
                    help="repetition guard of the per-evaluation val decode (3 = the nr3 setting); 0 = plain")
    ap.add_argument("--val_repetition_penalty", type=float, default=1.0)
    # long runs: sample-based evaluation, milestones, resume
    ap.add_argument("--eval_every_samples", type=int, default=0,
                    help="evaluate (and save the resume state) every N training samples instead of once per epoch; "
                         "--patience then counts evaluations and --min_train_samples replaces --min_epochs")
    ap.add_argument("--max_train_samples", type=int, default=None,
                    help="training length in samples (replaces --epochs); also sizes the lr schedule")
    ap.add_argument("--min_train_samples", type=int, default=0, help="no early stop before this many samples")
    ap.add_argument("--save_at_samples", type=int, nargs="+", default=[],
                    help="milestone checkpoints <out>/milestones/samples_<N>/ (usable with --init_from), each with "
                         "its val metrics")
    ap.add_argument("--save_epoch_ends", action="store_true",
                    help="also a milestone checkpoint <out>/milestones/epoch_<k>/ at the end of every epoch")
    ap.add_argument("--no_resume", action="store_true",
                    help="start from scratch even if <out>/last/train_state.pt exists (deletes the old run state); "
                         "by default an unfinished run resumes and a finished one (train_done.json) is skipped")
    ap.add_argument("--debug_stop_after_samples", type=int, default=None,
                    help="debug: exit right after the first resume-state save at >= N samples (simulated time limit)")
    ap.add_argument("--final_num_beams", type=int, default=5, help="beams for the final decode of the best checkpoint")
    ap.add_argument("--eval_test", action="store_true", help="also decode the held-out real test split at the end")
    ap.add_argument("--eval_only", action="store_true", help="skip training; evaluate the checkpoint in output_dir")
    ap.add_argument("--no_final_eval", action="store_true",
                    help="skip the final beam decode after training (the SLURM scripts run s2t/evaluate.py instead)")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    # verification
    ap.add_argument("--dry_run", action="store_true",
                    help="2 train steps + generate on synthetic (2, 64, 76, 3) poses with a tiny random backbone "
                         "(both pose encoders x {canonical, relative+standardize}); asserts shapes, masks, "
                         "features and loss masking")
    ap.add_argument("--dry_run_full_model", action="store_true",
                    help="with --dry_run: use the real pretrained backbone instead of the tiny one (GPU smoke test)")
    ap.add_argument("--dry_run_pipeline", action="store_true",
                    help="with --dry_run: only the merging / two-stage checks (fake manifests + .npy files)")
    args = ap.parse_args(argv)

    d = BACKBONE_DEFAULTS[args.backbone]
    args.model_name = args.model_name or sm.DEFAULT_MODELS[args.backbone]
    args.pose_encoder = args.pose_encoder or d["pose_encoder"]
    args.lr_backbone = args.lr_backbone if args.lr_backbone is not None else d["lr_backbone"]
    args.max_target_length = args.max_target_length or d["max_target_length"]
    if args.gradient_checkpointing is None:
        args.gradient_checkpointing = d["gradient_checkpointing"]
    if args.real_upsample < 0:
        ap.error("--real_upsample must be >= 0")
    if args.real_upsample == 0 and not args.extra_train_json:
        ap.error("--real_upsample 0 (synthetic only) needs --extra_train_json")
    if args.max_total_train is not None and args.max_total_train < 1:
        ap.error("--max_total_train must be >= 1")
    if args.eval_every_samples < 0 or (args.max_train_samples is not None and args.max_train_samples < 1):
        ap.error("--eval_every_samples must be >= 0 and --max_train_samples >= 1")
    if args.extra_subset == "prefix" and not args.max_total_train:
        logger.warning("--extra_subset prefix has no effect without --max_total_train")
    merged = bool(args.extra_train_json or args.init_from or args.real_upsample != 1 or args.max_total_train)
    if args.output_dir is None and args.run_name:
        args.output_dir = str(Path(args.base_dir) / "models" / args.run_name)
    if args.output_dir is None:
        if merged and not (args.dry_run or args.eval_only):
            ap.error("--extra_train_json / --real_upsample / --max_total_train / --init_from need --run_name (or "
                     "--output_dir), so the real-only default directory is not overwritten")
        args.output_dir = str(Path(args.base_dir) / "models" /
                              f"s2t_{args.backbone}_{args.pose_encoder}_{args.train_data}")
    if args.init_from and not Path(args.init_from).is_absolute():
        args.init_from = str(Path(args.base_dir) / args.init_from)
    if args.init_from and Path(args.init_from).resolve() == Path(args.output_dir).resolve():
        ap.error("--init_from and the output directory must differ")
    if args.pose_encoder != "linear" and args.frame_stride != 2:
        logger.warning("--frame_stride only applies to the linear encoder (conv1d_mlp downsamples 4x itself)")
    return args


def pose_cfg(args: argparse.Namespace, pose_encoder: str | None = None, standardize: bool | None = None) -> dict:
    """Pose-encoder settings for build_s2t (the dry run overrides the encoder type and standardization)."""
    return {"type": pose_encoder or args.pose_encoder, "frame_stride": args.frame_stride, "dropout": args.dropout,
            "standardize": args.standardize if standardize is None else standardize}


def lora_cfg(args: argparse.Namespace) -> dict:
    """LoRA settings for build_s2t (rank, alpha, dropout, target modules)."""
    return {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
            "target_modules": sm.LORA_TARGETS}
