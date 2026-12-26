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

Long runs (full MedDialog, 16_run_full_stage1.sh):
  --eval_every_samples N   evaluate every N samples instead of per epoch (--patience counts evaluations,
                           --min_train_samples replaces --min_epochs); --max_train_samples replaces --epochs
  --select_metric          bleu (default) | chrf | loss;  --val_no_repeat_ngram_size 3 = nr3-guarded val decoding
  --save_at_samples N ...  milestone checkpoints <out>/milestones/samples_<N>/ (complete --init_from checkpoints)
  --lr_schedule constant --warmup_samples N   warmup in samples, then a constant lr (length is only an upper bound)
  resume                   after every evaluation <out>/last/ holds weights + optimizer + scheduler + RNG + counters;
                           re-running the same command continues there (time limits); <out>/train_done.json marks a
                           finished run, which is then skipped. --no_resume starts over.

Usage (cluster):  sbatch 9_run_train_s2t.sh --backbone qwen --pose_encoder conv1d_mlp --train_data real
Local check:      python 9_train_s2t.py --dry_run --backbone {byt5,qwen}   (tiny random backbone, CPU, both encoders)
Re-evaluate:      python 10_eval_s2t.py --checkpoint models/<run_name>       (or --eval_only here)
Merging check:    python 9_train_s2t.py --dry_run --backbone qwen --dry_run_pipeline   (+ manifests, upsampling,
                  synthetic-only Stage 1 -> --init_from Stage 2 -> 10_eval_s2t.py, on fake data)
"""
import argparse
import contextlib
import gc
import importlib.util
import json
import logging
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import s2t_dataset as sd
import s2t_models as sm

BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
BACKBONE_DEFAULTS = {
    "byt5": {"pose_encoder": "linear", "lr_backbone": 1e-4, "max_target_length": 256, "gradient_checkpointing": False},
    "qwen": {"pose_encoder": "conv1d_mlp", "lr_backbone": 2e-5, "max_target_length": 128, "gradient_checkpointing": True},
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger("s2t")


def quiet_http_logs():
    for name in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.WARNING)


def parse_args(argv=None):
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
                    help="skip the final beam decode after training (the SLURM scripts run 10_eval_s2t.py instead)")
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


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def use_bf16(args):
    return (not args.no_bf16) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def autocast(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def pose_cfg(args, pose_encoder=None, standardize=None):
    return {"type": pose_encoder or args.pose_encoder, "frame_stride": args.frame_stride, "dropout": args.dropout,
            "standardize": args.standardize if standardize is None else standardize}


FEATURE_BLOCKS = {"pose": slice(0, 33), "left_hand": slice(33, 96), "right_hand": slice(96, 159), "face": slice(159, 228)}


def log_std_summary(std, what):
    std = np.asarray(std)
    summary = ", ".join(f"{k} {std[sl].min():.3f}/{np.median(std[sl]):.3f}/{std[sl].max():.3f}"
                        for k, sl in FEATURE_BLOCKS.items())
    logger.info(f"standardization stats {what}; std min/median/max per block: {summary}")


def apply_feature_stats(model, ds, max_sequences=None, seed=42):
    """Training-set mean/std (streaming, <= max_sequences sampled positions) -> pose encoder buffers."""
    mean, std, info = sd.feature_stats(ds, max_sequences=max_sequences or None, seed=seed)
    model.pose_encoder.set_feature_stats(mean, std)
    log_std_summary(std, f"from {info['n_positions']} train positions ({info['n_unique_sequences']} sequences, "
                         f"{info['n_frames']} frames{', sampled' if info['sampled'] else ''})")
    return mean, std, info


def setup_standardization(args, model, train_ds, out):
    """--standardize: Stage 1 / single stage computes the stats on its own training data; Stage 2 (--init_from)
    reuses <init_from>/norm_stats.pt (the scaling the pre-trained pose encoder expects). Either way the stats are
    written to <out>/norm_stats.pt and equal the pose encoder's buffers."""
    if args.init_from:
        mean, std, info = sm.load_norm_stats(args.init_from, fallback_to_encoder=True)
        pe = model.pose_encoder                       # load_init_weights already copied the buffers
        assert torch.equal(pe.feat_mean.cpu(), mean) and torch.equal(pe.feat_std.cpu(), std), \
            f"{args.init_from}: norm_stats.pt != pose_encoder.pt buffers"
        pe.set_feature_stats(mean, std)
        info = {**info, "source": f"init_from:{args.init_from}"}
        log_std_summary(std, f"reused from {args.init_from} (not recomputed on the Stage-2 data)")
    else:
        mean, std, info = apply_feature_stats(model, train_ds, args.stats_max_sequences, args.seed)
        info = {**info, "source": "computed", "features": args.features}
    sm.save_norm_stats(out, mean, std, info)
    return info


def build_optimizer(args, model, total_steps):
    """AdamW | Adafactor over the pose-encoder / backbone parameter groups + warmup-cosine | warmup-constant."""
    from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
    groups = model.param_groups(args.lr_pose, args.lr_backbone, args.weight_decay)
    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(groups, lr=args.lr_pose, scale_parameter=False, relative_step=False, warmup_init=False)
    else:
        opt = torch.optim.AdamW(groups)
    warmup = warmup_steps(args, total_steps)
    if args.lr_schedule == "constant":
        sched = get_constant_schedule_with_warmup(opt, warmup)
    else:
        sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    return opt, sched


def warmup_steps(args, total_steps):
    if args.warmup_samples is not None:
        return math.ceil(args.warmup_samples / (args.batch_size * args.grad_accum))
    return int(args.warmup_ratio * total_steps)


def lora_cfg(args):
    return {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
            "target_modules": sm.LORA_TARGETS}


def text_metrics(hyps, refs):
    import sacrebleu
    return {"bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 4),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 4),
            "exact_match": round(100.0 * sum(h == r for h, r in zip(hyps, refs)) / max(1, len(refs)), 4)}


# --select_metric -> comparison key of a val metrics dict (larger is better)
SELECT_KEYS = {"bleu": lambda m: (m["bleu"], m["chrf"], -m["loss"]),
               "chrf": lambda m: (m["chrf"], m["bleu"], -m["loss"]),
               "loss": lambda m: (-m["loss"], m["bleu"], m["chrf"])}


def to_device(batch, device):
    return batch["poses"].to(device, non_blocking=True), batch["pose_attention_mask"].to(device, non_blocking=True)


@torch.no_grad()
def evaluate(model, loader, device, bf16, num_beams, compute_loss=True, max_new_tokens=None, gen_kwargs=None):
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


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def checkpoint_meta(args, extra=None):
    return {"base_model": args.model_name, "train_data": args.train_data, "max_pose_frames": args.max_pose_frames,
            "features": args.features, "standardize": args.standardize, "init_from": args.init_from,
            "extra_train_json": list(args.extra_train_json), "real_upsample": args.real_upsample,
            "max_total_train": args.max_total_train, "extra_subset": args.extra_subset,
            "lora": lora_cfg(args) if args.backbone == "qwen" else None, "args": vars(args), **(extra or {})}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(args, which):
    rel = sd.TRAIN_MANIFESTS[args.train_data] if which == "train" else sd.EVAL_MANIFESTS[which]
    split = sd.EXPECTED_SPLIT[args.train_data] if which == "train" else sd.EXPECTED_SPLIT[which]
    rows = sd.load_manifest(args.base_dir, rel, expected_split=split)
    return rows[:args.max_samples] if args.max_samples and which != "test" else rows


TRAIN_ROW_KEYS = ("sentence_idx", "id", "ca", "pose_path", "num_frames", "split")


def load_train_set(args, val_rows, test_rows):
    """--train_data manifest x --real_upsample + --extra_train_json manifests (cut to --max_total_train)
    -> PoseTextDataset over the unique rows (+ index of training positions), composition info."""
    base_rows = load_split(args, "train") if args.real_upsample > 0 else []
    extra_rows, info = [], {}
    for rel in args.extra_train_json:
        rows = sd.load_manifest(args.base_dir, rel, expected_split="train")
        rows = rows[:args.max_samples] if args.max_samples else rows
        rows = [{k: r[k] for k in TRAIN_ROW_KEYS if k in r} for r in rows]   # ~834k rows: drop en / lemmas / ...
        logger.info(f"extra train manifest {rel}: {len(rows)} rows")
        extra_rows += rows
    extra_rows, n_dup = sd.dedup_rows(extra_rows)
    extra_rows, n_overlap = sd.drop_text_overlap(extra_rows, val_rows, test_rows)
    if n_dup or n_overlap:
        logger.info(f"extra rows: dropped {n_dup} repeated pose files, {n_overlap} sentences identical to a "
                    f"val/test sentence")
    sd.check_disjoint(("train", base_rows), ("extra", extra_rows), ("val", val_rows), ("test", test_rows))
    rows, index, comp = sd.compose_train_rows(base_rows, extra_rows, args.real_upsample, args.max_total_train,
                                              seed=42,       # fixed: the same synthetic subset for every --seed
                                              subset=args.extra_subset)
    comp.update(train_data=args.train_data, extra_train_json=list(args.extra_train_json),
                extra_dropped_duplicates=n_dup, extra_dropped_eval_text_overlap=n_overlap)
    lazy = len(rows) > args.preload_max_rows
    name = f"train[{args.train_data}x{args.real_upsample}" + (f"+{len(args.extra_train_json)} extra]" if
                                                              args.extra_train_json else "]")
    ds = sd.PoseTextDataset(rows, args.base_dir, args.max_pose_frames, name=name, features=args.features,
                            index=index, lazy=lazy)
    comp["lazy"] = lazy
    logger.info(f"training composition: {comp['n_real_positions']} real ({comp['n_real_unique']} x "
                f"{args.real_upsample}) + {comp['n_extra']} extra = {comp['n_total']} rows per epoch "
                f"(real fraction {comp['real_fraction']:.3f})")
    return ds, comp


def make_loader(ds, batch_size, shuffle, args):
    g = torch.Generator().manual_seed(args.seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=sd.collate_s2t, generator=g,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


class EpochSampler(torch.utils.data.Sampler):
    """Training order: one fixed permutation per (seed, epoch), started at position `start` (resume mid-epoch).
    It does not touch the global RNGs, so a resumed run sees exactly the batches of the uninterrupted run."""

    def __init__(self, n, seed, epoch, start=0):
        self.n, self.seed, self.epoch, self.start = n, seed, epoch, start

    def order(self):
        return np.random.default_rng([self.seed, self.epoch]).permutation(self.n)

    def __iter__(self):
        return iter(self.order()[self.start:].tolist())

    def __len__(self):
        return self.n - self.start


def train_loader_for_epoch(ds, args, epoch, start_batch=0):
    """Training DataLoader of one epoch from micro-batch start_batch on. Its own generator seeds the workers, so
    creating a loader does not consume the global torch RNG (dropout stays identical after a resume)."""
    sampler = EpochSampler(len(ds), args.seed, epoch, start_batch * args.batch_size)
    g = torch.Generator().manual_seed(args.seed * 100003 + epoch)
    return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, collate_fn=sd.collate_s2t, generator=g,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------- #
# Resume state (<out>/last/): model weights (save_s2t layout) + optimizer / scheduler / counters / RNG states
# --------------------------------------------------------------------------- #
STATE_DIR, STATE_FILE, DONE_FILE, MILESTONE_DIR = "last", "train_state.pt", "train_done.json", "milestones"
# settings that must not change between a run and its resumption (the others, e.g. --patience, may)
RESUME_KEYS = ("backbone", "model_name", "pose_encoder", "frame_stride", "features", "standardize", "train_data",
               "extra_train_json", "real_upsample", "max_total_train", "extra_subset", "init_from", "max_pose_frames",
               "max_target_length", "max_samples", "batch_size", "grad_accum", "lr_pose", "lr_backbone", "optimizer",
               "lr_schedule", "weight_decay", "warmup_ratio", "warmup_samples", "dropout", "lora_r", "lora_alpha",
               "lora_dropout", "epochs", "max_train_samples", "eval_every_samples", "select_metric",
               "val_no_repeat_ngram_size", "val_repetition_penalty", "num_beams", "seed")


def resume_fingerprint(args, n_train):
    return {**{k: getattr(args, k) for k in RESUME_KEYS}, "n_train": n_train}


def find_resume_state(out):
    for name in (STATE_DIR, STATE_DIR + ".old"):                 # .old: a crash in the middle of the swap
        if (out / name / STATE_FILE).exists():
            return out / name
    return None


def reset_run_dir(out):
    """Fresh start: remove the state of an earlier (unfinished or --no_resume) run in the same directory."""
    for name in (STATE_DIR, STATE_DIR + ".old", STATE_DIR + ".tmp", MILESTONE_DIR):
        shutil.rmtree(out / name, ignore_errors=True)
    (out / DONE_FILE).unlink(missing_ok=True)


def rng_states():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_states(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def save_resume_state(out, model, opt, sched, state, meta):
    """-> <out>/last/ (written to last.tmp/, then swapped in, so a kill during the save keeps the previous state)."""
    tmp, last, old = out / (STATE_DIR + ".tmp"), out / STATE_DIR, out / (STATE_DIR + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    sm.save_s2t(model, tmp, meta)
    torch.save({"state": state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": rng_states()},
               tmp / STATE_FILE)
    if last.exists():
        shutil.rmtree(old, ignore_errors=True)
        last.rename(old)
    tmp.rename(last)
    shutil.rmtree(old, ignore_errors=True)


def load_resume_state(path, fingerprint):
    ck = torch.load(path / STATE_FILE, map_location="cpu", weights_only=False)      # our own file (RNG states)
    have = ck["state"]["fingerprint"]
    diff = {k: (have.get(k), v) for k, v in fingerprint.items() if have.get(k) != v}
    if diff:
        raise ValueError(f"cannot resume {path}: settings changed since the interrupted run "
                         f"{ {k: f'{a!r} -> {b!r}' for k, (a, b) in diff.items()} }; restore them or pass --no_resume "
                         f"(retrains from scratch)")
    return ck


def total_train_steps(args, n_train):
    """Optimizer steps of the planned run (--max_train_samples, else --epochs full passes) and its epochs/samples."""
    nb = math.ceil(n_train / args.batch_size)
    per_epoch = math.ceil(nb / args.grad_accum)
    if not args.max_train_samples:
        return per_epoch * args.epochs, args.epochs, args.epochs * n_train
    full, rem = divmod(args.max_train_samples, n_train)
    steps = full * per_epoch + math.ceil(math.ceil(rem / args.batch_size) / args.grad_accum)
    return steps, full + (rem > 0), args.max_train_samples


def save_milestone(model, out, name, meta, standardize):
    d = out / MILESTONE_DIR / name
    shutil.rmtree(d, ignore_errors=True)
    sm.save_s2t(model, d, meta)
    if standardize:                                       # makes the milestone a complete --init_from checkpoint
        shutil.copy2(out / sm.NORM_STATS, d / sm.NORM_STATS)
    return d


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(args):
    """Train; the val-best checkpoint goes to <out>/. Evaluation once per epoch (default) or every
    --eval_every_samples samples; after every evaluation the resume state is written to <out>/last/, so a job
    killed by the time limit continues where it stopped when the same command is run again. A finished run writes
    <out>/train_done.json and is skipped when re-run. -> the train_done dict (None if interrupted on purpose)."""
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = use_bf16(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / DONE_FILE
    if done_path.exists() and not args.no_resume:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        logger.info(f"{out} already finished ({DONE_FILE}: {done.get('stop_reason')}, best at "
                    f"{(done.get('best_at') or {}).get('samples')} samples) -> not retrained (--no_resume retrains)")
        return done
    resume_dir = None if args.no_resume else find_resume_state(out)
    if resume_dir is None:
        reset_run_dir(out)
    logger.info(f"backbone={args.backbone} ({args.model_name}) pose_encoder={args.pose_encoder} "
                f"train_data={args.train_data} features={args.features} standardize={args.standardize} "
                f"device={device} bf16={bf16} -> {out}")
    logger.info(f"optimizer={args.optimizer} lr_schedule={args.lr_schedule} lr_pose={args.lr_pose:.1e} "
                f"lr_backbone={args.lr_backbone:.1e} wd={args.weight_decay} warmup={args.warmup_samples or args.warmup_ratio} "
                f"batch={args.batch_size}x{args.grad_accum} dropout={args.dropout} seed={args.seed} "
                f"select={args.select_metric} val decoding nr={args.val_no_repeat_ngram_size} "
                f"rp={args.val_repetition_penalty}")

    val_rows, test_rows = load_split(args, "val"), load_split(args, "test")
    init_cfg = check_init_compat(args) if args.init_from else None
    train_ds, composition = load_train_set(args, val_rows, test_rows)
    (out / "train_composition.json").write_text(json.dumps(composition, indent=2), encoding="utf-8")
    val_ds = sd.PoseTextDataset(val_rows, args.base_dir, args.max_pose_frames, name="val[real]",
                                features=args.features)
    val_loader = make_loader(val_ds, args.eval_batch_size, False, args)
    n_train = len(train_ds)
    fingerprint = resume_fingerprint(args, n_train)
    ck = load_resume_state(resume_dir, fingerprint) if resume_dir else None

    model = sm.build_s2t(args.backbone, args.model_name, pose_cfg(args), args.max_target_length, lora_cfg(args),
                         backbone_dtype=torch.bfloat16 if bf16 else torch.float32,
                         gradient_checkpointing=args.gradient_checkpointing)
    if ck:                                                # the interrupted run's weights (incl. Stage-2 init)
        sm.load_init_weights(model, resume_dir)
        run_meta = ck["state"]["run_meta"]
    else:
        init_summary = None
        if args.init_from:
            init_summary = sm.load_init_weights(model, args.init_from)
            logger.info(f"initialised from {args.init_from} (epoch {init_cfg.get('epoch')}, val BLEU "
                        f"{(init_cfg.get('val_metrics') or {}).get('bleu')}): {init_summary}")
        run_meta = {"train_composition": composition, "init_summary": init_summary, "norm_stats": None}
    model = model.to(device)
    if args.standardize:                                  # training data only: val/test never leak into the stats
        if ck:                                            # never recomputed on resume: the run's own norm_stats.pt
            mean, std, _ = sm.load_norm_stats(out)
            pe = model.pose_encoder
            assert torch.equal(pe.feat_mean.cpu(), mean) and torch.equal(pe.feat_std.cpu(), std), \
                f"{out / sm.NORM_STATS} != the resume state's pose encoder buffers"
        else:
            run_meta["norm_stats"] = setup_standardization(args, model, train_ds, out)
    n_pose = sum(p.numel() for p in model.pose_encoder.parameters())
    n_bb = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    logger.info(f"trainable params: pose encoder {n_pose / 1e6:.2f}M, backbone {n_bb / 1e6:.2f}M")

    total, n_epochs, max_samples = total_train_steps(args, n_train)
    opt, sched = build_optimizer(args, model, total)
    trainable = [p for g in opt.param_groups for p in g["params"]]
    nb = math.ceil(n_train / args.batch_size)             # micro-batches per epoch
    sample_mode = args.eval_every_samples > 0
    val_gen = gen_kwargs_of(args.val_no_repeat_ngram_size, args.val_repetition_penalty)
    milestones = sorted(set(args.save_at_samples))
    log_path = out / "train_log.jsonl"
    if ck:
        st = ck["state"]
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        set_rng_states(ck["rng"])
        kept = [ln for ln in log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("samples", 0) <= st["samples"]] if log_path.exists() else []
        log_path.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")   # drop evals after the state
        st["resumes"] = st.get("resumes", 0) + 1
        logger.info(f"RESUMED from {resume_dir}: epoch {st['epoch']} micro-batch {st['batch']}/{nb}, step "
                    f"{st['step']}/{total}, {st['samples']:,}/{max_samples:,} samples, {st['n_evals']} evals, best "
                    f"{st['best_at']}, {st['bad_evals']} evals without improvement")
    else:
        st = {"epoch": 1, "batch": 0, "step": 0, "samples": 0, "best": None, "best_at": None, "bad_evals": 0,
              "n_evals": 0, "next_eval": args.eval_every_samples, "milestones_done": [], "train_seconds": 0.0,
              "fingerprint": fingerprint, "run_meta": run_meta, "resumes": 0}
        log_path.write_text("", encoding="utf-8")
    logger.info(f"plan: {n_train:,} rows/epoch, up to {n_epochs} epochs = {max_samples:,} samples = {total:,} steps "
                f"(warmup {warmup_steps(args, total)}); evaluation "
                + (f"every {args.eval_every_samples:,} samples, patience {args.patience} evals, min "
                   f"{args.min_train_samples:,} samples" if sample_mode else
                   f"every epoch, patience {args.patience}, min epoch {args.min_epochs}")
                + (f"; milestones {milestones}" if milestones else ""))

    stop_reason, interrupted = None, False
    t_mark, run_loss, n_loss = time.time(), 0.0, 0
    while stop_reason is None and st["epoch"] <= n_epochs:
        epoch = st["epoch"]
        loader = train_loader_for_epoch(train_ds, args, epoch, st["batch"])
        model.train()
        opt.zero_grad(set_to_none=True)
        i = st["batch"]
        for batch in loader:
            poses, mask = to_device(batch, device)
            with autocast(device, bf16):
                loss, _ = model(poses, mask, batch["texts"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} micro-batch {i}: {loss.item()}")
            (loss / args.grad_accum).backward()
            run_loss, n_loss = run_loss + loss.item(), n_loss + 1
            st["samples"] += len(batch["texts"])
            i += 1
            if i % args.grad_accum and i != nb:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["step"] += 1
            epoch_done = i == nb
            st["epoch"], st["batch"] = (epoch + 1, 0) if epoch_done else (epoch, i)   # where a resume continues
            if st["step"] % args.log_every == 0:
                logger.info(f"epoch {epoch} step {st['step']}/{total} samples {st['samples']:,} loss "
                            f"{run_loss / max(1, n_loss):.4f} lr_pose {sched.get_last_lr()[0]:.2e}")
            finished = st["samples"] >= max_samples
            due_ms = [m for m in milestones if m not in st["milestones_done"] and st["samples"] >= m]
            epoch_ms = args.save_epoch_ends and epoch_done
            due_eval = (st["samples"] >= st["next_eval"] or finished) if sample_mode else epoch_done
            if not (due_eval or due_ms or epoch_ms):
                continue

            # ---- evaluation on the real val split (every evaluation counts for --patience)
            val, rows = evaluate(model, val_loader, device, bf16, args.num_beams, gen_kwargs=val_gen)
            val.update(output_stats(rows))
            key = SELECT_KEYS[args.select_metric](val)
            improved = st["best"] is None or key > tuple(st["best"])
            st["n_evals"] += 1
            st["train_seconds"] += time.time() - t_mark
            names = [f"samples_{m}" for m in due_ms] + ([f"epoch_{epoch}"] if epoch_ms else [])
            rec = {"epoch": epoch, "epoch_float": round(st["samples"] / n_train, 4), "step": st["step"],
                   "samples": st["samples"], "train_loss": round(run_loss / max(1, n_loss), 5),
                   **{f"val_{k}": v for k, v in val.items()}, "improved": improved,
                   "lr_pose": float(sched.get_last_lr()[0]), "minutes": round((time.time() - t_mark) / 60, 2),
                   "hours_total": round(st["train_seconds"] / 3600, 3), **({"milestones": names} if names else {})}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"eval {st['n_evals']} (epoch {epoch}, {st['samples']:,} samples): train_loss "
                        f"{rec['train_loss']:.4f} | val loss {val['loss']:.4f} BLEU {val['bleu']:.2f} chrF "
                        f"{val['chrf']:.2f} looped {val['looped']} (beams={args.num_beams}, nr="
                        f"{args.val_no_repeat_ngram_size}){' *best*' if improved else ''}")
            for r in rows[:3]:
                logger.info(f"   ref: {r['ref']}\n   hyp: {r['hyp']}")
            here = {"epoch": epoch, "samples": st["samples"], "step": st["step"]}
            meta = checkpoint_meta(args, {**here, "val_metrics": val, "select_metric": args.select_metric,
                                          **run_meta})
            if improved:
                st["best"], st["best_at"], st["bad_evals"] = list(key), {**here, "val": val}, 0
                sm.save_s2t(model, out, meta)
                write_jsonl(out / "val_predictions.jsonl", rows)
            else:
                st["bad_evals"] += 1
            for name in names:
                d = save_milestone(model, out, name, meta, args.standardize)
                write_jsonl(d / "val_predictions.jsonl", rows)
                logger.info(f"milestone checkpoint -> {d}")
            st["milestones_done"] += due_ms
            if sample_mode:
                st["next_eval"] = (st["samples"] // args.eval_every_samples + 1) * args.eval_every_samples
            can_stop = st["samples"] >= args.min_train_samples and (sample_mode or epoch >= args.min_epochs)
            if st["bad_evals"] >= args.patience and can_stop:
                stop_reason = (f"early stopping: {st['bad_evals']} evaluations without improvement (best at "
                               f"{st['best_at']['samples']:,} samples)")
            elif finished:
                stop_reason = f"planned length reached ({max_samples:,} samples)"
            save_resume_state(out, model, opt, sched, st, meta)
            if stop_reason is None and args.debug_stop_after_samples and st["samples"] >= args.debug_stop_after_samples:
                stop_reason, interrupted = "debug_stop_after_samples", True
            t_mark, run_loss, n_loss = time.time(), 0.0, 0
            model.train()
            if stop_reason:
                break
    if stop_reason is None:
        stop_reason = f"planned length reached ({max_samples:,} samples)"
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if interrupted:
        logger.info(f"stopped on purpose after {st['samples']:,} samples (resume state in {out / STATE_DIR})")
        return None
    done = {"stop_reason": stop_reason, "select_metric": args.select_metric, "best_key": st["best"],
            "best_at": st["best_at"], "samples_seen": st["samples"], "steps": st["step"], "evals": st["n_evals"],
            "epochs_planned": n_epochs, "max_samples": max_samples, "n_train": n_train,
            "train_hours": round(st["train_seconds"] / 3600, 3), "resumes": st.get("resumes", 0),
            "milestones": st["milestones_done"]}
    done_path.write_text(json.dumps(done, indent=2), encoding="utf-8")
    b = st["best_at"]
    logger.info(f"{stop_reason}. Best ({args.select_metric}) at epoch {b['epoch']} / {b['samples']:,} samples: BLEU "
                f"{b['val']['bleu']:.2f} chrF {b['val']['chrf']:.2f} loss {b['val']['loss']:.4f} -> {out}")
    return done


def check_init_compat(args):
    """--init_from must hold a checkpoint of the same architecture and input features -> its s2t_config."""
    ck = Path(args.init_from)
    if not (ck / "s2t_config.json").exists() or not (ck / "pose_encoder.pt").exists():
        raise FileNotFoundError(f"--init_from {ck}: no checkpoint (s2t_config.json / pose_encoder.pt)")
    cfg = json.loads((ck / "s2t_config.json").read_text(encoding="utf-8"))
    errors = []
    if cfg["backbone"] != args.backbone:
        errors.append(f"backbone {cfg['backbone']} != {args.backbone}")
    if args.backbone == "qwen":
        if cfg["base_model"] != args.model_name:
            errors.append(f"base model {cfg['base_model']} != {args.model_name}")
        want = lora_cfg(args)
        have = cfg.get("lora") or {}
        for k in ("r", "alpha", "target_modules"):
            if have.get(k) != want[k]:
                errors.append(f"lora {k} {have.get(k)} != {want[k]}")
    pe = cfg["pose_encoder"]
    if pe["type"] != args.pose_encoder:
        errors.append(f"pose encoder {pe['type']} != {args.pose_encoder}")
    if pe["type"] == "linear" and pe.get("frame_stride") != args.frame_stride:
        errors.append(f"frame_stride {pe.get('frame_stride')} != {args.frame_stride}")
    if cfg.get("features", "canonical") != args.features:
        errors.append(f"features {cfg.get('features', 'canonical')} != {args.features}")
    if bool(cfg.get("standardize", False)) != bool(args.standardize):
        errors.append(f"standardize {cfg.get('standardize', False)} != {args.standardize}")
    if errors:
        raise ValueError(f"--init_from {ck} is incompatible: " + "; ".join(errors))
    if cfg.get("max_pose_frames", args.max_pose_frames) != args.max_pose_frames:
        logger.warning(f"--init_from was trained with max_pose_frames {cfg.get('max_pose_frames')}, now "
                       f"{args.max_pose_frames}")
    return cfg


# Decoding settings compared by decoding_grid() (name, no_repeat_ngram_size, repetition_penalty); "base" = the
# original decoding (plain beam search), so its numbers reproduce results.json.
DECODING_GRID = [("base", 0, 1.0), ("nr3", 3, 1.0), ("nr4", 4, 1.0), ("rp1.1", 0, 1.1), ("rp1.2", 0, 1.2),
                 ("nr3_rp1.1", 3, 1.1)]


def gen_kwargs_of(no_repeat_ngram_size=0, repetition_penalty=1.0):
    return {"no_repeat_ngram_size": int(no_repeat_ngram_size), "repetition_penalty": float(repetition_penalty)}


def _words(t):
    import re
    return re.findall(r"\w+|[^\w\s]", t.lower())


def is_looped(hyp, min_repeats=4, max_n=3):
    """A word / punctuation n-gram (n <= max_n) repeated >= min_repeats times in a row ('sí, sí, sí, sí, ...')."""
    w = _words(hyp)
    for n in range(1, max_n + 1):
        for i in range(len(w) - min_repeats * n + 1):
            g = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == g for k in range(1, min_repeats)):
                return True
    return False


def output_stats(rows):
    """Repetition / length diagnostics of decoded rows: looped outputs, hypothesis / reference word-length ratio."""
    hyp_len = sum(len(r["hyp"].split()) for r in rows)
    ref_len = sum(len(r["ref"].split()) for r in rows)
    return {"looped": sum(is_looped(r["hyp"]) for r in rows), "len_ratio": round(hyp_len / max(1, ref_len), 3),
            "max_hyp_words": max((len(r["hyp"].split()) for r in rows), default=0)}


def load_for_eval(ckpt_dir, no_bf16=False):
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


def eval_loaders(cfg, base_dir, splits, eval_batch_size, num_workers, seed, max_samples=None):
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


def evaluate_checkpoint(ckpt_dir, base_dir, splits=("val",), num_beams=5, eval_batch_size=16, num_workers=2,
                        seed=42, no_bf16=False, max_samples=None, results_name="results.json", gen_kwargs=None,
                        tag=""):
    """Reload a saved checkpoint, decode the REAL val / test split(s) -> <ckpt>/<split>_predictions_beam<N>[_<tag>].jsonl
    + <ckpt>/<results_name>. Uses the checkpoint's own feature mode / frame cap (s2t_config.json), and with
    standardization its norm_stats.pt (shared by final_eval and 10_eval_s2t.py). gen_kwargs: decoding options."""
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


def decoding_grid(ckpt_dir, base_dir, configs=DECODING_GRID, num_beams=5, eval_batch_size=16, num_workers=2, seed=42,
                  no_bf16=False, max_samples=None, out_name="decoding_grid.json"):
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


def final_eval(args):
    """Reload the best checkpoint; decode val (+ test) with --final_num_beams -> results.json + predictions."""
    return evaluate_checkpoint(args.output_dir, args.base_dir, ["val", "test"] if args.eval_test else ["val"],
                               args.final_num_beams, args.eval_batch_size, args.num_workers, args.seed, args.no_bf16,
                               max_samples=args.max_samples)


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def strict_fp32():
    """Disable TF32 (cuDNN convs use it by default on Ampere+: ~1e-3 relative error) for exact-ish comparisons."""
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


def synthetic_poses(rng, B=2, T=64):
    """(B, T, 76, 3) raw-unit skeletons (shoulders ~0.25 apart, hips below) with random motion."""
    from s2t_dataset import N_KP
    x = 0.5 + 0.05 * rng.standard_normal((B, T, N_KP, 3)).astype(np.float32)
    x[:, :, 3, 0] -= 0.125      # left shoulder   (POSE_NAMES order: nose, l/r ear, l/r shoulder, ..., l/r hip)
    x[:, :, 4, 0] += 0.125      # right shoulder
    x[:, :, 9:11, 1] += 0.5     # hips lower in the image
    return x


def check_relative_features(raw, max_frames):
    """relative_features(): pose block untouched, hands / face in their own units, degenerate blocks -> 0."""
    can = sd.prepare_pose(raw, max_frames, "canonical").reshape(-1, 76, 3)
    rel = sd.prepare_pose(raw, max_frames, "relative").reshape(-1, 76, 3)
    assert np.array_equal(rel[:, :11], can[:, :11]), "pose block must stay canonical"
    for sl in sd.HANDS:
        h = rel[:, sl]
        assert (h[:, sd.HAND_WRIST] == 0).all(), "hand lm0 must be the origin"
        size = np.median(np.linalg.norm(h[:, sd.HAND_MIDDLE_MCP] - h[:, sd.HAND_WRIST], axis=-1))
        assert abs(size - 1) < 1e-4, f"hand size {size}"
    f = rel[:, sd.FACE]
    eye = np.median(np.linalg.norm(f[:, sd.FACE_EYE_OUTER[0]] - f[:, sd.FACE_EYE_OUTER[1]], axis=-1))
    assert abs(eye - 1) < 1e-4, f"eye distance {eye}"
    lost = raw.copy()
    lost[:, sd.HANDS[0]] = lost[:, 7:8]                              # left hand never seen: collapsed onto the wrist
    lost[:, sd.FACE] = lost[:, 0:1]                                  # face never seen: at the nose
    rel_lost = sd.prepare_pose(lost, max_frames, "relative").reshape(-1, 76, 3)
    assert np.isfinite(rel_lost).all() and (rel_lost[:, sd.HANDS[0]] == 0).all() and (rel_lost[:, sd.FACE] == 0).all()
    assert np.array_equal(rel_lost[:, sd.HANDS[1]], rel[:, sd.HANDS[1]]), "other blocks must be unaffected"


def _strip_special(seq, model):
    """Generated ids of one row -> the real tokens (drop the ByT5 decoder start, cut at eos / padding)."""
    special = {model.tokenizer.eos_token_id, model.tokenizer.pad_token_id, getattr(model, "eos_id", None)}
    out = list(seq)
    if model.kind == "byt5" and out and out[0] == model.tokenizer.pad_token_id:
        out = out[1:]
    for i, t in enumerate(out):
        if t in special:
            return out[:i]
    return out


def check_decoding_options(model, poses, mask, device, bf16, greedy, tag):
    """Default decoding is unchanged; no_repeat_ngram_size N leaves no repeated token N-gram; repetition_penalty runs."""
    with torch.no_grad(), autocast(device, bf16):
        same = model.generate(poses, mask, num_beams=1, max_new_tokens=8, no_repeat_ngram_size=0,
                              repetition_penalty=1.0)
        free, free_ids = model.generate(poses, mask, num_beams=1, max_new_tokens=32, return_ids=True)
        _, ids = model.generate(poses, mask, num_beams=2, max_new_tokens=32, no_repeat_ngram_size=2, return_ids=True)
        model.generate(poses, mask, num_beams=2, max_new_tokens=8, repetition_penalty=1.2)
    assert same == greedy, "explicit default decoding options changed the output"
    reps_free = 0
    for row_free, row in zip(free_ids.tolist(), ids.tolist()):
        tf, t = _strip_special(row_free, model), _strip_special(row, model)
        bigrams = list(zip(t, t[1:]))
        assert len(bigrams) == len(set(bigrams)), f"repeated bigram despite no_repeat_ngram_size=2: {t}"
        reps_free += len(list(zip(tf, tf[1:]))) - len(set(zip(tf, tf[1:])))
    logger.info(f"{tag} decoding options ok: default unchanged, no_repeat_ngram_size=2 -> no repeated token bigram "
                f"(plain greedy repeated {reps_free}), repetition_penalty runs")


def dry_run_one(args, pose_encoder, features, standardize, model_dir, device, bf16, tmp):
    seed_all(args.seed)
    rng = np.random.default_rng(0)
    raw = synthetic_poses(rng)                                       # (2, 64, 76, 3)
    assert raw.shape == (2, 64, 76, 3)
    lengths = [64, 41]                                               # 2nd sequence padded -> exercises masks
    texts = ["Et fa mal el cap?", "Ara farem una exploració, pots estirar-te a la llitera."]
    if features == "relative":
        check_relative_features(raw[0], args.max_pose_frames)
    ds = sd.PoseTextDataset.from_arrays([raw[0], raw[1, :lengths[1]]], texts, args.max_pose_frames,
                                        features=features)
    batch = sd.collate_s2t([ds[0], ds[1]])
    poses, mask = to_device(batch, device)
    assert poses.shape == (2, 64, sd.FEAT_DIM) and poses.dtype == torch.float32, poses.shape
    assert mask.dtype == torch.bool and mask.sum(1).tolist() == lengths
    assert torch.isfinite(poses).all() and (poses[1, lengths[1]:] == 0).all()
    canon = poses[0].reshape(-1, 76, 3).cpu().numpy()                # pose block (both modes): hips 0, shoulders 1
    assert np.allclose(np.median(0.5 * (canon[:, 9] + canon[:, 10]), 0), 0, atol=1e-5)
    assert abs(np.median(np.linalg.norm(canon[:, 3] - canon[:, 4], axis=-1)) - 1) < 1e-4
    capped = sd.prepare_pose(synthetic_poses(rng, 1, 700)[0], args.max_pose_frames)
    assert capped.shape == (args.max_pose_frames, sd.FEAT_DIM), capped.shape

    model = sm.build_s2t(args.backbone, model_dir, pose_cfg(args, pose_encoder, standardize), args.max_target_length,
                         lora_cfg(args), backbone_dtype=torch.bfloat16 if bf16 else torch.float32,
                         gradient_checkpointing=args.gradient_checkpointing).to(device)
    pe = model.pose_encoder
    tag = f"[{args.backbone}/{pose_encoder}/{features}{'+std' if standardize else ''}]"

    # --- standardization: stats from the "training" data, z-scored valid frames, padding kept at 0
    if standardize:
        mean, std, info = apply_feature_stats(model, ds)
        assert info["n_positions"] == len(ds) and not info["sampled"]
        assert mean.shape == std.shape == (sd.FEAT_DIM,) and (std >= sd.STD_FLOOR).all()
        with torch.no_grad():
            z = pe._normalize(poses, mask)
        valid = z[mask]                                              # (sum of lengths, 228)
        assert valid.mean(0).abs().max() < 1e-4, "standardized train frames must have mean 0"
        assert (z[~mask] == 0).all(), "padded frames must stay 0 after standardization"
        logger.info(f"{tag} standardization ok: |mean| {valid.mean(0).abs().max():.1e}, "
                    f"std range {valid.std(0).min():.3f}..{valid.std(0).max():.3f} (constant dims -> 0)")
    else:
        assert not hasattr(pe, "feat_mean"), "no standardization buffers without --standardize"

    # --- pose encoder: output lengths + padding invariance
    model.eval()
    with torch.no_grad(), strict_fp32():
        h, hm = pe(poses, mask)
        exp = sm.pose_out_lengths(pe.config, torch.tensor(lengths)).tolist()
        assert hm.sum(1).tolist() == exp, (hm.sum(1).tolist(), exp)
        assert h.shape[:2] == hm.shape and h.size(-1) == pe.config["d_model"]
        assert (h[~hm] == 0).all(), "padded encoder outputs must be zero"
        h1, _ = pe(poses[1:, :lengths[1]], mask[1:, :lengths[1]])
        diff = (h[1, :exp[1]] - h1[0, :exp[1]]).abs().max().item()
        tol = 1e-4 if device.type == "cuda" else 1e-5     # different cuDNN algorithms per length: fp32 rounding only
        assert diff < tol, f"encoder output depends on batch padding (max diff {diff:.2e} >= {tol:.0e})"
    logger.info(f"{tag} pose encoder: (2, 64, 228) -> {tuple(h.shape)}, valid lengths {exp} (padding-invariant, max diff {diff:.1e})")

    # --- loss masking + batch invariance of the per-sample target logits
    with torch.no_grad(), autocast(device, bf16):
        loss, ex = model(poses, mask, texts)
        _, ex1 = model(poses[1:, :lengths[1]], mask[1:, :lengths[1]], texts[1:])
    labels = ex["labels"]
    assert torch.isfinite(loss), loss
    if args.backbone == "qwen":
        ctx = ex["ctx_lens"]
        n_pre, n_suf = model.prefix_ids.numel(), model.suffix_ids.numel()
        assert ctx == [n_pre + n + n_suf for n in exp], (ctx, exp)
        for i, t in enumerate(ex["target_ids"]):
            assert (labels[i, :ctx[i]] == -100).all(), "prompt/pose positions must be ignored"
            assert labels[i, ctx[i]:ctx[i] + len(t)].tolist() == t and (labels[i, ctx[i] + len(t):] == -100).all()
            assert t[-1] == model.eos_id and ex["attention_mask"][i].sum().item() == ctx[i] + len(t)
            assert model.tokenizer.decode(t[:-1]) == texts[i], model.tokenizer.decode(t[:-1])
        assert (labels != -100).sum().item() == sum(len(t) for t in ex["target_ids"])
        n0 = ctx[1] + len(ex["target_ids"][1])                       # sample 1 alone vs. inside the batch
        a, b = ex["logits"][1, ctx[1] - 1:n0 - 1].float(), ex1["logits"][0, ctx[1] - 1:n0 - 1].float()
        logger.info(f"{tag} prompt prefix {n_pre} + pose {exp} + suffix {n_suf} tokens; loss on "
                    f"{(labels != -100).sum().item()} target tokens only")
    else:
        n_prompt = model.prompt_ids.numel()
        assert ex["attention_mask"].sum(1).tolist() == [n_prompt + n for n in exp]
        dec = model.tokenizer.batch_decode(labels.masked_fill(labels == -100, model.tokenizer.pad_token_id),
                                           skip_special_tokens=True)
        assert dec == texts, dec
        n1 = (labels[1] != -100).sum().item()
        assert labels[1, n1 - 1].item() == model.tokenizer.eos_token_id
        a, b = ex["logits"][1, :n1].float(), ex1["logits"][0, :n1].float()
        logger.info(f"{tag} encoder input = prompt {n_prompt} + pose {exp}; labels end with </s>, padding = -100")
    if bf16:     # bf16 kernels differ slightly with sequence length: require the same predictions, ~same logits
        agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        assert agree >= 0.9 and (a - b).abs().mean() < 0.1, f"padding changes predictions ({agree:.2f} agree)"
    else:
        assert torch.allclose(a, b, atol=1e-4), f"target logits depend on batch padding (max diff {(a - b).abs().max()})"

    # --- 2 optimisation steps: gradients reach the pose encoder and the trainable backbone params only
    model.train()
    opt, sched = build_optimizer(args, model, 2)               # --optimizer / --lr_schedule as on the cluster
    before = {k: v.detach().clone() for k, v in pe.state_dict().items()}
    for step in range(2):
        with autocast(device, bf16):
            loss, _ = model(poses, mask, texts)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pe.parameters()), "pose encoder grads"
        trainable = [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad]
        assert trainable and all(p.grad is not None for _, p in trainable), "backbone grads missing"
        frozen = [n for n, p in model.backbone.named_parameters() if not p.requires_grad]
        if args.backbone == "qwen":
            assert all("lora_" in n for n, _ in trainable), "only LoRA weights may train"
            assert all(p.dtype == torch.float32 for _, p in trainable), "LoRA weights must be fp32"
            assert frozen
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        logger.info(f"{tag} train step {step + 1}: loss {loss.item():.4f}")
    assert any(not torch.equal(before[k], v) for k, v in pe.state_dict().items()), "pose encoder did not update"
    n_tr = sum(p.numel() for _, p in trainable)
    logger.info(f"{tag} trainable backbone params {n_tr:,} ({len(frozen)} frozen tensors)")

    # --- generation (greedy + beam) and metrics
    model.eval()
    with torch.no_grad(), autocast(device, bf16):
        greedy = model.generate(poses, mask, num_beams=1, max_new_tokens=8)
        beam = model.generate(poses, mask, num_beams=2, max_new_tokens=8)
    assert len(greedy) == len(beam) == 2 and all(isinstance(s, str) for s in greedy + beam)
    check_decoding_options(model, poses, mask, device, bf16, greedy, tag)
    m = text_metrics(greedy, texts)
    logger.info(f"{tag} generate ok (random weights -> noise): greedy {greedy!r} | metrics {m}")

    # --- checkpoint round trip
    ck = Path(tmp) / f"ck_{args.backbone}_{pose_encoder}_{features}"
    meta = checkpoint_meta(args, {"epoch": 0, "features": features, "standardize": standardize})
    meta["base_model"] = model_dir
    sm.save_s2t(model, ck, meta)
    with torch.no_grad(), autocast(device, bf16):
        l0 = model(poses, mask, texts)[0].float().item()
    pe_state = {k: v.detach().cpu().clone() for k, v in pe.state_dict().items()}
    del model, pe, opt, sched                        # free the backbone before reloading (one 3B copy on a 16 GB GPU)
    gc.collect()
    torch.cuda.empty_cache()
    re_model, cfg = sm.load_s2t(ck, backbone_dtype=torch.bfloat16 if bf16 else torch.float32, device=device)
    assert ("feat_mean" in pe_state) == standardize and cfg["features"] == features
    for k, v in pe_state.items():
        assert torch.equal(v, re_model.pose_encoder.state_dict()[k].cpu()), f"pose encoder mismatch {k}"
    with torch.no_grad(), autocast(device, bf16):
        assert re_model.generate(poses, mask, num_beams=1, max_new_tokens=8) == greedy, "reloaded model differs"
        l1 = re_model(poses, mask, texts)[0].float().item()
    assert abs(l0 - l1) < (1e-2 if bf16 else 1e-5), f"reloaded loss differs: {l0} vs {l1}"
    logger.info(f"{tag} checkpoint save/reload ok (loss {l0:.4f} == {l1:.4f}): {sorted(p.name for p in ck.iterdir())}")
    del re_model
    gc.collect()
    torch.cuda.empty_cache()


def check_composition():
    """compose_train_rows at the real sizes (2,228 LSC-UPF train rows, 50,000 MedDialog rows); no files."""
    real = [{"sentence_idx": i, "pose_path": f"r/{i}.npy", "ca": f"r{i}"} for i in range(2228)]
    synth = [{"sentence_idx": -1 - i, "pose_path": f"s/{i}.npy", "ca": f"s{i}"} for i in range(50000)]
    is_real = lambda r: r["sentence_idx"] >= 0
    # real only (the baseline): unchanged, one position per row
    rows, index, info = sd.compose_train_rows(real, [], 1)
    assert rows == real and index == list(range(2228)) and info["n_total"] == 2228
    # --real_upsample 0: synthetic-only pre-training
    rows, index, info = sd.compose_train_rows(real, synth, 0)
    assert len(index) == 50000 and not any(is_real(rows[j]) for j in index) and info["n_real_positions"] == 0
    rows, index, _ = sd.compose_train_rows(real, synth, 0, max_total=20000)
    assert len(index) == len(set(index)) == 20000 and not any(is_real(rows[j]) for j in index)
    small, big = (sd.compose_train_rows(real, synth, 0, max_total=n, subset="prefix")[0] for n in (10000, 20000))
    assert small == synth[:10000] and big == synth[:20000], "prefix subsets must be the nested manifest prefixes"
    # --real_upsample 5 --max_total_train 50000: 11,140 real positions (each sentence 5x) + 38,860 synthetic
    rows, index, info = sd.compose_train_rows(real, synth, 5, max_total=50000)
    n_real = sum(is_real(rows[j]) for j in index)
    counts = np.bincount([j for j in index if is_real(rows[j])], minlength=2228)
    syn = [rows[j]["sentence_idx"] for j in index if not is_real(rows[j])]
    assert len(index) == 50000 and n_real == 11140 and (counts == 5).all(), (len(index), n_real)
    assert len(syn) == len(set(syn)) == 38860 and info["real_fraction"] == round(11140 / 50000, 4)
    assert len(rows) == 2228 + 38860, "upsampled rows must not be duplicated in memory"
    rows2, index2, _ = sd.compose_train_rows(real, synth, 5, max_total=50000)
    assert rows2 == rows and index2 == index, "synthetic subset must be deterministic"
    _, _, info = sd.compose_train_rows(real, synth[:100], 5, max_total=50000)          # not enough synthetic rows
    assert info["n_total"] == 11240
    for bad in ((real, [], 0, None), (real, synth, 5, 10000), (real, synth, -1, None)):
        try:
            sd.compose_train_rows(*bad)
        except ValueError:
            continue
        raise AssertionError(f"compose_train_rows accepted {bad[2:]}")
    logger.info("[pipeline] composition ok: real x1 = 2,228; upsample 0 -> 50,000 synthetic only; upsample 5 + "
                "max_total 50,000 -> 11,140 real (5 x 2,228) + 38,860 synthetic (seeded, deterministic)")


def check_streaming_stats(rng):
    """feature_stats: streaming == np.mean / np.std over the concatenated frames (with repeats), sampling cap."""
    arrays = [synthetic_poses(rng, 1, int(T))[0] for T in rng.integers(20, 90, size=7)]
    ds = sd.PoseTextDataset.from_arrays(arrays, [f"t{i}" for i in range(7)], features="relative")
    ds.index = [0, 1, 2, 3, 4, 5, 6, 0, 0, 3]                         # upsampled positions count once per position
    X = np.concatenate([ds.items[j]["poses"] for j in ds.index]).astype(np.float64)
    mean, std, info = sd.feature_stats(ds)
    assert np.allclose(mean, X.mean(0), atol=1e-5) and np.allclose(std, np.maximum(X.std(0), sd.STD_FLOOR), atol=1e-5)
    assert info["n_positions"] == 10 and info["n_unique_sequences"] == 7 and info["n_frames"] == len(X)
    _, _, info = sd.feature_stats(ds, max_sequences=4, seed=1)
    assert info["sampled"] and info["n_positions"] == 4
    logger.info("[pipeline] streaming standardization stats == concatenated mean/std (incl. upsampled repeats); "
                "sampling cap ok")


def write_fake_base(base, rng):
    """Fake <base>/data manifests + .npy: real train / val / test (raw units) and two overlapping synthetic manifests
    whose motion is 3x larger (different standardization stats than the real data)."""
    texts = ["Et fa mal el cap?", "Has pres la medicació avui?", "Respira fons.", "On et fa mal?",
             "Tens febre des de fa dies?", "Torna d'aquí a una setmana."]

    def make(kind, n, idx0, split, amp=1.0, text_of=None):
        rows = []
        for i in range(n):
            T = int(rng.integers(24, 80))
            x = synthetic_poses(rng, 1, T)[0]
            x = 0.5 + amp * (x - 0.5)
            rel = f"data/poses/{kind}/{i}.npy"
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            np.save(base / rel, x.astype(np.float32))
            idx = idx0 + i if idx0 >= 0 else idx0 - i
            rows.append({"sentence_idx": idx, "ca": text_of(i) if text_of else texts[i % len(texts)] + f" {kind}{i}",
                         "pose_path": rel, "num_frames": T, "split": split})
        return rows

    real = {"train": make("train", 6, 0, "train"), "val": make("val", 3, 100, "val"),
            "test": make("test", 3, 200, "test")}
    synth = make("synth", 20, -1, "train", amp=3.0)
    synth[7]["ca"] = real["test"][1]["ca"].upper()               # verbatim test sentence -> must be dropped
    (base / "data").mkdir(exist_ok=True)
    for split, rows in real.items():
        (base / f"data/{split}_gt_poses.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (base / "data/fake_synth_a.json").write_text(json.dumps(synth[:14], ensure_ascii=False), encoding="utf-8")
    (base / "data/fake_synth_b.json").write_text(json.dumps(synth[10:], ensure_ascii=False), encoding="utf-8")
    return real, synth                                            # b repeats 4 rows of a


def _log_records(run_dir):
    drop = ("minutes", "hours_total")
    return [{k: v for k, v in json.loads(ln).items() if k not in drop}
            for ln in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


def _trained_tensors(ck_dir):
    """pose encoder state + LoRA adapter tensors of a save_s2t() directory."""
    from peft import load_peft_weights
    out = {f"pe.{k}": v for k, v in torch.load(ck_dir / "pose_encoder.pt", map_location="cpu")["state_dict"].items()}
    if (ck_dir / "lora_adapter").exists():
        out.update({f"lora.{k}": v for k, v in load_peft_weights(str(ck_dir / "lora_adapter"), device="cpu").items()})
    return out


def check_long_run(args, base, common, synth_flags):
    """Long-run machinery on fake data: sample-based evaluation, milestones (usable with --init_from), nr3-guarded val
    decoding, chrF selection, warmup_samples + constant lr, prefix subsets; an interrupted run resumed with the same
    command ends bit-identical to the uninterrupted one; changed settings are refused; a finished run is skipped."""
    models = base / "models"
    long = common + synth_flags + ["--real_upsample", "0", "--extra_subset", "prefix", "--max_total_train", "15",
                                   "--batch_size", "2", "--grad_accum", "2", "--eval_every_samples", "8",
                                   "--max_train_samples", "40", "--save_at_samples", "12", "24",
                                   "--select_metric", "chrf", "--val_no_repeat_ngram_size", "3",
                                   "--lr_schedule", "constant", "--warmup_samples", "8", "--patience", "100"]
    a = parse_args(long + ["--run_name", "long_a"])
    done = train(a)
    ra = models / "long_a"
    recs = _log_records(ra)
    # 15 rows, micro-batch 2, accum 2 -> steps of 4 samples (3 at each epoch end): 4 8 12 15 | 19 23 27 30 | 34 38 42
    assert [r["samples"] for r in recs] == [8, 12, 19, 27, 34, 42], [r["samples"] for r in recs]
    assert [r.get("milestones") for r in recs] == [None, ["samples_12"], None, ["samples_24"], None, None]
    assert all(abs(r["lr_pose"] - a.lr_pose) < 1e-12 for r in recs), "constant lr after 2 warmup steps"
    assert all("val_looped" in r and "val_chrf" in r for r in recs)
    assert done["samples_seen"] == 42 and done["steps"] == 11 and done["evals"] == 6 and done["epochs_planned"] == 3
    best = max(recs, key=lambda r: (r["val_chrf"], r["val_bleu"], -r["val_loss"]))
    assert done["best_at"]["samples"] == best["samples"], "selection must follow --select_metric chrf"
    comp = json.loads((ra / "train_composition.json").read_text(encoding="utf-8"))
    assert comp["n_extra"] == 15 and comp["extra_subset"] == "prefix" and comp["n_extra_available"] == 19, comp
    for m in ("samples_12", "samples_24"):
        d = ra / MILESTONE_DIR / m
        cfg = json.loads((d / "s2t_config.json").read_text(encoding="utf-8"))
        assert (d / sm.NORM_STATS).exists() and (d / "val_predictions.jsonl").exists() and "val_metrics" in cfg
    assert json.loads((ra / MILESTONE_DIR / "samples_24/s2t_config.json").read_text())["samples"] == 27
    # interrupted after the first resume-state save at >= 20 samples (the evaluation at 27), then resumed
    b_args = long + ["--run_name", "long_b"]
    assert train(parse_args(b_args + ["--debug_stop_after_samples", "20"])) is None
    rb = models / "long_b"
    assert not (rb / DONE_FILE).exists() and (rb / STATE_DIR / STATE_FILE).exists()
    assert [r["samples"] for r in _log_records(rb)] == [8, 12, 19, 27]
    with open(rb / "train_log.jsonl", "a", encoding="utf-8") as f:            # an evaluation logged after the state
        f.write(json.dumps({"samples": 30, "val_bleu": -1}) + "\n")
    try:
        train(parse_args(b_args + ["--lr_pose", "2e-4"]))
    except ValueError as e:
        logger.info(f"[pipeline] resume with changed settings refused: {str(e)[:110]}...")
    else:
        raise AssertionError("resume accepted a changed --lr_pose")
    done_b = train(parse_args(b_args))
    assert done_b["resumes"] == 1 and done_b["samples_seen"] == 42 and done_b["best_at"] == done["best_at"]
    assert _log_records(rb) == recs, "resumed run's evaluations differ from the uninterrupted run"
    for sub in (STATE_DIR, f"{MILESTONE_DIR}/samples_24", "."):
        ta, tb = _trained_tensors(ra / sub), _trained_tensors(rb / sub)
        assert ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta), f"{sub}: weights differ"
    before = (rb / "train_log.jsonl").read_bytes()
    assert train(parse_args(b_args))["samples_seen"] == 42 and (rb / "train_log.jsonl").read_bytes() == before
    # a milestone is a complete Stage-1 checkpoint for --init_from
    a2 = parse_args(common + ["--run_name", "from_milestone", "--init_from", f"models/long_a/{MILESTONE_DIR}/samples_12"])
    check_init_compat(a2)
    fresh = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    sm.load_init_weights(fresh, a2.init_from)
    ms = _trained_tensors(Path(a2.init_from))
    assert all(torch.equal(v.cpu(), ms[f"pe.{k}"]) for k, v in fresh.pose_encoder.state_dict().items())
    mean, std, _ = sm.load_norm_stats(a2.init_from)
    assert torch.equal(mean, ms["pe.feat_mean"]) and torch.equal(std, ms["pe.feat_std"])
    del fresh
    gc.collect()
    logger.info("[pipeline] long-run training ok: evaluation every 8 samples + milestones 12 / 24, chrF selection, "
                "constant lr after warmup_samples, prefix subset; interrupted + resumed run == uninterrupted run "
                "(log, last/, milestone and best weights bit-identical); changed settings refused; finished run "
                "skipped; milestone loads with --init_from")


def dry_run_pipeline(args, model_dir, tmp):
    """Merging + two-stage path end to end on fake data with the tiny backbone: Stage 1 synthetic only
    (--real_upsample 0, lazy loading, sampled stats) -> joint (--real_upsample 5 --max_total_train) ->
    Stage 2 (--init_from, real only) -> 10_eval_s2t.py. Checks composition files, norm_stats.pt reuse and the
    weight initialisation."""
    rng = np.random.default_rng(1)
    check_composition()
    check_streaming_stats(rng)
    base = Path(tmp) / "fake_base"
    base.mkdir()
    real, synth = write_fake_base(base, rng)
    common = ["--base_dir", str(base), "--backbone", args.backbone, "--model_name", model_dir,
              "--pose_encoder", "conv1d_mlp", "--features", "relative", "--standardize", "--max_target_length", "24",
              "--epochs", "1", "--min_epochs", "1", "--batch_size", "4", "--grad_accum", "1", "--eval_batch_size", "4",
              "--num_workers", "0", "--log_every", "1000", "--no_final_eval"]
    if args.no_bf16:
        common.append("--no_bf16")
    synth_flags = ["--extra_train_json", "data/fake_synth_a.json", "data/fake_synth_b.json"]

    def composition(name):
        return json.loads((base / "models" / name / "train_composition.json").read_text(encoding="utf-8"))

    # CLI guards
    for bad in (["--real_upsample", "0"], synth_flags):                   # no extras | no --run_name
        try:
            parse_args(common + bad)
        except SystemExit:
            continue
        raise AssertionError(f"parse_args accepted {bad}")

    # --- Stage 1: synthetic only, lazily loaded (> --preload_max_rows), stats from 8 sampled positions
    a1 = parse_args(common + synth_flags + ["--run_name", "stage1", "--real_upsample", "0",
                                            "--preload_max_rows", "5", "--stats_max_sequences", "8"])
    train(a1)
    s1 = base / "models" / "stage1"
    c1 = composition("stage1")
    assert c1["n_real_positions"] == 0 and c1["extra_dropped_duplicates"] == 4, c1
    assert c1["extra_dropped_eval_text_overlap"] == 1 and c1["n_total"] == 19 and c1["lazy"], c1
    ns1 = torch.load(s1 / sm.NORM_STATS)
    assert ns1["info"]["sampled"] and ns1["info"]["n_positions"] == 8 and ns1["info"]["source"] == "computed"
    pe1 = torch.load(s1 / "pose_encoder.pt")["state_dict"]
    assert torch.equal(pe1["feat_mean"], ns1["mean"]) and torch.equal(pe1["feat_std"], ns1["std"])
    keep = [r for r in synth if r["ca"] != synth[7]["ca"]]
    lazy_ds = sd.PoseTextDataset(keep[:3], base, a1.max_pose_frames, features="relative", lazy=True)
    eager_ds = sd.PoseTextDataset(keep[:3], base, a1.max_pose_frames, features="relative")
    assert all(np.array_equal(lazy_ds[i]["poses"], eager_ds[i]["poses"]) for i in range(3)), "lazy != preloaded"
    logger.info(f"[pipeline] stage 1 (--real_upsample 0) ok: {c1['n_total']} synthetic rows "
                f"(4 duplicate pose files + 1 test-sentence overlap dropped), lazy loading, norm_stats.pt == buffers")
    check_long_run(args, base, common, synth_flags)

    # --- Method 1: joint merge, --real_upsample 5 --max_total_train 40 -> 30 real + 10 synthetic positions
    a_j = parse_args(common + synth_flags + ["--run_name", "joint", "--real_upsample", "5", "--max_total_train", "40"])
    train(a_j)
    cj = composition("joint")
    assert (cj["n_real_positions"], cj["n_extra"], cj["n_total"], cj["lazy"]) == (30, 10, 40, False), cj
    nsj = torch.load(base / "models/joint" / sm.NORM_STATS)
    assert nsj["info"]["n_positions"] == 40 and not nsj["info"]["sampled"]
    logger.info("[pipeline] joint (--real_upsample 5 --max_total_train 40) ok: 30 real (6 x 5) + 10 synthetic")

    # --- Stage 2: --init_from stage 1 (relative path, resolved against base_dir), real only
    a2 = parse_args(common + ["--run_name", "stage2", "--init_from", "models/stage1", "--real_upsample", "1",
                              "--lr_pose", "3e-5", "--lr_backbone", "5e-6"])
    assert a2.init_from == str(s1)
    # the initialised model computes exactly what the Stage-1 checkpoint computes (one model in memory at a time)
    ds = sd.PoseTextDataset(real["val"], base, a2.max_pose_frames, features="relative")
    batch = sd.collate_s2t([ds[0], ds[1]])

    def val_loss(model):
        model.eval()
        with torch.no_grad():
            loss = model(batch["poses"], batch["pose_attention_mask"], batch["texts"])[0].item()
        del model
        gc.collect()
        return loss

    l_ref = val_loss(sm.load_s2t(s1)[0])
    fresh = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    summary = sm.load_init_weights(fresh, a2.init_from)
    l_fresh = val_loss(fresh)
    empty = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    empty.pose_encoder.set_feature_stats(ns1["mean"], ns1["std"])
    l_empty = val_loss(empty)
    del fresh, empty
    assert abs(l_fresh - l_ref) < 1e-5, f"--init_from model differs from stage 1: {l_fresh} vs {l_ref}"
    assert abs(l_fresh - l_empty) > 1e-6, "--init_from did not change the model"
    train(a2)
    s2 = base / "models" / "stage2"
    c2 = composition("stage2")
    assert (c2["n_real_positions"], c2["n_extra"], c2["n_total"]) == (6, 0, 6), c2
    ns2 = torch.load(s2 / sm.NORM_STATS)
    pe2 = torch.load(s2 / "pose_encoder.pt")["state_dict"]
    assert torch.equal(ns2["mean"], ns1["mean"]) and torch.equal(ns2["std"], ns1["std"]), "stage 2 recomputed stats"
    assert torch.equal(pe2["feat_mean"], ns1["mean"]) and ns2["info"]["source"] == f"init_from:{s1}"
    own, _, _ = sd.feature_stats(sd.PoseTextDataset(real["train"], base, a2.max_pose_frames, features="relative"))
    assert not np.allclose(own, ns1["mean"].numpy(), atol=1e-3), "fake real / synthetic stats should differ"
    cfg2 = json.loads((s2 / "s2t_config.json").read_text(encoding="utf-8"))
    assert cfg2["init_from"] == str(s1) and cfg2["init_summary"]["pose_encoder_tensors"] == len(pe1)
    logger.info(f"[pipeline] stage 2 (--init_from) ok: weights loaded ({summary}; loss {l_fresh:.4f} == stage-1 "
                f"{l_ref:.4f}, random init {l_empty:.4f}); norm_stats.pt reused, not recomputed on the real data")
    try:
        check_init_compat(parse_args([a if a != "relative" else "canonical" for a in common] +
                                     ["--run_name", "bad", "--init_from", str(s1)]))
    except ValueError as e:
        logger.info(f"[pipeline] incompatible --init_from rejected: {str(e)[:100]}...")
    else:
        raise AssertionError("--init_from with other --features was accepted")

    # --- 10_eval_s2t.py on the Stage-2 checkpoint (val + test), then the norm_stats.pt safeguards
    spec = importlib.util.spec_from_file_location("eval_s2t", Path(__file__).resolve().parent / "10_eval_s2t.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    eval_args = ["--base_dir", str(base), "--checkpoint", "models/stage2", "--splits", "val", "test",
                 "--num_beams", "2", "--eval_batch_size", "4", "--num_workers", "0", "--strict_norm_stats"]
    res = ev.main(eval_args + (["--no_bf16"] if args.no_bf16 else []))
    assert res["test"]["n"] == 3 and res["val"]["n"] == 3 and res["norm_stats"]["file"] == str(s2 / sm.NORM_STATS)
    assert (s2 / "test_predictions_beam2.jsonl").exists() and (s2 / "results.json").exists()
    torch.save({**ns2, "mean": ns2["mean"] + 1.0}, s2 / sm.NORM_STATS)            # mixed-up checkpoint directory
    try:
        ev.main(eval_args)
    except ValueError:
        pass
    else:
        raise AssertionError("norm_stats.pt that disagrees with pose_encoder.pt was accepted")
    (s2 / sm.NORM_STATS).unlink()                                               # pre-norm_stats.pt checkpoint
    try:
        ev.main(eval_args)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("--strict_norm_stats accepted a checkpoint without norm_stats.pt")
    res = ev.main([a for a in eval_args if a != "--strict_norm_stats"])          # fallback: pose encoder buffers
    assert res["norm_stats"]["source"] == "pose_encoder.pt buffers"
    # decoding options: a tagged run never overwrites the default files; the grid reproduces results.json (base)
    loose = [a for a in eval_args if a != "--strict_norm_stats"]
    try:
        ev.main(loose + ["--no_repeat_ngram_size", "3"])
    except SystemExit:
        pass
    else:
        raise AssertionError("non-default decoding without --tag was accepted")
    before = (s2 / "results.json").read_bytes()
    res3 = ev.main(loose + ["--no_repeat_ngram_size", "3", "--tag", "nr3"])
    assert res3["decoding"] == {"no_repeat_ngram_size": 3, "repetition_penalty": 1.0}
    assert (s2 / "results_nr3.json").exists() and (s2 / "test_predictions_beam2_nr3.jsonl").exists()
    grid = ev.main(loose + ["--decoding_grid"])
    assert (s2 / "results.json").read_bytes() == before, "the decoding grid / tagged eval changed results.json"
    assert [c["name"] for c in grid["configs"]] == [n for n, _, _ in DECODING_GRID]
    assert grid["selected"] == max(grid["configs"], key=lambda c: (c["val"]["bleu"], c["val"]["chrf"]))["name"]
    assert grid["base_vs_results_json"] == {"val": 0.0, "test": 0.0}, grid["base_vs_results_json"]
    assert all((s2 / f"{sp}_predictions_beam2_dec-{n}.jsonl").exists() for n, _, _ in DECODING_GRID
               for sp in ("val", "test"))
    assert all("looped" in c["val"] and "len_ratio" in c["test"] for c in grid["configs"])
    logger.info("[pipeline] decoding options ok: --tag keeps results.json, --decoding_grid selects on val and its "
                "'base' setting reproduces results.json exactly")
    logger.info(f"[pipeline] 10_eval_s2t.py ok: val/test decoded with the checkpoint's norm_stats.pt; mismatching / "
                f"missing norm_stats.pt rejected (strict) or replaced by the encoder buffers (legacy)")


def dry_run(args):
    device = torch.device("cuda" if (args.dry_run_full_model and torch.cuda.is_available()) else "cpu")
    bf16 = use_bf16(args) and device.type == "cuda"
    tmp = tempfile.mkdtemp(prefix="s2t_dry_")
    try:
        if args.dry_run_full_model:
            model_dir = args.model_name
        else:
            model_dir = sm.make_tiny_checkpoint(args.backbone, args.model_name, Path(tmp) / "tiny_backbone")
            logger.info(f"tiny random {args.backbone} backbone with the {args.model_name} tokenizer -> {model_dir}")
        if not args.dry_run_pipeline:
            for features, standardize in (("canonical", False), ("relative", True)):
                for enc in ("linear", "conv1d_mlp"):
                    dry_run_one(args, enc, features, standardize, model_dir, device, bf16, tmp)
        dry_run_pipeline(args, model_dir, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info(f"DRY RUN OK ({args.backbone}; device={device}, bf16={bf16})")


def main():
    args = parse_args()
    quiet_http_logs()
    if args.dry_run:
        dry_run(args)
        return
    if not args.eval_only and train(args) is None:
        return                                            # --debug_stop_after_samples: interrupted on purpose
    if args.eval_only or (not args.no_final_eval and (args.eval_test or args.final_num_beams != args.num_beams)):
        final_eval(args)


if __name__ == "__main__":
    main()
