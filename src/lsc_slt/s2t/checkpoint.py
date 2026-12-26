"""Checkpoint metadata, --init_from compatibility, milestones and the resume state.

Resume state (<out>/last/): model weights (save_s2t layout) + optimizer / scheduler / counters / RNG states.
"""
import argparse
import json
import logging
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from lsc_slt.s2t import models as sm
from lsc_slt.s2t.args import lora_cfg

logger = logging.getLogger("s2t")


STATE_DIR, STATE_FILE, DONE_FILE, MILESTONE_DIR = "last", "train_state.pt", "train_done.json", "milestones"
# settings that must not change between a run and its resumption (the others, e.g. --patience, may)
RESUME_KEYS = ("backbone", "model_name", "pose_encoder", "frame_stride", "features", "standardize", "train_data",
               "extra_train_json", "real_upsample", "max_total_train", "extra_subset", "init_from", "max_pose_frames",
               "max_target_length", "max_samples", "batch_size", "grad_accum", "lr_pose", "lr_backbone", "optimizer",
               "lr_schedule", "weight_decay", "warmup_ratio", "warmup_samples", "dropout", "lora_r", "lora_alpha",
               "lora_dropout", "epochs", "max_train_samples", "eval_every_samples", "select_metric",
               "val_no_repeat_ngram_size", "val_repetition_penalty", "num_beams", "seed")


def resume_fingerprint(args: argparse.Namespace, n_train: int) -> dict:
    """Settings and training-set size that must be unchanged to resume a run."""
    return {**{k: getattr(args, k) for k in RESUME_KEYS}, "n_train": n_train}


def find_resume_state(out: Path) -> Path | None:
    """Directory of the latest complete resume state of a run directory, or None."""
    for name in (STATE_DIR, STATE_DIR + ".old"):                 # .old: a crash in the middle of the swap
        if (out / name / STATE_FILE).exists():
            return out / name
    return None


def reset_run_dir(out: Path) -> None:
    """Fresh start: remove the state of an earlier (unfinished or --no_resume) run in the same directory."""
    for name in (STATE_DIR, STATE_DIR + ".old", STATE_DIR + ".tmp", MILESTONE_DIR):
        shutil.rmtree(out / name, ignore_errors=True)
    (out / DONE_FILE).unlink(missing_ok=True)


def rng_states() -> dict:
    """States of the Python, numpy, torch and CUDA random generators."""
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_states(rng: dict) -> None:
    """Restore the states saved by rng_states()."""
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


def save_resume_state(out: Path, model: sm.S2TBase, opt: torch.optim.Optimizer,
                      sched: torch.optim.lr_scheduler.LRScheduler, state: dict, meta: dict) -> None:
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


def load_resume_state(path: Path, fingerprint: dict) -> dict:
    """Read a resume state; ValueError if the settings differ from those of the interrupted run."""
    ck = torch.load(path / STATE_FILE, map_location="cpu", weights_only=False)      # our own file (RNG states)
    have = ck["state"]["fingerprint"]
    diff = {k: (have.get(k), v) for k, v in fingerprint.items() if have.get(k) != v}
    if diff:
        raise ValueError(f"cannot resume {path}: settings changed since the interrupted run "
                         f"{ {k: f'{a!r} -> {b!r}' for k, (a, b) in diff.items()} }; restore them or pass --no_resume "
                         f"(retrains from scratch)")
    return ck


def save_milestone(model: sm.S2TBase, out: Path, name: str, meta: dict, standardize: bool) -> Path:
    """Complete checkpoint in <out>/milestones/<name>/, usable with --init_from."""
    d = out / MILESTONE_DIR / name
    shutil.rmtree(d, ignore_errors=True)
    sm.save_s2t(model, d, meta)
    if standardize:                                       # makes the milestone a complete --init_from checkpoint
        shutil.copy2(out / sm.NORM_STATS, d / sm.NORM_STATS)
    return d


def checkpoint_meta(args: argparse.Namespace, extra: dict | None = None) -> dict:
    """Run settings stored in s2t_config.json next to the model setup."""
    return {"base_model": args.model_name, "train_data": args.train_data, "max_pose_frames": args.max_pose_frames,
            "features": args.features, "standardize": args.standardize, "init_from": args.init_from,
            "extra_train_json": list(args.extra_train_json), "real_upsample": args.real_upsample,
            "max_total_train": args.max_total_train, "extra_subset": args.extra_subset,
            "lora": lora_cfg(args) if args.backbone == "qwen" else None, "args": vars(args), **(extra or {})}


def check_init_compat(args: argparse.Namespace) -> dict:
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
