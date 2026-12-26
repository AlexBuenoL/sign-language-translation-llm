"""Optimizer, learning-rate schedule and step counts."""
from __future__ import annotations

import argparse
import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from lsc_slt.s2t.models import S2TBase


def build_optimizer(args: argparse.Namespace, model: S2TBase,
                    total_steps: int) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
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


def warmup_steps(args: argparse.Namespace, total_steps: int) -> int:
    """Warmup length in optimizer steps (--warmup_samples, else --warmup_ratio of the planned run)."""
    if args.warmup_samples is not None:
        return math.ceil(args.warmup_samples / (args.batch_size * args.grad_accum))
    return int(args.warmup_ratio * total_steps)


def total_train_steps(args: argparse.Namespace, n_train: int) -> tuple[int, int, int]:
    """Optimizer steps of the planned run (--max_train_samples, else --epochs full passes) and its epochs/samples."""
    nb = math.ceil(n_train / args.batch_size)
    per_epoch = math.ceil(nb / args.grad_accum)
    if not args.max_train_samples:
        return per_epoch * args.epochs, args.epochs, args.epochs * n_train
    full, rem = divmod(args.max_train_samples, n_train)
    steps = full * per_epoch + math.ceil(math.ceil(rem / args.batch_size) / args.grad_accum)
    return steps, full + (rem > 0), args.max_train_samples
