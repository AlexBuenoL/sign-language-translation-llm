"""Training-set composition (real + synthetic manifests) and data loaders with a reproducible, resumable order."""
import argparse
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader

from lsc_slt.s2t import data as sd

logger = logging.getLogger("s2t")


def load_split(args: argparse.Namespace, which: str) -> list[dict]:
    """Manifest rows of 'train' (the --train_data manifest), 'val' or 'test'."""
    rel = sd.TRAIN_MANIFESTS[args.train_data] if which == "train" else sd.EVAL_MANIFESTS[which]
    split = sd.EXPECTED_SPLIT[args.train_data] if which == "train" else sd.EXPECTED_SPLIT[which]
    rows = sd.load_manifest(args.base_dir, rel, expected_split=split)
    return rows[:args.max_samples] if args.max_samples and which != "test" else rows


TRAIN_ROW_KEYS = ("sentence_idx", "id", "ca", "pose_path", "num_frames", "split")


def load_train_set(args: argparse.Namespace, val_rows: list[dict],
                   test_rows: list[dict]) -> tuple[sd.PoseTextDataset, dict]:
    """--train_data manifest x --real_upsample + --extra_train_json manifests (cut to --max_total_train)
    -> PoseTextDataset over the unique rows (+ index of training positions), composition info."""
    base_rows = load_split(args, "train") if args.real_upsample > 0 else []
    extra_rows = []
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


def make_loader(ds: sd.PoseTextDataset, batch_size: int, shuffle: bool, args: argparse.Namespace) -> DataLoader:
    """Evaluation data loader (training uses train_loader_for_epoch)."""
    g = torch.Generator().manual_seed(args.seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=sd.collate_s2t, generator=g,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())


class EpochSampler(torch.utils.data.Sampler):
    """Training order: one fixed permutation per (seed, epoch), started at position `start` (resume mid-epoch).
    It does not touch the global RNGs, so a resumed run sees exactly the batches of the uninterrupted run."""

    def __init__(self, n: int, seed: int, epoch: int, start: int = 0):
        self.n, self.seed, self.epoch, self.start = n, seed, epoch, start

    def order(self) -> np.ndarray:
        """Permutation of this (seed, epoch)."""
        return np.random.default_rng([self.seed, self.epoch]).permutation(self.n)

    def __iter__(self):
        return iter(self.order()[self.start:].tolist())

    def __len__(self):
        return self.n - self.start


def train_loader_for_epoch(ds: sd.PoseTextDataset, args: argparse.Namespace, epoch: int,
                           start_batch: int = 0) -> DataLoader:
    """Training DataLoader of one epoch from micro-batch start_batch on. Its own generator seeds the workers, so
    creating a loader does not consume the global torch RNG (dropout stays identical after a resume)."""
    sampler = EpochSampler(len(ds), args.seed, epoch, start_batch * args.batch_size)
    g = torch.Generator().manual_seed(args.seed * 100003 + epoch)
    return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, collate_fn=sd.collate_s2t, generator=g,
                      num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
