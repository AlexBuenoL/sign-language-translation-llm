"""--standardize: training-set feature statistics, stored in the pose encoder's buffers and in norm_stats.pt."""
import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from lsc_slt.s2t import data as sd, models as sm

logger = logging.getLogger("s2t")


FEATURE_BLOCKS = {"pose": slice(0, 33), "left_hand": slice(33, 96), "right_hand": slice(96, 159), "face": slice(159, 228)}


def log_std_summary(std: np.ndarray | torch.Tensor, what: str) -> None:
    """Log min / median / max of the standard deviations per keypoint block."""
    std = np.asarray(std)
    summary = ", ".join(f"{k} {std[sl].min():.3f}/{np.median(std[sl]):.3f}/{std[sl].max():.3f}"
                        for k, sl in FEATURE_BLOCKS.items())
    logger.info(f"standardization stats {what}; std min/median/max per block: {summary}")


def apply_feature_stats(model: sm.S2TBase, ds: sd.PoseTextDataset, max_sequences: int | None = None,
                        seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """Training-set mean/std (streaming, <= max_sequences sampled positions) -> pose encoder buffers."""
    mean, std, info = sd.feature_stats(ds, max_sequences=max_sequences or None, seed=seed)
    model.pose_encoder.set_feature_stats(mean, std)
    log_std_summary(std, f"from {info['n_positions']} train positions ({info['n_unique_sequences']} sequences, "
                         f"{info['n_frames']} frames{', sampled' if info['sampled'] else ''})")
    return mean, std, info


def setup_standardization(args: argparse.Namespace, model: sm.S2TBase, train_ds: sd.PoseTextDataset, out: Path) -> dict:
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
