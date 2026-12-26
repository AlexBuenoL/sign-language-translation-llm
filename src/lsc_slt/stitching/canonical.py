"""Canonical normalization (hip midpoint -> origin, shoulder width -> 1), rest-frame trimming, per-clip features."""
from __future__ import annotations

import math

import numpy as np

from lsc_slt.poses.keypoints import SLICES
from lsc_slt.stitching.config import L_HIP, L_SH, L_WR, POSE_INDEX, R_HIP, R_SH, R_WR, WRISTS, StitchConfig


def canonicalize(arr: np.ndarray) -> np.ndarray:
    """(T, 76, 3) extractor coordinates -> float32 canonical coordinates (units = shoulder widths).

    Every frame is translated by the clip's *median* hip midpoint and divided by its *median* 3D shoulder
    width. One offset/scale per clip: hips are often out of frame (MediaPipe estimates them), so per-frame
    centering would inject hip jitter into all 76 joints. No yaw rotation (MediaPipe z is noisy; frontal camera).
    """
    arr = np.asarray(arr, dtype=np.float64)
    hip = np.median(0.5 * (arr[:, L_HIP] + arr[:, R_HIP]), axis=0)
    width = float(np.median(np.linalg.norm(arr[:, L_SH] - arr[:, R_SH], axis=-1)))
    if not np.isfinite(width) or width < 1e-4:
        raise ValueError(f"degenerate shoulder width {width}")
    out = ((arr - hip) / width).astype(np.float32)
    assert np.isfinite(out).all(), "NaN/inf after canonicalization"
    return out


def trim_bounds(x: np.ndarray, alpha: float) -> tuple[int, int]:
    """Walsh et al. rest-frame crop on the dominant (most travelled) wrist.

    Leading/trailing frames are dropped while the cumulative wrist travel from that edge stays within
    alpha * total travel. Returns [s, e); the whole clip if T < 6 or if fewer than max(3, ceil(T/2)) frames
    would remain (continuous-signing slices are short and already tightly annotated).
    """
    T = len(x)
    if alpha <= 0 or T < 6:
        return 0, T
    steps = np.linalg.norm(np.diff(x[:, WRISTS], axis=0), axis=-1)       # (T-1, 2)
    d = steps[:, int(steps.sum(0).argmax())]
    total = float(d.sum())
    if total <= 1e-8:
        return 0, T
    cum = np.concatenate([[0.0], np.cumsum(d)])                         # travel from frame 0 up to frame k
    s = int(np.searchsorted(cum, alpha * total, side="right")) - 1
    rcum = cum[-1] - cum[::-1]                                           # travel from frame T-1-k to the end
    e = T - (int(np.searchsorted(rcum, alpha * total, side="right")) - 1)
    if e - s < max(3, math.ceil(T / 2)):
        return 0, T
    return s, e


def edge_velocity(x: np.ndarray, end: bool) -> np.ndarray:
    """Mean per-frame velocity of every joint over the last (end=True) / first <= 3 steps -> (76, 3)."""
    k = min(3, len(x) - 1)
    if k <= 0:
        return np.zeros(x.shape[1:], dtype=np.float32)
    return (x[-1] - x[-1 - k]) / k if end else (x[k] - x[0]) / k


def clip_features(x: np.ndarray, cfg: StitchConfig) -> dict:
    """Canonical clip -> trim range, boundary wrist positions and edge velocities (of the trimmed part)."""
    s, e = trim_bounds(x, cfg.alpha_crop)
    seg = x[s:e]
    return {"x": x, "s": s, "e": e, "first": x[s, WRISTS], "last": x[e - 1, WRISTS],
            "v_in": edge_velocity(seg, end=False), "v_out": edge_velocity(seg, end=True)}


def synthetic_clip(T: int, seed: int) -> np.ndarray:
    """Plausible (T, 76, 3) skeleton in extractor units (image heights, y down). --dry_run only."""
    rng = np.random.default_rng(seed)
    T = max(int(T), 1)
    t = np.linspace(0.0, 1.0, T)[:, None]
    pose = np.zeros((T, len(POSE_INDEX), 3))
    for name, xy in {"nose": (0, -0.42), "left_ear": (0.06, -0.44), "right_ear": (-0.06, -0.44),
                     "left_shoulder": (0.17, -0.25), "right_shoulder": (-0.17, -0.25),
                     "left_hip": (0.12, 0.25), "right_hip": (-0.12, 0.25)}.items():
        pose[:, POSE_INDEX[name], :2] = xy
    for side in ("left", "right"):
        a, b = rng.uniform([-0.3, -0.35, -0.1], [0.3, 0.1, 0.1], (2, 3))    # start / end wrist position
        wrist = (a + (b - a) * (3 * t ** 2 - 2 * t ** 3)
                 + 0.02 * np.sin(2 * np.pi * rng.uniform(1, 3) * t + rng.uniform(0, 6)))
        pose[:, POSE_INDEX[f"{side}_wrist"]] = wrist
        pose[:, POSE_INDEX[f"{side}_elbow"]] = 0.5 * (wrist + pose[:, POSE_INDEX[f"{side}_shoulder"]]) + (0, 0.08, 0)
    pose += rng.normal(0, 1e-3, pose.shape)
    hand = rng.normal(0, 0.03, (2, 21, 3))
    hand[:, 0] = 0.0                                                     # landmark 0 == body wrist
    face = pose[:, [POSE_INDEX["nose"]]] + rng.normal(0, 0.02, (SLICES["face"][1] - SLICES["face"][0], 3))
    arr = np.concatenate([pose, pose[:, [L_WR]] + hand[0], pose[:, [R_WR]] + hand[1], face], axis=1)
    return (arr * rng.uniform(0.85, 1.15) + np.array([0.9, 0.55, 0.0]) + rng.normal(0, 0.03, 3)).astype(np.float32)
