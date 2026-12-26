"""Rendering of a clip plan into one pose sequence: raw | interp | interp_butterworth."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.config import MODES, WRISTS, StitchConfig


def make_bridge(a: np.ndarray, b: np.ndarray, va: np.ndarray, vb: np.ndarray, K: int, kind: str) -> np.ndarray:
    """K transition frames strictly between pose a (last kept frame of clip i) and pose b (first kept frame of
    clip i+1). cubic: Hermite spline whose end tangents are the per-joint exit / entry velocities (C1 joins)."""
    s = (np.arange(1, K + 1, dtype=np.float64) / (K + 1))[:, None, None]
    if kind == "linear":
        return (1 - s) * a + s * b
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * a + h10 * (K + 1) * va + h01 * b + h11 * (K + 1) * vb


def bridge_length(fa: dict, fb: dict, cfg: StitchConfig) -> int:
    """K = gap / speed: the mean L/R wrist gap covered at the mean exit / entry wrist speed, clipped to
    [min_bridge, max_bridge] (a simplification of Walsh et al.'s velocity-bounded U_stitch)."""
    gap = float(np.linalg.norm(fb["first"] - fa["last"], axis=-1).mean())
    speed = 0.5 * float(np.linalg.norm(fa["v_out"][WRISTS], axis=-1).mean()
                        + np.linalg.norm(fb["v_in"][WRISTS], axis=-1).mean())
    k = round(gap / speed) if speed > 1e-6 else cfg.max_bridge
    return int(min(max(k, cfg.min_bridge), cfg.max_bridge))


def butterworth(x: np.ndarray, cfg: StitchConfig) -> np.ndarray:
    """Zero-phase low-pass Butterworth (scipy butter + sosfiltfilt) along time, per joint coordinate."""
    assert 0 < cfg.cutoff_hz < cfg.fps / 2, f"cutoff {cfg.cutoff_hz} Hz must be below Nyquist ({cfg.fps / 2} Hz)"
    T = len(x)
    if T < 4:
        return x
    sos = butter(cfg.order, cfg.cutoff_hz, btype="low", fs=cfg.fps, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), T - 2)            # scipy default, shortened for short sequences
    y = sosfiltfilt(sos, x.reshape(T, -1).astype(np.float64), axis=0, padlen=padlen)
    return y.reshape(x.shape).astype(np.float32)


def render(plan: dict, mode: str, cfg: StitchConfig) -> tuple[np.ndarray, np.ndarray]:
    """Selected clips -> (poses (T, 76, 3) float32, labels (T,) int16: clip index, -1 = transition frame)."""
    assert mode in MODES, mode
    feats = plan["_feats"]
    parts, labels = [], []
    for i, f in enumerate(feats):
        if mode == "raw":
            seg = f["x"]
        else:
            seg = f["x"][f["s"]:f["e"]]
            if i > 0:
                p = feats[i - 1]
                K = bridge_length(p, f, cfg)
                parts.append(make_bridge(p["x"][p["e"] - 1], f["x"][f["s"]], p["v_out"], f["v_in"], K, cfg.bridge))
                labels.append(np.full(K, -1))
        parts.append(seg)
        labels.append(np.full(len(seg), i))
    if not parts:
        return np.zeros((0, N_KP, 3), np.float32), np.zeros(0, np.int16)
    poses = np.concatenate(parts).astype(np.float32)
    labels = np.concatenate(labels).astype(np.int16)
    if mode == "interp_butterworth":
        poses = butterworth(poses, cfg)
    assert poses.shape[1:] == (N_KP, 3) and len(labels) == len(poses), (poses.shape, labels.shape)
    assert np.isfinite(poses).all(), "NaN/inf in stitched sequence"
    return poses, labels
