"""Numerical checks of the stitching building blocks (run by `python -m lsc_slt.stitching.evaluate --dry_run`)."""
from __future__ import annotations

import numpy as np

from lsc_slt.stitching.canonical import canonicalize, clip_features, synthetic_clip, trim_bounds
from lsc_slt.stitching.clip_bank import dispreferred_variants, variant_kind
from lsc_slt.stitching.config import L_HIP, L_SH, MANUAL, MODES, R_HIP, R_SH, StitchConfig
from lsc_slt.stitching.metrics import dtw_mje, jerk_split
from lsc_slt.stitching.render import butterworth, render


def self_tests(cfg: StitchConfig) -> None:
    """Numerical checks of the building blocks (run by --dry_run; needs no data)."""
    x = canonicalize(synthetic_clip(40, 1))
    hip = np.median(0.5 * (x[:, L_HIP] + x[:, R_HIP]), axis=0)
    width = np.median(np.linalg.norm(x[:, L_SH] - x[:, R_SH], axis=-1))
    assert np.abs(hip).max() < 1e-4 and abs(width - 1) < 1e-4, (hip, width)
    m = x[:, MANUAL]
    assert dtw_mje(m, m) < 1e-9
    assert dtw_mje(np.repeat(m, 2, axis=0), m) < 1e-9                   # time-stretched copy aligns perfectly
    const = np.repeat(m[:1], 7, axis=0)
    assert abs(dtw_mje(const, const + np.array([0.3, 0.4, 0.0])) - 0.5) < 1e-9    # constant 0.5 offset
    for T in (1, 3, 4, 5, 9, 16, 40):                                    # sosfiltfilt padding on short input
        y = butterworth(x[:T], cfg)
        assert y.shape == x[:T].shape and np.isfinite(y).all(), T
    assert variant_kind("IX-oïda-1", "IX") == "location" and variant_kind("IX-B", "IX") is None
    assert variant_kind("dc: M-A-R", "MAR") == "fingerspelled" and variant_kind("GENOLL", "GENOLL") is None
    assert dispreferred_variants({"IX", "IX-B", "IX-oïda-1", "@IX-oïda-1"}, "IX") == {"IX-oïda-1", "@IX-oïda-1"}
    assert dispreferred_variants({"MAR", "dc: M-A-R"}, "MAR") == {"dc: M-A-R"}
    assert dispreferred_variants({"dc: O", "dc. O"}, "O") == set()                  # only form: keep it
    assert dispreferred_variants({"MAL-DE-CAP", "MAL-DE-PANXA"}, "MAL-DE") == set()  # all location-marked
    y = x[:30].copy()
    y[:5], y[-4:] = y[5], y[-5]                                          # static lead-in / lead-out
    s, e = trim_bounds(y, cfg.alpha_crop)
    assert s >= 5 and e <= 26, (s, e)
    # Three smooth clips placed far apart: raw concatenation must be much jerkier at the joins.
    feats = [clip_features(canonicalize(synthetic_clip(20, 10 + i)) + np.float32([0.6 * i, 0, 0]), cfg)
             for i in range(3)]
    ratio = {}
    for mode in MODES:
        poses, labels = render({"_feats": feats}, mode, cfg)
        assert poses.dtype == np.float32 and np.isfinite(poses).all() and len(labels) == len(poses)
        assert (mode == "raw") == (labels != -1).all(), "transition frames only in interp modes"
        b, i = jerk_split(poses[:, MANUAL], labels, cfg.fps)
        ratio[mode] = float(b.mean() / i.mean())
    assert ratio["raw"] > ratio["interp"] and ratio["raw"] > ratio["interp_butterworth"], ratio
    print(f"Self-tests OK (synthetic jump, boundary jerk ratio: { {k: round(v, 2) for k, v in ratio.items()} })")
