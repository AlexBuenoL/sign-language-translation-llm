"""Pose stage: keypoint layout, assembly of raw detections, and the dry runs on the sample recordings."""
import numpy as np
from conftest import run_module

from lsc_slt.poses.extract_poses import assemble
from lsc_slt.poses.keypoints import KEYPOINT_LAYOUT, L_WRIST, N_KP, R_WRIST, SLICES


def test_layout():
    assert N_KP == 76 and KEYPOINT_LAYOUT["shape"] == ["T", 76, 3]
    assert SLICES == {"pose": (0, 11), "left_hand": (11, 32), "right_hand": (32, 53), "face": (53, 76)}


def test_assemble_fills_missing_detections():
    """Hands are anchored to the wrists, gaps are interpolated, a never-detected hand collapses onto its wrist."""
    rng, T = np.random.default_rng(0), 12
    pose, vis = rng.random((T, 11, 3)), np.ones((T, 11))
    lh, rh, face = rng.random((T, 21, 3)), np.full((T, 21, 3), np.nan), rng.random((T, 23, 3))
    lh[3:5], face[0] = np.nan, np.nan
    arr, frac = assemble(pose.copy(), vis, lh, rh, face, 0.5)
    assert arr.shape == (T, 76, 3) and arr.dtype == np.float32 and np.isfinite(arr).all()
    assert np.allclose(arr[:, SLICES["left_hand"][0]], arr[:, L_WRIST], atol=1e-6)
    a, b = SLICES["right_hand"]
    assert np.allclose(arr[:, a:b], arr[:, [R_WRIST]], atol=1e-6)
    assert frac["right_hand"] == 0 and frac["left_hand"] == 10 / 12


def test_extract_clips_dry_run(sample_base):
    out = run_module("lsc_slt.poses.extract_clips", "--dry_run", "--base_dir", ".", "--data_dir",
                     "data/sample_lsc_upf_data", cwd=sample_base)
    assert "2232/279/279" in out


def test_extract_poses_dry_run(sample_base):
    run_module("lsc_slt.poses.extract_poses", "--dry_run", "--base_dir", ".", "--data_dir",
               "data/sample_lsc_upf_data", cwd=sample_base)
    assert (sample_base / "data/pose_extraction_dry_run.json").exists()
