"""Joint indices, stitching modes and the StitchConfig defaults."""
from dataclasses import dataclass

from lsc_slt.poses.keypoints import POSE_NAMES, SLICES

POSE_INDEX = {name: i for i, name in enumerate(POSE_NAMES)}     # the pose block starts at index 0
L_SH, R_SH = POSE_INDEX["left_shoulder"], POSE_INDEX["right_shoulder"]
L_WR, R_WR = POSE_INDEX["left_wrist"], POSE_INDEX["right_wrist"]
L_HIP, R_HIP = POSE_INDEX["left_hip"], POSE_INDEX["right_hip"]
WRISTS = [L_WR, R_WR]
MANUAL = slice(0, SLICES["right_hand"][1])     # pose + both hands = 53 joints: metric joints (face excluded)
assert SLICES["pose"][0] == 0 and MANUAL.stop == 53, SLICES
TIER_ACTIVE = "Glossa mà activa"
MODES = ("raw", "interp", "interp_butterworth")
LEVELS = ("good+anchor", "good", "anchor", "any")          # candidate-pool fallback cascade


@dataclass
class StitchConfig:
    """Settings of the rest-frame trim, the transition bridges and the low-pass filter."""
    fps: float = 25.0           # every LSC-UPF clip / sentence is 25 fps (asserted when the bank is built)
    alpha_crop: float = 0.05    # Walsh et al. rest-frame crop: fraction of dominant-wrist travel trimmed per edge
    bridge: str = "cubic"       # transition shape: "cubic" (Hermite, velocity-continuous) or "linear"
    min_bridge: int = 2         # transition frames (real LSC-UPF inter-gloss gaps: median 2.6, p90 4.2 frames)
    max_bridge: int = 8
    cutoff_hz: float = 8.0      # Butterworth low-pass cutoff, strictly below Nyquist (fps / 2)
    order: int = 4
