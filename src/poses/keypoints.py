"""Layout of the (T, 76, 3) pose arrays: 76 keypoints = 11 upper body + 21 left hand + 21 right hand + 23 face."""

# MediaPipe pose indices: nose, L/R ear, L/R shoulder, L/R elbow, L/R wrist, L/R hip
POSE_IDS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24]
POSE_NAMES = ["nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
              "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip"]
L_WRIST, R_WRIST = POSE_NAMES.index("left_wrist"), POSE_NAMES.index("right_wrist")

# Face-mesh (468) indices.
FACE_GROUPS = {
    "outer_lips": [61, 37, 267, 291, 314, 17, 84],
    "inner_lips": [78, 13, 308, 14],
    "eyebrows": [70, 105, 107, 300, 334, 336],       # right brow x3, left brow x3 (subject's side)
    "eyes": [33, 159, 133, 263, 386, 362],           # right eye x3, left eye x3
}
FACE_IDS = [i for g in FACE_GROUPS.values() for i in g]

N_POSE, N_HAND, N_FACE = len(POSE_IDS), 21, len(FACE_IDS)
N_KP = N_POSE + 2 * N_HAND + N_FACE
assert (N_POSE, N_FACE, N_KP) == (11, 23, 76), (N_POSE, N_FACE, N_KP)
SLICES = {"pose": (0, N_POSE), "left_hand": (N_POSE, N_POSE + N_HAND),
          "right_hand": (N_POSE + N_HAND, N_POSE + 2 * N_HAND), "face": (N_POSE + 2 * N_HAND, N_KP)}
KEYPOINT_LAYOUT = {
    "shape": ["T", N_KP, 3], "dtype": "float32",
    "groups": {k: {"start": a, "end": b} for k, (a, b) in SLICES.items()},
    "pose_landmarks": dict(zip(POSE_NAMES, POSE_IDS)),
    "face_mesh_indices": FACE_GROUPS,
    "hands": "21 MediaPipe hand landmarks each, translated so landmark 0 == body wrist of that side",
    "axes": "x,z scaled by W/H (isotropic, units = image heights); y down; no canonical normalization yet",
}
