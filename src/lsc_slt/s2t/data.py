"""
Sign2Text dataset: canonical LSC 3D pose sequences + Catalan targets (Stage 4 baseline, reused in Stage 6).

  manifest (data/{train,val,test}_gt_poses.json | data/train_stitched_poses.json)
    -> (T, 76, 3) .npy -> stitching.canonical.canonicalize() (median hip midpoint -> origin, / median 3D shoulder
       width; float32) -> cap at --max_pose_frames (uniform temporal subsampling, so the end of long sentences is
       not lost) -> [features='relative': hands relative to their own wrist in hand-size units, face relative to
       the nose in eye-distance units; see relative_features()] -> flatten (T, 228)
  collate_s2t: pad to the batch max T, plus an explicit boolean pose_attention_mask (True = real frame).

Per-dimension standardization (--standardize) is not done here: feature_stats() computes the training-set
mean/std (streaming, over at most --stats_max_sequences sampled training positions) and the pose encoder applies
them (buffers in pose_encoder.pt; also written to norm_stats.pt by s2t/train.py).

Training-set composition (compose_train_rows): the --train_data manifest repeated --real_upsample times (0 = left
out) + the rows of the --extra_train_json manifests (synthetic, e.g. data/meddialog_stitched_50k.json), optionally
capped at --max_total_train rows by dropping synthetic rows (seeded). Repeats are an index list over the unique rows,
so an upsampled sentence is loaded once. Large training sets (> --preload_max_rows unique rows) are read lazily from
disk in __getitem__ instead of being preloaded.

Real GT arrays are in raw extractor units and stitched arrays are already canonical. The same canonicalize() is
applied to both anyway, so both kinds of input are normalized by the same definition (idempotent up to the
median offset of a concatenated sequence).
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from lsc_slt.poses import keypoints as kp
from lsc_slt.stitching.canonical import canonicalize  # single source of truth of the normalization

N_KP, N_DIM = 76, 3
FEAT_DIM = N_KP * N_DIM          # 228
logger = logging.getLogger(__name__)

TRAIN_MANIFESTS = {"real": "data/train_gt_poses.json", "stitched": "data/train_stitched_poses.json"}
EVAL_MANIFESTS = {"val": "data/val_gt_poses.json", "test": "data/test_gt_poses.json"}
EXPECTED_SPLIT = {"real": "train", "stitched": "train", "val": "val", "test": "test"}

FEATURE_MODES = ("canonical", "relative")

# Keypoint layout of poses/keypoints.py (checked against it below):
#   [0:11] pose (nose=0, L/R wrist=7/8)  [11:32] left hand  [32:53] right hand  [53:76] face
POSE_NOSE = 0
HANDS = (slice(11, 32), slice(32, 53))
FACE = slice(53, 76)
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9            # MediaPipe hand landmarks
FACE_EYE_OUTER = (17, 20)                     # positions in the face block of mesh 33 (right) / 263 (left) eye corner
SCALE_EPS = 1e-3                              # below this a block is degenerate (hand / face never detected)
STD_FLOOR = 1e-2                              # standardization floor: constant dims (hand lm0 = 0) stay unscaled
assert kp.SLICES == {"pose": (0, 11), "left_hand": (11, 32), "right_hand": (32, 53), "face": (53, 76)}, kp.SLICES
assert kp.POSE_NAMES[POSE_NOSE] == "nose", kp.POSE_NAMES
assert [kp.FACE_IDS[i] for i in FACE_EYE_OUTER] == [33, 263], kp.FACE_IDS


def _median_dist(a, b):
    s = float(np.median(np.linalg.norm(a - b, axis=-1)))
    return s if np.isfinite(s) and s >= SCALE_EPS else None


def relative_features(canon: np.ndarray) -> np.ndarray:
    """Canonical (T, 76, 3) -> (T, 76, 3) with hand shape and face made explicit (same layout, no information lost):
      pose  : unchanged canonical (keeps the body wrists, i.e. where the hands are, and the nose)
      hands : (h - h[:, lm0]) / median |lm9 - lm0|         (wrist-relative, hand-size units)
      face  : (f - nose) / median |outer eye R - outer eye L| (nose-relative, eye-distance units)
    Per-sequence medians (not per-frame) so that the scale does not inject jitter, as in canonicalize().
    A never-detected hand / face (collapsed onto the wrist / nose by poses.extract_poses.assemble) becomes zeros."""
    x = np.array(canon, dtype=np.float32, copy=True)
    for sl in HANDS:
        h = x[:, sl] - x[:, sl][:, HAND_WRIST:HAND_WRIST + 1]
        s = _median_dist(h[:, HAND_MIDDLE_MCP], h[:, HAND_WRIST])
        x[:, sl] = h / s if s else 0.0
    f = x[:, FACE] - x[:, POSE_NOSE:POSE_NOSE + 1]
    s = _median_dist(f[:, FACE_EYE_OUTER[0]], f[:, FACE_EYE_OUTER[1]])
    x[:, FACE] = f / s if s else 0.0
    return x


def cap_frames(x: np.ndarray, max_frames: int) -> np.ndarray:
    """Uniformly subsample sequences longer than max_frames (keeps the whole sentence, unlike truncation)."""
    T = x.shape[0]
    if max_frames is None or T <= max_frames:
        return x
    idx = np.round(np.linspace(0, T - 1, max_frames)).astype(np.int64)
    return x[idx]


def prepare_pose(arr: np.ndarray, max_frames: int, features: str = "canonical") -> np.ndarray:
    """(T, 76, 3) array (raw or canonical) -> (T', 228) float32 features, T' <= max_frames."""
    assert features in FEATURE_MODES, features
    arr = np.asarray(arr)
    assert arr.ndim == 3 and arr.shape[1:] == (N_KP, N_DIM), f"expected (T, {N_KP}, {N_DIM}), got {arr.shape}"
    assert arr.shape[0] >= 1, "empty pose sequence"
    x = cap_frames(canonicalize(arr), max_frames)
    if features == "relative":
        x = relative_features(x)
    x = x.reshape(-1, FEAT_DIM).astype(np.float32)
    assert np.isfinite(x).all(), f"NaN/inf in {features} pose features"
    return x


def feature_stats(ds: PoseTextDataset, floor: float = STD_FLOOR, max_sequences: int | None = None,
                  seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-dimension mean / std (228,) float32 over the frames of a training set, weighted like training sees it
    (an upsampled real sentence counts --real_upsample times). With max_sequences, a seeded sample of that many
    training positions (without replacement) is used, so startup stays fast for very large synthetic sets.
    Streaming (Chan et al. pairwise update in float64, one sequence at a time): equals np.mean / np.std (ddof 0)
    over the concatenated frames up to rounding, without materialising them.
    -> mean, std (float32), info {n_positions, n_unique_sequences, n_frames, sampled}."""
    n_pos = len(ds)
    positions = range(n_pos)
    sampled = max_sequences is not None and n_pos > max_sequences
    if sampled:
        positions = random.Random(seed).sample(range(n_pos), max_sequences)
    weights = {}
    for i in positions:                                  # repeated positions of one sentence -> one load, weight k
        j = ds.unique_index(i)
        weights[j] = weights.get(j, 0) + 1
    n, mean, m2 = 0, np.zeros(FEAT_DIM), np.zeros(FEAT_DIM)
    for j in sorted(weights):
        x = ds.load_unique(j)["poses"].astype(np.float64)
        k = weights[j]
        nb, mb = k * x.shape[0], x.mean(0)
        m2b = k * ((x - mb) ** 2).sum(0)
        delta, tot = mb - mean, n + nb
        mean = mean + delta * (nb / tot)
        m2 = m2 + m2b + delta ** 2 * (n * nb / tot)
        n = tot
    assert n > 0, "no training frames for the standardization statistics"
    std = np.maximum(np.sqrt(m2 / n), floor)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    info = {"n_positions": len(positions), "n_unique_sequences": len(weights), "n_frames": int(n),
            "sampled": bool(sampled), "max_sequences": max_sequences, "seed": seed, "std_floor": floor}
    return mean.astype(np.float32), std.astype(np.float32), info


def load_manifest(base_dir: str | Path, rel_path: str, expected_split: str | None = None) -> list[dict]:
    """Rows of a pose manifest (JSON list); asserts that every row belongs to expected_split."""
    path = Path(base_dir) / rel_path
    rows = json.loads(path.read_text(encoding="utf-8"))
    if expected_split is not None:
        bad = [r.get("sentence_idx") for r in rows if r.get("split") != expected_split]
        assert not bad, f"{rel_path}: {len(bad)} rows not in split '{expected_split}' (e.g. {bad[:5]})"
    return rows


def check_disjoint(*row_sets: tuple[str, list[dict]]) -> None:
    """Split-leak guard: the sentence_idx sets of the given manifests must not overlap."""
    seen = {}
    for name, rows in row_sets:
        ids = {r["sentence_idx"] for r in rows}
        for other, other_ids in seen.items():
            inter = ids & other_ids
            assert not inter, f"split leak: {len(inter)} sentences in both '{name}' and '{other}'"
        seen[name] = ids


def _norm_text(t):
    return " ".join(t.lower().split())


def dedup_rows(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop repeated pose files (the same synthetic sentence listed in two --extra_train_json manifests)."""
    seen, out = set(), []
    for r in rows:
        if r["pose_path"] not in seen:
            seen.add(r["pose_path"])
            out.append(r)
    return out, len(rows) - len(out)


def drop_text_overlap(rows: list[dict], *eval_row_sets: list[dict]) -> tuple[list[dict], int]:
    """Synthetic rows whose Catalan text equals a val / test sentence (case / whitespace-insensitive) are removed,
    so the synthetic data cannot hand the model an evaluation target verbatim. -> kept rows, number dropped."""
    held_out = {_norm_text(r["ca"]) for rows_ in eval_row_sets for r in rows_}
    kept = [r for r in rows if _norm_text(r["ca"]) not in held_out]
    return kept, len(rows) - len(kept)


def compose_train_rows(base_rows: list[dict], extra_rows: list[dict], real_upsample: int = 1,
                       max_total: int | None = None, seed: int = 42,
                       subset: str = "random") -> tuple[list[dict], list[int], dict]:
    """Training composition -> (unique_rows, index, info). index[i] is the unique row of training position i.

      real_upsample = 0 : extra rows only (synthetic-only pre-training); base_rows are not used
      real_upsample = k : every base row appears k times, followed by the extra rows
      max_total         : all upsampled base rows are kept; the extra rows are cut to max_total - k * len(base_rows)
                          by a seeded random subset (kept in manifest order), so the set has exactly max_total rows
                          (fewer, with a warning, if there are not enough extra rows)
    subset            : "random" (default) = seeded random subset of the extra rows; "prefix" = the first rows in
                        manifest order. The MedDialog manifest is already a seeded shuffle, so prefixes are random
                        samples that NEST (50k within 100k within 200k ...): the data-scaling runs use "prefix".
    The DataLoader shuffles the positions every epoch."""
    if real_upsample < 0:
        raise ValueError(f"--real_upsample must be >= 0, got {real_upsample}")
    if subset not in ("random", "prefix"):
        raise ValueError(f"subset must be 'random' or 'prefix', got {subset!r}")
    base = list(base_rows) if real_upsample > 0 else []
    extra = list(extra_rows)
    if not base and not extra:
        raise ValueError("empty training set: --real_upsample 0 needs --extra_train_json")
    n_real = real_upsample * len(base)
    n_extra_avail = len(extra)
    if max_total is not None:
        if max_total < 1:
            raise ValueError(f"--max_total_train must be >= 1, got {max_total}")
        if n_real > max_total:
            raise ValueError(f"--max_total_train {max_total} < {real_upsample} x {len(base)} upsampled real rows")
        n_keep = max_total - n_real
        if n_keep < len(extra) and subset == "prefix":
            extra = extra[:n_keep]
        elif n_keep < len(extra):
            keep = sorted(random.Random(seed).sample(range(len(extra)), n_keep))
            extra = [extra[i] for i in keep]
        elif n_keep > len(extra):
            logger.warning(f"--max_total_train {max_total}: only {len(extra)} extra rows for {n_keep} slots -> "
                           f"{n_real + len(extra)} training rows")
    unique = base + extra
    index = [j for _ in range(real_upsample) for j in range(len(base))] + list(range(len(base), len(unique)))
    info = {"real_upsample": real_upsample, "n_real_unique": len(base), "n_real_positions": n_real,
            "n_extra_available": n_extra_avail, "n_extra": len(extra), "n_total": len(index),
            "max_total_train": max_total, "real_fraction": round(n_real / max(1, len(index)), 4), "seed": seed,
            "extra_subset": subset}
    assert len(index) == n_real + len(extra)
    assert max_total is None or len(index) <= max_total
    return unique, index, info


class PoseTextDataset(Dataset):
    """rows -> pose features + text. Preloads every sequence by default (2,232 x ~140 x 228 float32 ~ 0.3 GB), so
    I/O and canonicalization errors surface before training starts; lazy=True reads and prepares each .npy in
    __getitem__ instead (very large synthetic sets; only the files' existence is checked up front).
    index: training position -> unique row (repeats = upsampling); default one position per row."""

    def __init__(self, rows: list[dict], base_dir: str | Path, max_pose_frames: int = 512, name: str = "data",
                 features: str = "canonical", index: list[int] | None = None, lazy: bool = False):
        self.rows, self.base_dir, self.max_pose_frames, self.features = list(rows), base_dir, max_pose_frames, features
        self.index = list(range(len(self.rows))) if index is None else list(index)
        assert all(0 <= j < len(self.rows) for j in self.index), "index out of range"
        self.lazy = lazy
        missing = [str(Path(base_dir) / r["pose_path"]) for r in self.rows
                   if not (Path(base_dir) / r["pose_path"]).exists()]
        if missing:
            raise FileNotFoundError(f"{name}: {len(missing)}/{len(self.rows)} pose files missing, e.g. {missing[:3]}")
        if lazy:
            self.items = None
            logger.info(f"{name} ({features}): {len(self.index)} positions over {len(self.rows)} sequences, "
                        f"loaded lazily from disk")
            return
        self.items, n_capped = [], 0
        for r in self.rows:
            it = self._load(r)
            n_capped += it["num_frames"] > max_pose_frames
            self.items.append(it)
        lens = [it["poses"].shape[0] for it in self.items]
        logger.info(f"{name} ({features}): {len(self.index)} positions over {len(self.items)} sequences, frames mean "
                    f"{np.mean(lens):.1f} / max {max(lens)}; {n_capped} subsampled to {max_pose_frames}")

    def _load(self, r):
        arr = np.load(Path(self.base_dir) / r["pose_path"])
        return {"poses": prepare_pose(arr, self.max_pose_frames, self.features), "text": r["ca"].strip(),
                "sentence_idx": r["sentence_idx"], "num_frames": int(arr.shape[0])}

    @classmethod
    def from_arrays(cls, arrays: list[np.ndarray], texts: list[str], max_pose_frames: int = 512,
                    name: str = "synthetic", features: str = "canonical") -> PoseTextDataset:
        """In-memory construction (dry run / library use): arrays are (T, 76, 3)."""
        ds = cls.__new__(cls)
        ds.items = [{"poses": prepare_pose(a, max_pose_frames, features), "text": t.strip(), "sentence_idx": -1 - i,
                     "num_frames": int(np.asarray(a).shape[0])} for i, (a, t) in enumerate(zip(arrays, texts))]
        ds.rows, ds.index, ds.lazy = None, list(range(len(ds.items))), False
        return ds

    def unique_index(self, i: int) -> int:
        """Unique row behind training position i."""
        return self.index[i]

    def load_unique(self, j: int) -> dict:
        """Prepared item of unique row j (read from disk if lazy)."""
        return self._load(self.rows[j]) if self.lazy else self.items[j]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        return self.load_unique(self.index[i])


def collate_s2t(batch: list[dict]) -> dict:
    """-> poses (B, T_max, 228) float32 zero-padded, pose_attention_mask (B, T_max) bool, texts, sentence_idx."""
    lens = [b["poses"].shape[0] for b in batch]
    T = max(lens)
    poses = torch.zeros(len(batch), T, FEAT_DIM, dtype=torch.float32)
    mask = torch.zeros(len(batch), T, dtype=torch.bool)
    for i, (b, n) in enumerate(zip(batch, lens)):
        poses[i, :n] = torch.from_numpy(b["poses"])
        mask[i, :n] = True
    return {"poses": poses, "pose_attention_mask": mask, "texts": [b["text"] for b in batch],
            "sentence_idx": [b["sentence_idx"] for b in batch]}
