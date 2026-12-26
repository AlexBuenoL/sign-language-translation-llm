"""
Part A: video -> 3D skeletal coordinates with MediaPipe Holistic.

Produces float32 arrays of shape (T, 76, 3) (NaN-free) for
  1. every gloss clip in data/raw_gloss_to_clips.json -> data/raw_gloss_to_poses.json
  2. the ground-truth video span of every train / val / test sentence of data/t2g_dataset.jsonl
     (deterministic 80/10/10 split_indices())  -> data/{train,val,test}_gt_poses.json,
     arrays in data/lsc_upf_poses_3d/{train,val,test}_gt/   (--only {vocab,train,val,test,all}; resumable)

Keypoint layout (76 = 11 + 21 + 21 + 23), see KEYPOINT_LAYOUT below:
  [0:11]  upper-body pose  [11:32] left hand  [32:53] right hand  [53:76] face
Coordinates are MediaPipe-normalized, x and z rescaled by W/H so that axes are
isotropic (units = image heights). Hands are anchored to the body wrists.
Canonical (hip-centered, shoulder-aligned) normalization is a later stitching stage.

Usage (cluster):   sbatch slurm/poses/extract_poses.sh
Local check:       python -m lsc_slt.poses.extract_poses --dry_run [--base_dir . --data_dir data/sample_lsc_upf_data]
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
import multiprocessing as mp_ctx
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
VIDEO_EXTS = (".mp4", ".mov")
EXPECTED_SPLIT_SIZES = {"train": 2232, "val": 279, "test": 279}

# --------------------------------------------------------------------------- #
# Keypoint layout
# --------------------------------------------------------------------------- #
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

# --------------------------------------------------------------------------- #
# Split / path helpers (same conventions as t2g/prepare_dataset.py / poses/extract_clips.py)
# --------------------------------------------------------------------------- #
def load_t2g(jsonl_path):
    metas = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            metas.append({**d["metadata"], "ca": d["translation"]["ca"], "lsc": d["translation"]["lsc"]})
    return metas

def split_indices(n):
    """Identical to t2g/train_m2m.py: 80/10/10 via two train_test_split(random_state=42)."""
    from sklearn.model_selection import train_test_split
    idx = list(range(n))
    train, rest = train_test_split(idx, test_size=0.2, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, random_state=42)
    return train, val, test

def resolve_video(eaf_path: Path):
    stems = []
    try:
        desc = ET.parse(eaf_path).getroot().find(".//MEDIA_DESCRIPTOR")
        if desc is not None:
            for attr in ("RELATIVE_MEDIA_URL", "MEDIA_URL"):
                url = desc.attrib.get(attr)
                if url:
                    stems.append(Path(url.replace("\\", "/")).stem)
    except ET.ParseError:
        pass
    stems.append(eaf_path.stem)
    siblings = {(p.stem.lower(), p.suffix.lower()): p for p in eaf_path.parent.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
    for stem in stems:
        for ext in VIDEO_EXTS:
            if (stem.lower(), ext) in siblings:
                return siblings[(stem.lower(), ext)]
    return None

# --------------------------------------------------------------------------- #
# Pose post-processing (pure numpy, importable without mediapipe)
# --------------------------------------------------------------------------- #
def _interp(a, valid):
    """Linearly interpolate a (T, 3) track over invalid frames (edges held)."""
    if valid.all():
        return a
    idx = np.arange(len(a))
    for c in range(a.shape[1]):
        a[:, c] = np.interp(idx, idx[valid], a[valid, c])
    return a

def assemble(pose, pose_vis, lh, rh, face, min_vis):
    """Raw per-frame detections (NaN where undetected) -> (T, 76, 3) float32 without NaN.

    pose (T,11,3), pose_vis (T,11), lh/rh (T,21,3), face (T,23,3).
    Returns (array, valid_frac dict).
    """
    T = pose.shape[0]
    if np.isnan(pose[..., 0]).all():
        raise ValueError("pose never detected")
    pose = pose.copy()
    for k in range(N_POSE):
        det = ~np.isnan(pose[:, k, 0])
        ok = det & (pose_vis[:, k] >= min_vis)
        if not ok.any():  # never confidently visible (e.g. hips out of frame): use raw estimates
            ok = det
        pose[:, k] = _interp(pose[:, k], ok)

    frac = {"pose": float((pose_vis >= min_vis).mean())}  # fraction of confident pose points

    def anchored_hand(h, wrist_idx, name):
        det = ~np.isnan(h[:, 0, 0])
        frac[name] = float(det.mean())
        if not det.any():  # hand never seen: collapse onto the body wrist
            rel = np.zeros_like(h)
        else:
            rel = h - h[:, :1]                       # relative to hand wrist
            for k in range(N_HAND):
                rel[:, k] = _interp(rel[:, k], det)
        return pose[:, wrist_idx:wrist_idx + 1] + rel  # anchor to body wrist (shared 3D frame)

    out_lh = anchored_hand(lh.copy(), L_WRIST, "left_hand")
    out_rh = anchored_hand(rh.copy(), R_WRIST, "right_hand")

    face = face.copy()
    det = ~np.isnan(face[:, 0, 0])
    frac["face"] = float(det.mean())
    if det.any():
        for k in range(N_FACE):
            face[:, k] = _interp(face[:, k], det)
    else:
        face = np.repeat(pose[:, :1], N_FACE, axis=1)  # fall back to the nose position

    arr = np.concatenate([pose, out_lh, out_rh, face], axis=1).astype(np.float32)
    assert arr.shape == (T, N_KP, 3) and arr.dtype == np.float32, arr.shape
    assert np.isfinite(arr).all(), "NaN/inf left after interpolation"
    return arr, frac

# --------------------------------------------------------------------------- #
# MediaPipe worker
# --------------------------------------------------------------------------- #
_HOL = None

def _init_worker():
    global _HOL
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError("This mediapipe version has no legacy mp.solutions.holistic; "
                           "install e.g. `pip install 'mediapipe==0.10.14'`.")
    _HOL = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=2,
                                          smooth_landmarks=True, refine_face_landmarks=False)
    
def _xyz(lms, ids=None):
    pts = lms.landmark
    sel = pts if ids is None else [pts[i] for i in ids]
    return np.array([[p.x, p.y, p.z] for p in sel], dtype=np.float32)

def extract_pose(job):
    """job = (video, out_path, start_ms|None, end_ms|None, min_vis, overwrite)."""
    video, out_path, start_ms, end_ms, min_vis, overwrite = job
    import cv2
    out = Path(out_path)
    try:
        if out.exists() and not overwrite:
            arr = np.load(out, mmap_mode="r")
            if arr.ndim == 3 and arr.shape[1:] == (N_KP, 3):
                cap = cv2.VideoCapture(str(video))
                fps = float(cap.get(cv2.CAP_PROP_FPS)); cap.release()
                return out_path, True, "exists", int(arr.shape[0]), fps, None
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            return out_path, False, "cannot open video", 0, 0.0, None
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        aspect = float(W) / float(H)
        n_frames = None
        if start_ms is not None:
            f0 = int(round(start_ms * fps / 1000.0))
            f1 = max(f0 + 1, int(round(end_ms * fps / 1000.0)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            n_frames = f1 - f0

        if hasattr(_HOL, "reset"):
            _HOL.reset()  # do not leak tracking state between clips
        P, V, LH, RH, FA = [], [], [], [], []
        nan = lambda n: np.full((n, 3), np.nan, dtype=np.float32)
        while n_frames is None or len(P) < n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            res = _HOL.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                P.append(_xyz(res.pose_landmarks, POSE_IDS))
                V.append([res.pose_landmarks.landmark[i].visibility for i in POSE_IDS])
            else:
                P.append(nan(N_POSE)); V.append([0.0] * N_POSE)
            LH.append(_xyz(res.left_hand_landmarks) if res.left_hand_landmarks else nan(N_HAND))
            RH.append(_xyz(res.right_hand_landmarks) if res.right_hand_landmarks else nan(N_HAND))
            FA.append(_xyz(res.face_landmarks, FACE_IDS) if res.face_landmarks else nan(N_FACE))
        cap.release()
        if not P:
            return out_path, False, "no frames decoded", 0, fps, None

        P, V, LH, RH, FA = (np.stack(x) for x in (P, V, LH, RH, FA))
        for a in (P, LH, RH, FA):  # isotropic axes (x and z are normalized by image width)
            a[..., 0] *= aspect
            a[..., 2] *= aspect
        arr, frac = assemble(P, np.asarray(V, dtype=np.float32), LH, RH, FA, min_vis)

        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, out)
        return out_path, True, "ok", int(arr.shape[0]), fps, frac
    except Exception as e:  # noqa: BLE001
        return out_path, False, f"{type(e).__name__}: {e}", 0, 0.0, None

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--data_dir", default=None, help="Default: <base_dir>/data/lsc_upf_data")
    ap.add_argument("--only", choices=["vocab", "train", "val", "test", "all"], default="all",
                    help="Which set(s): vocab gloss clips and/or the train/val/test ground-truth sentences. "
                         "Existing .npy files are skipped (unless --overwrite).")
    ap.add_argument("--max_items", type=int, default=None,
                    help="Max items per set (vocab clips / sentences per split). Manifests get a .max<N> suffix.")
    ap.add_argument("--workers", type=int,
                    default=min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))),
                    help="Each worker holds a full Holistic model (~2-3 GB); keep ~8 for 40G RAM.")
    ap.add_argument("--chunk_size", type=int, default=800,
                    help="Items per process pool; a fresh pool (fresh workers) is created per chunk, "
                         "which bounds memory growth without max_tasks_per_child (can deadlock on 3.11).")
    ap.add_argument("--stall_timeout", type=int, default=900,
                    help="Seconds without ANY item finishing before the pool is killed and its "
                         "unfinished items are skipped (reported as failures).")
    ap.add_argument("--min_visibility", type=float, default=0.3,
                    help="Pose landmarks below this visibility are re-interpolated.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry_run", action="store_true",
                    help="Check inputs/splits, write schema summary; no MediaPipe, no .npy.")
    args = ap.parse_args()

    base = Path(args.base_dir)
    data = base / "data"
    data_dir = Path(args.data_dir) if args.data_dir else data / "lsc_upf_data"
    poses_root = data / "lsc_upf_poses_3d"
    problems = []

    # ---------------- vocab plan ----------------
    vocab_jobs, vocab_entries = [], []
    clips_json = data / "raw_gloss_to_clips.json"
    if args.only in ("vocab", "all"):
        if not clips_json.exists():
            problems.append(f"missing {clips_json}")
        else:
            clips = json.loads(clips_json.read_text(encoding="utf-8"))
            for raw, lst in clips.items():
                for c in lst:
                    cp = Path(c["clip_path"])
                    clip_abs = cp if cp.is_absolute() else base / cp
                    out = poses_root / "vocab" / clip_abs.parent.name / (clip_abs.stem + ".npy")
                    vocab_entries.append((raw, c, out, clip_abs))
            if args.max_items:
                vocab_entries = vocab_entries[: args.max_items]
            missing = [str(e[3]) for e in vocab_entries if not e[3].exists()]
            if missing:
                problems.append(f"{len(missing)} clip files missing, e.g. {missing[:3]}")
            vocab_jobs = [(str(cl), str(out), None, None, args.min_visibility, args.overwrite)
                          for _, _, out, cl in vocab_entries if cl.exists()]
            assert len({j[1] for j in vocab_jobs}) == len(vocab_jobs), "duplicate pose output paths"

    # ---------------- sentence GT plan (train / val / test) ----------------
    # Deterministic 80/10/10 split (split_indices, random_state=42); output <split>_gt/<eaf_stem>__<start>_<end>.npy
    gt_splits = {"train": ["train"], "val": ["val"], "test": ["test"],
                 "all": ["train", "val", "test"]}.get(args.only, [])
    gt_entries = {s: [] for s in gt_splits}          # split -> [(sentence_idx, meta, video, out)]
    gt_jobs_by_path = {}                              # out path -> job (deduplicated)
    t2g = data / "t2g_dataset.jsonl"
    split_sizes = None
    if gt_splits:
        if not t2g.exists():
            problems.append(f"missing {t2g}")
        else:
            metas = load_t2g(t2g)
            tr, va, te = split_indices(len(metas))
            split_idx = {"train": tr, "val": va, "test": te}
            split_sizes = {k: len(v) for k, v in split_idx.items()}
            for s, expected in EXPECTED_SPLIT_SIZES.items():
                if split_sizes[s] != expected:
                    print(f"WARNING: expected {expected} {s} sentences, got {split_sizes[s]}")
            eaf_index = {}
            if data_dir.exists():
                for p in data_dir.rglob("*.eaf"):
                    eaf_index.setdefault(p.name, p)
            else:
                problems.append(f"missing data dir {data_dir}")
            for s in gt_splits:
                sel = sorted(split_idx[s])[: args.max_items] if args.max_items else sorted(split_idx[s])
                unresolved = []
                for i in sel:
                    m = metas[i]
                    eaf = eaf_index.get(m["file"])
                    video = resolve_video(eaf) if eaf else None
                    if video is None:
                        unresolved.append(m["file"])
                        continue
                    out = poses_root / f"{s}_gt" / f"{Path(m['file']).stem}__{m['start_ms']}_{m['end_ms']}.npy"
                    gt_entries[s].append((i, m, video, out))
                    gt_jobs_by_path.setdefault(str(out), (str(video), str(out), m["start_ms"], m["end_ms"],
                                                          args.min_visibility, args.overwrite))
                if unresolved:
                    problems.append(f"{len(unresolved)} {s} sentences without eaf/video, e.g. {unresolved[:3]}")
    gt_jobs = list(gt_jobs_by_path.values())
    n_gt = {s: len(e) for s, e in gt_entries.items()}

    print(f"Plan: {len(vocab_jobs)} vocab clips, GT sentences {n_gt} -> {len(gt_jobs)} unique jobs "
          f"(split sizes: {split_sizes})")
    for p in problems:
        print("PROBLEM:", p)

    if args.dry_run:
        summary = {
            "keypoint_layout": KEYPOINT_LAYOUT,
            "n_vocab_clips": len(vocab_jobs), "n_gt_sentences": n_gt,
            "split_sizes": split_sizes, "problems": problems,
            "example_vocab_entry": ({**vocab_entries[0][1], "pose_path": vocab_entries[0][2].relative_to(base).as_posix(),
                                     "num_frames": "int", "fps": "float", "valid_frac": "dict"}
                                    if vocab_entries else None),
            "example_gt_entries": {
                s: {"sentence_idx": e[0][0], "file": e[0][1]["file"],
                    "start_ms": e[0][1]["start_ms"], "end_ms": e[0][1]["end_ms"],
                    "ca": e[0][1]["ca"], "lsc": e[0][1]["lsc"], "source_video": e[0][2].name,
                    "split": s, "pose_path": e[0][3].relative_to(base).as_posix(),
                    "num_frames": "int", "fps": "float", "valid_frac": "dict"}
                for s, e in gt_entries.items() if e},
        }
        # numpy post-processing self-test (no MediaPipe): NaN gaps + undetected hand/face
        T = 6
        rng = np.random.default_rng(0)
        P = rng.normal(size=(T, N_POSE, 3)).astype(np.float32); P[2] = np.nan
        LH = rng.normal(size=(T, N_HAND, 3)).astype(np.float32); LH[1:4] = np.nan
        RH = np.full((T, N_HAND, 3), np.nan, dtype=np.float32)
        FA = np.full((T, N_FACE, 3), np.nan, dtype=np.float32)
        arr, _ = assemble(P, np.ones((T, N_POSE), np.float32), LH, RH, FA, 0.3)
        assert arr.shape == (T, 76, 3) and arr.dtype == np.float32 and np.isfinite(arr).all()
        print("assemble() self-test OK:", arr.shape)

        out_json = data / "pose_extraction_dry_run.json"
        if data.exists():
            out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Dry run complete; schema summary written to {out_json}")
        return

    # ---------------- real run ----------------
    if problems and any(p.startswith("missing") and ("raw_gloss" in p or "t2g" in p) for p in problems):
        sys.exit("Aborting: required inputs are missing (see PROBLEM lines).")
    poses_root.mkdir(parents=True, exist_ok=True)
    (poses_root / "keypoint_layout.json").write_text(json.dumps(KEYPOINT_LAYOUT, indent=2), encoding="utf-8")

    all_jobs = vocab_jobs + gt_jobs
    results = {}
    # Download/initialise the model once here: otherwise every worker tries to fetch and
    # write pose_landmark_heavy.tflite into site-packages at the same time.
    _init_worker()
    _HOL.close()
    ctx = mp_ctx.get_context("spawn")
    done_total, broken_in_a_row = 0, 0
    for c0 in range(0, len(all_jobs), args.chunk_size):
        chunk = all_jobs[c0:c0 + args.chunk_size]
        pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, mp_context=ctx)
        pending = {pool.submit(extract_pose, j): j[1] for j in chunk}
        problem = None
        while pending:
            done, _ = wait(pending, timeout=args.stall_timeout, return_when=FIRST_COMPLETED)
            if not done:
                problem = f"stalled (> {args.stall_timeout}s without progress)"
                break
            for fut in done:
                out_path = pending.pop(fut)
                try:
                    _, ok, msg, T, fps, frac = fut.result()
                except BrokenProcessPool:
                    problem = "worker died (OOM?)"
                    pending[fut] = out_path
                    break
                results[out_path] = (ok, msg, T, fps, frac)
                done_total += 1
                if not ok:
                    print(f"FAILED {out_path}: {msg}", flush=True)
            if problem:
                break
        if problem:
            print(f"Chunk {c0}-{c0 + len(chunk)}: {problem}; skipping {len(pending)} unfinished items "
                  "(re-run to retry them).", flush=True)
            for pr in list(getattr(pool, "_processes", {}).values()):
                try:
                    pr.kill()
                except Exception:  # noqa: BLE001
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            broken_in_a_row += 1
            if broken_in_a_row >= 3:
                sys.exit("3 consecutive problem chunks; aborting (lower --workers / inspect videos).")
        else:
            pool.shutdown(wait=True)
            broken_in_a_row = 0
        nfail = sum(1 for r in results.values() if not r[0])
        print(f"Processed {done_total}/{len(all_jobs)} (failed: {nfail})", flush=True)
    print()

    def extra(out):
        ok, _, T, fps, frac = results[str(out)]
        d = {"pose_path": out.relative_to(base).as_posix(), "num_frames": T, "fps": round(fps, 3)}
        if frac:
            d["valid_frac"] = {k: round(v, 3) for k, v in frac.items()}
        return d

    failures = []
    # A --max_items smoke test must not overwrite the full manifests.
    sfx = f".max{args.max_items}" if args.max_items else ""
    if args.only in ("vocab", "all"):
        manifest = defaultdict(list)
        for raw, c, out, _ in vocab_entries:
            r = results.get(str(out))
            if r and r[0]:
                manifest[raw].append({**c, **extra(out)})
            else:
                failures.append(str(out))
        name = f"raw_gloss_to_poses{sfx}.json"
        (data / name).write_text(
            json.dumps(dict(sorted(manifest.items())), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {sum(map(len, manifest.values()))} clips / {len(manifest)} glosses")
    for s, entries in gt_entries.items():
        rows = []
        for i, m, video, out in entries:
            r = results.get(str(out))
            if r and r[0]:
                rows.append({"sentence_idx": i, "file": m["file"], "start_ms": m["start_ms"],
                             "end_ms": m["end_ms"], "ca": m["ca"], "lsc": m["lsc"],
                             "source_video": video.name, "split": s, **extra(out)})
            else:
                failures.append(str(out))
        name = f"{s}_gt_poses{sfx}.json"
        (data / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {len(rows)} sentences")
    if failures:
        (data / "pose_extraction_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"{len(failures)} items failed (listed in data/pose_extraction_failures.json)")

if __name__ == "__main__":
    main()
