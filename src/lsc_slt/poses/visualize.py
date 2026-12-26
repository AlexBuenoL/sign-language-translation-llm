"""
Visual sanity check of the 3D pose extraction (poses/extract_poses.py).

Picks random items that have both a video and a cached (T, 76, 3) .npy and renders, side by side:
  [original video] | [video + 2D skeleton overlay] | [3D skeleton, front view (x,y)] | [3D skeleton, side view (z,y)]
into one .mp4 (+ a .png of the middle frame) per item. If the overlay follows the signer and the
side view shows arms/hands at plausible depths, the extraction is correct.

Sources:
  vocab : clips of data/raw_gloss_to_poses.json  (video = data/lsc_upf_vocab/... .mp4)
  val   : sentences of data/val_gt_poses.json    (video = data/lsc_upf_data/**/<source_video>, sliced
          with the same frame rule as the extractor: frame = round(ms * fps / 1000))

Usage (cluster, env-pose):
    python -m lsc_slt.poses.visualize --n 6
    python -m lsc_slt.poses.visualize --source val --n 3 --seed 1 --slowdown 2
    python -m lsc_slt.poses.visualize --gloss IX1 --n 4
    python -m lsc_slt.poses.visualize --dry_run          # checks arrays, renders 1 synthetic frame, writes nothing

Colors: pose = green, LEFT hand = blue, RIGHT hand = red, face = yellow (left/right = signer's own sides).
"""
import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path
from types import ModuleType

import numpy as np

from lsc_slt.poses.keypoints import L_WRIST, N_KP, R_WRIST, SLICES
from lsc_slt.utils.paths import BASE_DIR

# --------------------------------------------------------------------------- #
# Skeleton definition (indices into the 76-keypoint axis)
# --------------------------------------------------------------------------- #
GREEN, BLUE, RED, YELLOW = (0, 200, 0), (255, 130, 0), (0, 0, 255), (0, 220, 220)  # BGR


def _build_edges():
    po, lh, rh, fa = (SLICES[k][0] for k in ("pose", "left_hand", "right_hand", "face"))
    # pose local: 0 nose,1 L ear,2 R ear,3 L sh,4 R sh,5 L el,6 R el,7 L wr,8 R wr,9 L hip,10 R hip
    pose = [(0, 1), (0, 2), (3, 4), (3, 5), (5, 7), (4, 6), (6, 8), (3, 9), (4, 10), (9, 10)]
    hand = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
            (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
    # face local: outer lips 0-6 (loop), inner lips 7-10 (loop), brows 11-13 / 14-16, eyes 17-19 / 20-22
    loop = lambda a, n: [(a + i, a + (i + 1) % n) for i in range(n)]
    face = loop(0, 7) + loop(7, 4) + [(11, 12), (12, 13), (14, 15), (15, 16), (17, 18), (18, 19), (20, 21), (21, 22)]
    e = [(po + a, po + b, GREEN) for a, b in pose]
    e += [(lh + a, lh + b, BLUE) for a, b in hand]
    e += [(rh + a, rh + b, RED) for a, b in hand]
    e += [(fa + a, fa + b, YELLOW) for a, b in face]
    return e


EDGES = _build_edges()
KP_COLORS = ([GREEN] * (SLICES["pose"][1] - SLICES["pose"][0]) + [BLUE] * 21 + [RED] * 21
             + [YELLOW] * (SLICES["face"][1] - SLICES["face"][0]))


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_array(arr: np.ndarray, expected_T: int | None = None) -> dict:
    """Shape/dtype/NaN assertions + hand-anchoring check. Returns a dict of stats."""
    assert arr.ndim == 3 and arr.shape[1:] == (N_KP, 3), f"bad shape {arr.shape}"
    assert arr.dtype == np.float32, f"bad dtype {arr.dtype}"
    assert np.isfinite(arr).all(), "NaN/inf in array"
    if expected_T is not None:
        assert arr.shape[0] == expected_T, f"T={arr.shape[0]} but manifest says {expected_T}"
    po, lh, rh = SLICES["pose"][0], SLICES["left_hand"][0], SLICES["right_hand"][0]
    anchor_l = np.abs(arr[:, lh] - arr[:, po + L_WRIST]).max()
    anchor_r = np.abs(arr[:, rh] - arr[:, po + R_WRIST]).max()
    assert anchor_l < 1e-4 and anchor_r < 1e-4, f"hands not anchored to wrists ({anchor_l}, {anchor_r})"
    return {"T": int(arr.shape[0]), "x_range": [float(arr[..., 0].min()), float(arr[..., 0].max())],
            "y_range": [float(arr[..., 1].min()), float(arr[..., 1].max())],
            "z_range": [float(arr[..., 2].min()), float(arr[..., 2].max())]}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _ascii(text, n=70):
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return t[:n]


def draw_skeleton(cv2: ModuleType, img: np.ndarray, pts: np.ndarray) -> None:
    """pts: (76, 2) pixel coordinates."""
    for a, b, col in EDGES:
        cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), col, 1, cv2.LINE_AA)
    for k in range(N_KP):
        cv2.circle(img, tuple(int(v) for v in pts[k]), 2, KP_COLORS[k], -1, cv2.LINE_AA)


def sequence_bounds(arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Fixed center/span for the whole sequence so the 3D views do not jitter."""
    lo, hi = arr.reshape(-1, 3).min(0), arr.reshape(-1, 3).max(0)
    return (lo + hi) / 2, float((hi - lo).max()) * 1.15 + 1e-6


def render_frame(cv2: ModuleType, frame: np.ndarray | None, pts3: np.ndarray, bounds: tuple[np.ndarray, float], H: int,
                 lines: list[str]) -> np.ndarray:
    """Compose [video | video+overlay | front | side] at height H. frame may be None (black)."""
    center, span = bounds
    if frame is None:
        frame = np.zeros((H, int(H * 16 / 9), 3), dtype=np.uint8)
    scale = H / frame.shape[0]
    base = cv2.resize(frame, (int(round(frame.shape[1] * scale)), H))
    over = base.copy()
    draw_skeleton(cv2, over, pts3[:, :2] * H)       # px = x*H, py = y*H (x was scaled by W/H)
    for name, k in (("L", SLICES["pose"][0] + L_WRIST), ("R", SLICES["pose"][0] + R_WRIST)):
        cv2.putText(over, name, (int(pts3[k, 0] * H) + 6, int(pts3[k, 1] * H) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def view(u_axis, title):
        img = np.full((H, H, 3), 30, dtype=np.uint8)
        pts = np.stack([(pts3[:, u_axis] - center[u_axis]) / span * H + H / 2,
                        (pts3[:, 1] - center[1]) / span * H + H / 2], axis=1)
        draw_skeleton(cv2, img, pts)
        cv2.putText(img, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    front, side = view(0, "3D front (x,y)"), view(2, "3D side (z,y) camera=left")
    for i, text in enumerate(lines):
        cv2.putText(over, text, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(over, text, (6, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([base, over, front, side], axis=1)


def read_frames(cv2: ModuleType, video: str | Path, start_frame: int | None,
                count: int | None) -> tuple[list[np.ndarray], float]:
    """Up to count BGR frames of a video from start_frame on, and its fps ([], 0.0 if it cannot be opened)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return [], 0.0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    while count is None or len(frames) < count:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, fps


# --------------------------------------------------------------------------- #
# Item selection
# --------------------------------------------------------------------------- #
def select_items(args: argparse.Namespace, base: Path, data_dir: Path) -> list[dict]:
    """Seeded random sample of --n vocab clips and / or val sentences from the pose manifests."""
    rng = random.Random(args.seed)
    items = []
    if args.source in ("vocab", "both"):
        m = json.loads((base / "data" / "raw_gloss_to_poses.json").read_text(encoding="utf-8"))
        glosses = [g for g in m if (not args.gloss or g == args.gloss)
                   and any(c["num_frames"] >= args.min_frames for c in m[g])]
        if not glosses:
            sys.exit("No vocab gloss matches (check --gloss / --min_frames).")
        for g in rng.sample(glosses, min(args.n, len(glosses))):  # gloss first: avoids IX1 domination
            c = rng.choice([c for c in m[g] if c["num_frames"] >= args.min_frames])
            items.append({"kind": "vocab", "name": g, "npy": base / c["pose_path"], "video": base / c["clip_path"],
                          "start_frame": 0, "T": c["num_frames"], "info": c})
    if args.source in ("val", "both") and not args.gloss:
        rows = json.loads((base / "data" / "val_gt_poses.json").read_text(encoding="utf-8"))
        for r in rng.sample(rows, min(args.n, len(rows))):
            video = next(data_dir.rglob(r["source_video"]), None)
            items.append({"kind": "val", "name": r["file"].replace(".eaf", "") + f"_{r['start_ms']}", "npy": base / r["pose_path"],
                          "video": video, "start_frame": None, "T": r["num_frames"], "info": r})
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--data_dir", default=None, help="Default: <base_dir>/data/lsc_upf_data")
    ap.add_argument("--out_dir", default=None, help="Default: <base_dir>/data/viz_3d_check")
    ap.add_argument("--source", choices=["vocab", "val", "both"], default="both")
    ap.add_argument("--n", type=int, default=5, help="Items per source.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gloss", default=None, help="Only this exact raw gloss (vocab only).")
    ap.add_argument("--min_frames", type=int, default=8, help="Skip vocab clips shorter than this.")
    ap.add_argument("--height", type=int, default=360, help="Panel height in pixels.")
    ap.add_argument("--slowdown", type=float, default=1.0, help="Output fps = video fps / slowdown.")
    ap.add_argument("--dry_run", action="store_true",
                    help="Check arrays + render one synthetic frame; write nothing.")
    args = ap.parse_args()

    base = Path(args.base_dir)
    data_dir = Path(args.data_dir) if args.data_dir else base / "data" / "lsc_upf_data"
    out_dir = Path(args.out_dir) if args.out_dir else base / "data" / "viz_3d_check"

    items = select_items(args, base, data_dir)
    print(f"Selected {len(items)} items.")

    try:
        import cv2
    except ImportError:
        cv2 = None
        if not args.dry_run:
            sys.exit("cv2 not available (use env-pose).")

    for it in items:
        arr = np.load(it["npy"])
        stats = check_array(arr, it["T"])
        it["arr"] = arr
        vid_ok = it["video"] is not None and Path(it["video"]).exists()
        print(f"[{it['kind']}] {it['name']}: T={stats['T']} video={'ok' if vid_ok else 'MISSING'} "
              f"x={stats['x_range'][0]:.2f}..{stats['x_range'][1]:.2f} "
              f"y={stats['y_range'][0]:.2f}..{stats['y_range'][1]:.2f} z={stats['z_range'][0]:.2f}..{stats['z_range'][1]:.2f} "
              f"valid_frac={it['info'].get('valid_frac')}")

    if args.dry_run:
        if cv2 is not None:
            arr = items[0]["arr"] if items else np.random.default_rng(0).normal(0.5, 0.1, (3, N_KP, 3)).astype(np.float32)
            img = render_frame(cv2, None, arr[0], sequence_bounds(arr), args.height, ["dry run"])
            assert img.shape[0] == args.height and img.dtype == np.uint8
            print("Rendered synthetic frame:", img.shape)
        else:
            print("cv2 missing: skipped render test.")
        print("Dry run OK; nothing written.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for n, it in enumerate(items):
        arr, T = it["arr"], it["arr"].shape[0]
        if it["video"] is None or not Path(it["video"]).exists():
            print(f"SKIP {it['name']}: video not found")
            continue
        if it["kind"] == "val":  # same frame rule as the extractor
            cap = cv2.VideoCapture(str(it["video"]))
            fps0 = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            cap.release()
            start = int(round(it["info"]["start_ms"] * fps0 / 1000.0))
        else:
            start = 0
        frames, fps = read_frames(cv2, it["video"], start, T)
        if len(frames) != T:
            print(f"WARNING {it['name']}: video yields {len(frames)} frames but .npy has T={T}")
        m = min(len(frames), T)
        if m == 0:
            print(f"SKIP {it['name']}: no frames")
            continue
        bounds = sequence_bounds(arr)
        title = it["name"] if it["kind"] == "vocab" else _ascii(it["info"].get("ca", ""), 60)
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", _ascii(it["name"], 60))
        out_mp4 = out_dir / f"{it['kind']}_{n:02d}_{safe}.mp4"
        writer = None
        for t in range(m):
            lines = [_ascii(title), f"frame {t + 1}/{m}  fps={fps:.1f}"]
            comp = render_frame(cv2, frames[t], arr[t], bounds, args.height, lines)
            if writer is None:
                writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(fps / args.slowdown, 1.0), (comp.shape[1], comp.shape[0]))
            writer.write(comp)
            if t == m // 2:
                cv2.imwrite(str(out_mp4.with_suffix(".png")), comp)
        writer.release()
        print(f"Wrote {out_mp4}")
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
