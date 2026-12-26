"""GIF / PNG previews of stitched sequences next to the ground truth."""
from pathlib import Path

import matplotlib
import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.config import L_HIP, R_HIP

_EDGES = None


def _skeleton_edges():
    """Edges + RGB colors of poses/visualize.py (pose green, L hand blue, R hand red, face yellow)."""
    global _EDGES
    if _EDGES is None:
        from lsc_slt.poses import visualize as viz
        _EDGES = (np.array([(a, b) for a, b, _ in viz.EDGES]),
                  [(c[2] / 255, c[1] / 255, c[0] / 255) for _, _, c in viz.EDGES])   # BGR -> RGB
    return _EDGES


def render_gif(path: str | Path, panels: list[tuple], title: str, fps_out: int = 12) -> None:
    """Side-by-side front projections (x, y) -> animated GIF + PNG of the middle frame.
    panels: list of (name, poses (T, 76, 3), labels (T,), gloss name per label index)."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection

    edges, colors = _skeleton_edges()
    shown = np.setdiff1d(np.arange(N_KP), [L_HIP, R_HIP])    # frame the signing space; hips are off-screen
    xy = np.concatenate([p[:, shown, :2].reshape(-1, 2) for _, p, _, _ in panels])
    lo, hi = np.percentile(xy, 0.5, axis=0), np.percentile(xy, 99.5, axis=0)
    pad = 0.08 * float((hi - lo).max())
    n = max(len(p) for _, p, _, _ in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 4.2), dpi=90)
    artists = []
    for ax, (name, *_) in zip(np.atleast_1d(axes), panels):
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(hi[1] + pad, lo[1] - pad)          # image y points down
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=9)
        lc = LineCollection([], colors=colors, linewidths=1.2)
        ax.add_collection(lc)
        artists.append((lc, ax.text(0.5, 0.02, "", transform=ax.transAxes, ha="center", fontsize=8)))
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()

    def draw(t):
        for (_, p, lab, names), (lc, txt) in zip(panels, artists):
            k = min(t, len(p) - 1)
            lc.set_segments(np.stack([p[k, edges[:, 0], :2], p[k, edges[:, 1], :2]], axis=1))
            lbl = int(lab[k])
            text = "[transition]" if lbl == -1 else (names[lbl] if 0 <= lbl < len(names) else "")
            txt.set_text(f"{text}  {k + 1}/{len(p)}" + (" (end)" if t >= len(p) else ""))
            txt.set_color("red" if lbl == -1 else "black")
        return []

    FuncAnimation(fig, draw, frames=n, blit=False).save(str(path), writer=PillowWriter(fps=fps_out))
    draw(n // 2)
    fig.savefig(str(Path(path).with_suffix(".png")))
    plt.close(fig)
