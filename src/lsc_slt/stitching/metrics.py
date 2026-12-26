"""Stitching metrics: boundary / interior jerk, DTW-MJE, coverage, clip-selection and T2G text scores."""
from collections import Counter, defaultdict

import numpy as np

from lsc_slt.stitching.config import LEVELS, TIER_ACTIVE


def window_jerk(x: np.ndarray, fps: float) -> np.ndarray:
    """Jerk magnitude per 4-frame window t..t+3: mean over joints of ||Δ³x|| * fps³ -> (T-3,)."""
    if len(x) < 4:
        return np.zeros(0)
    x = x.astype(np.float64)
    d3 = x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]
    return np.linalg.norm(d3, axis=-1).mean(-1) * fps ** 3


def jerk_split(x: np.ndarray, labels: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(boundary, interior) window jerks. Boundary: the window touches a transition frame (-1) or spans two
    clips; interior: all 4 frames inside one clip. Windows touching an ignored frame (-2) are dropped."""
    j = window_jerk(x, fps)
    if not len(j):
        return j, j
    L = np.lib.stride_tricks.sliding_window_view(np.asarray(labels), 4)
    keep = ~(L == -2).any(1)
    interior = (L == L[:, :1]).all(1) & (L[:, 0] >= 0)
    return j[keep & ~interior], j[keep & interior]


def dtw_mje(a: np.ndarray, b: np.ndarray) -> float:
    """DTW-MJE: dynamic time warping with a mean-joint-Euclidean frame cost; returns the accumulated cost of
    the optimal path divided by its length (= mean joint error over the aligned frame pairs)."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    n, m = len(a), len(b)
    D = np.empty((n, m))
    for i in range(n):
        S = np.cumsum(np.linalg.norm(b - a[i], axis=-1).mean(-1))
        if i == 0:
            D[0] = S
            continue
        A = np.minimum(D[i - 1], np.concatenate([[np.inf], D[i - 1, :-1]]))    # from above / diagonal
        # D[i, j] = c[j] + min(A[j], D[i, j-1])  ==  S[j] + min_{k<=j} (A[k] - S[k-1])
        D[i] = S + np.minimum.accumulate(A - np.concatenate([[0.0], S[:-1]]))
    i, j, length = n - 1, m - 1, 1
    while i > 0 or j > 0:                                   # backtrack the optimal path for its length
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = int(np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])))
            i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
        length += 1
    return float(D[-1, -1] / length)


def index_val_clips(manifest: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """source_eaf -> active-tier val annotations (only for the real-signing jerk reference; never stitched)."""
    out = defaultdict(list)
    for raw, clips in manifest.items():
        for c in clips:
            if c["split"] == "val" and c["tier"] == TIER_ACTIVE:
                out[c["source_eaf"]].append({**c, "raw_gloss": raw})
    return out


def gt_labels(row: dict, val_clips: dict[str, list[dict]], T: int, fps: float) -> tuple[np.ndarray, list[str]]:
    """Per-frame labels of a GT sentence from its active-tier annotations: annotation index inside a gloss,
    -1 in gaps between glosses, -2 before the first / after the last gloss. Returns (labels, gloss names)."""
    def frame(ms):
        return int(round(ms * fps / 1000.0))      # same frame rule as poses/extract_poses.py
    f0 = frame(row["start_ms"])
    anns = sorted((c for c in val_clips.get(row["file"], [])
                   if row["start_ms"] <= 0.5 * (c["start_ms"] + c["end_ms"]) <= row["end_ms"]),
                  key=lambda c: (c["start_ms"], c["end_ms"]))
    lab = np.full(T, -2, dtype=np.int16)
    if anns:
        lab[max(0, frame(anns[0]["start_ms"]) - f0):max(0, frame(max(c["end_ms"] for c in anns)) - f0)] = -1
        for k, c in enumerate(anns):
            lab[max(0, frame(c["start_ms"]) - f0):max(0, frame(c["end_ms"]) - f0)] = k
    return lab, [c["raw_gloss"] for c in anns]


def text_scores(hyps: list[str], refs: list[str]) -> dict:
    """Corpus BLEU / chrF of decoded T2G strings vs. reference glosses, both lowercased (as in training)."""
    try:
        import sacrebleu
    except ImportError:
        return {"bleu": None, "chrf": None, "note": "sacrebleu not installed"}
    h, r = [s.lower() for s in hyps], [[s.lower() for s in refs]]
    return {"bleu": round(sacrebleu.corpus_bleu(h, r).score, 2), "chrf": round(sacrebleu.corpus_chrf(h, r).score, 2)}


def new_acc() -> dict:
    """Empty accumulator of the per-sentence statistics of one gloss source x mode."""
    return {"b_sum": 0.0, "b_n": 0, "i_sum": 0.0, "i_n": 0, "ratio": [], "dtw": [], "dur": [], "T": [], "n_empty": 0}


def add_jerk(acc: dict, b: np.ndarray, i: np.ndarray) -> None:
    """Add the boundary (b) and interior (i) window jerks of one sentence."""
    acc["b_sum"] += float(b.sum())
    acc["b_n"] += len(b)
    acc["i_sum"] += float(i.sum())
    acc["i_n"] += len(i)
    if len(b) and len(i) and i.mean() > 0:
        acc["ratio"].append(float(b.mean() / i.mean()))


def rnd(v: float | None, nd: int = 4) -> float | None:
    """Rounded float; None stays None."""
    return None if v is None else round(float(v), nd)


def jerk_summary(acc: dict) -> dict:
    """Boundary / interior jerk and their ratio over all sentences."""
    b = acc["b_sum"] / acc["b_n"] if acc["b_n"] else None
    i = acc["i_sum"] / acc["i_n"] if acc["i_n"] else None
    return {"boundary_jerk_ratio": rnd(b / i) if b is not None and i else None,
            "boundary_jerk_ratio_median_sentence": rnd(np.median(acc["ratio"])) if acc["ratio"] else None,
            "boundary_jerk": rnd(b, 2), "interior_jerk": rnd(i, 2),
            "n_boundary_windows": acc["b_n"], "n_interior_windows": acc["i_n"]}


def mode_summary(acc: dict, raw: dict) -> dict:
    """raw: jerk_summary() of the raw mode of the same gloss source (reference of the *_vs_raw ratios).
    The Butterworth filter also denoises clip interiors, so compare boundary_jerk_vs_raw across modes and
    read interior_jerk_vs_raw as articulation damping."""
    out = jerk_summary(acc)
    for key in ("boundary_jerk", "interior_jerk"):
        out[f"{key}_vs_raw"] = rnd(out[key] / raw[key]) if out[key] and raw[key] else None
    for key, name in (("dtw", "dtw_mje"), ("dur", "duration_ratio")):
        out[f"{name}_mean"] = rnd(np.mean(acc[key])) if acc[key] else None
        out[f"{name}_median"] = rnd(np.median(acc[key])) if acc[key] else None
    out["frames_mean"] = rnd(np.mean(acc["T"]), 1) if acc["T"] else None
    out["n_sentences"], out["n_empty"] = len(acc["dtw"]), acc["n_empty"]
    return out


def coverage_summary(plans: list[dict]) -> dict:
    """Gloss coverage and out-of-vocabulary statistics of the selection plans."""
    covs = [p["coverage"] for p in plans]
    n_tok = sum(len(p["glosses"]) for p in plans)
    n_oov = sum(len(p["oov"]) for p in plans)
    top = Counter((t, why) for p in plans for t, why in p["oov"]).most_common(20)
    return {"token_coverage": rnd((n_tok - n_oov) / max(n_tok, 1)),
            "sentence_coverage_mean": rnd(np.mean(covs)) if covs else None,
            "n_sentences": len(plans), "n_full": sum(c == 1.0 for c in covs),
            "n_ge_0.90": sum(c >= 0.9 for c in covs), "n_ge_0.85": sum(c >= 0.85 for c in covs),
            "n_tokens": n_tok, "glosses_per_sentence": rnd(n_tok / max(len(plans), 1), 2),
            "oov_by_reason": dict(Counter(why for p in plans for _, why in p["oov"])),
            "top_oov": [[t, why, k] for (t, why), k in top]}


def selection_summary(plans: list[dict]) -> dict:
    """Anchor signers, fallback levels and share of anchor clips of the selection plans."""
    picks = [(p["anchor_signer"], c) for p in plans for c in p["clips"]]
    return {"anchor_signers": dict(Counter(p["anchor_signer"] for p in plans if p["anchor_signer"]).most_common()),
            "pool_levels": {lv: sum(c["level"] == lv for _, c in picks) for lv in LEVELS},
            "frac_clips_from_anchor": rnd(sum(c["signer"] == a for a, c in picks) / max(len(picks), 1)),
            "n_clips": len(picks)}
