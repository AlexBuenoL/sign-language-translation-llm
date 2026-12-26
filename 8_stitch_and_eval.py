"""
Part B: clean LSC gloss sequence -> stitched canonical 3D pose sequence (T, 76, 3) float32, and the
validation ablation of the stitching modes on the 279 LSC-UPF validation sentences.

  Catalan text --T2G (M2M100, forced BOS __lsc__, uppercased)--> clean glosses
    --signer-anchored, train-split-only clip selection (data/raw_gloss_to_poses.json)--> clips
    --canonical normalization (per-clip median hip midpoint -> origin, shoulder width -> 1)-->
    --mode: raw | interp (rest-frame trim + transition bridges) | interp_butterworth (+ zero-phase low-pass)

Report:  logs/stitching_eval_report.json      Visuals: logs/stitch_visuals/val_<idx>.gif (+ .png)
Design and metric definitions: docs/2_stitching_and_eval.md

Usage (cluster):  sbatch 8_run_stitch_eval.sh [--max_samples 20] [--sources oracle]
Local check:      python 8_stitch_and_eval.py --dry_run --base_dir . [--max_samples 5]
Library use (e.g. Stage 5 synthetic generation):
    spec = importlib.util.spec_from_file_location("stitch", "8_stitch_and_eval.py")
    st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
    out = st.stitch_catalan_sentence("Et fa mal el cap?")       # out["poses"]: (T, 76, 3) float32
"""
import argparse
import importlib.util
import json
import math
import re
import sys
import time
import zlib
import scipy.signal
import matplotlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"
REPO = Path(__file__).resolve().parent


def _load_module(name, path):
    """Load a repo script whose file name starts with a digit (not importable by name)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ex = _load_module("extract3d", REPO / "7_extract_3d_poses.py")        # keypoint layout + split helpers
_cg = _load_module("clean_gloss", REPO / "2_clean_gloss_mapping.py")   # standardize_gloss()

# --------------------------------------------------------------------------- #
# Layout / configuration
# --------------------------------------------------------------------------- #
N_KP, SLICES = _ex.N_KP, _ex.SLICES
_P = {name: i for i, name in enumerate(_ex.POSE_NAMES)}     # the pose block starts at index 0
L_SH, R_SH = _P["left_shoulder"], _P["right_shoulder"]
L_WR, R_WR = _P["left_wrist"], _P["right_wrist"]
L_HIP, R_HIP = _P["left_hip"], _P["right_hip"]
WRISTS = [L_WR, R_WR]
MANUAL = slice(0, SLICES["right_hand"][1])     # pose + both hands = 53 joints: metric joints (face excluded)
assert SLICES["pose"][0] == 0 and MANUAL.stop == 53, SLICES
TIER_ACTIVE = "Glossa mà activa"
MODES = ("raw", "interp", "interp_butterworth")
LEVELS = ("good+anchor", "good", "anchor", "any")          # candidate-pool fallback cascade

# Raw-variant preference. A clean lemma pools morphological variants, but T2G lemmas carry no location or
# spelling information, so the neutral form is the safer guess: e.g. IX -> plain pointing, not IX-oïda-1 (ear).
BODY_LOCATIONS = {"MÀ", "MANS", "BRAÇ", "BRAÇOS", "CAP", "OÏDA", "ORELLA", "PEU", "PEUS", "COS", "ULL", "ULLS",
                  "ESPATLLA", "CARA", "PANXA", "NAS", "COLZE", "COLL", "BOCA", "GENOLL", "CAMA", "CAMES",
                  "LLENGUA", "CABELL", "PLANTA", "AIXELLA", "FETGE", "DRETA", "ESQUERRA"}
_RE_FINGERSPELLED = re.compile(r"^DC[.:\-\s]|^([A-ZÇÀ-Ú]-)+[A-ZÇÀ-Ú]$")   # 'dc: M-A-R', 'A-N-N-A'


def _gloss_tokens(gloss):
    g = gloss.strip('[]"@ ').upper().replace("_", "-")
    return g, {t.strip('"') for t in re.split(r"[-\s>]+", g) if t.strip('"')}


def variant_kind(raw, lemma):
    """'fingerspelled', 'location' (a body-location token that is not part of the lemma itself, e.g.
    IX-oïda-1, INFLAR-5d-peu, PICOR-E-mà) or None (neutral)."""
    g, toks = _gloss_tokens(raw)
    if _RE_FINGERSPELLED.match(g):
        return "fingerspelled"
    return "location" if (toks - _gloss_tokens(lemma)[1]) & BODY_LOCATIONS else None


def dispreferred_variants(raws, lemma):
    """Raw variants to avoid when the lemma has an alternative: fingerspelled forms if a signed form exists
    (e.g. MAR, COM), then location-marked forms if a neutral one exists (e.g. IX, INFLAR, PICOR). Lemmas whose
    only forms are fingerspelled (O = 'or' is fingerspelled in LSC-UPF) or location-marked (MAL-DE-CAP, ...)
    keep all their variants."""
    kind = {r: variant_kind(r, lemma) for r in raws}
    avoid = {r for r in raws if kind[r] == "fingerspelled"}
    if len(avoid) == len(raws):
        avoid = set()
    rest = [r for r in raws if r not in avoid]
    location = {r for r in rest if kind[r] == "location"}
    if len(location) < len(rest):
        avoid |= location
    return avoid


@dataclass
class StitchConfig:
    fps: float = 25.0           # every LSC-UPF clip / sentence is 25 fps (asserted when the bank is built)
    alpha_crop: float = 0.05    # Walsh et al. rest-frame crop: fraction of dominant-wrist travel trimmed per edge
    bridge: str = "cubic"       # transition shape: "cubic" (Hermite, velocity-continuous) or "linear"
    min_bridge: int = 2         # transition frames (real LSC-UPF inter-gloss gaps: median 2.6, p90 4.2 frames)
    max_bridge: int = 8
    cutoff_hz: float = 8.0      # Butterworth low-pass cutoff, strictly below Nyquist (fps / 2)
    order: int = 4


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def signer_of(eaf_name):
    """'BSC_T4_DAD_00053_CW_20250513.eaf' -> 'CW' (5th '_' field; robust to '..eaf' / ' 2.eaf' names)."""
    parts = Path(eaf_name).name.split("_")
    return parts[4] if len(parts) > 5 else "UNK"


# --------------------------------------------------------------------------- #
# Canonical normalization + per-clip features
# --------------------------------------------------------------------------- #
def canonicalize(arr):
    """(T, 76, 3) extractor coordinates -> float32 canonical coordinates (units = shoulder widths).

    Every frame is translated by the clip's *median* hip midpoint and divided by its *median* 3D shoulder
    width. One offset/scale per clip: hips are often out of frame (MediaPipe estimates them), so per-frame
    centering would inject hip jitter into all 76 joints. No yaw rotation (MediaPipe z is noisy; frontal camera).
    """
    arr = np.asarray(arr, dtype=np.float64)
    hip = np.median(0.5 * (arr[:, L_HIP] + arr[:, R_HIP]), axis=0)
    width = float(np.median(np.linalg.norm(arr[:, L_SH] - arr[:, R_SH], axis=-1)))
    if not np.isfinite(width) or width < 1e-4:
        raise ValueError(f"degenerate shoulder width {width}")
    out = ((arr - hip) / width).astype(np.float32)
    assert np.isfinite(out).all(), "NaN/inf after canonicalization"
    return out


def trim_bounds(x, alpha):
    """Walsh et al. rest-frame crop on the dominant (most travelled) wrist.

    Leading/trailing frames are dropped while the cumulative wrist travel from that edge stays within
    alpha * total travel. Returns [s, e); the whole clip if T < 6 or if fewer than max(3, ceil(T/2)) frames
    would remain (continuous-signing slices are short and already tightly annotated).
    """
    T = len(x)
    if alpha <= 0 or T < 6:
        return 0, T
    steps = np.linalg.norm(np.diff(x[:, WRISTS], axis=0), axis=-1)       # (T-1, 2)
    d = steps[:, int(steps.sum(0).argmax())]
    total = float(d.sum())
    if total <= 1e-8:
        return 0, T
    cum = np.concatenate([[0.0], np.cumsum(d)])                         # travel from frame 0 up to frame k
    s = int(np.searchsorted(cum, alpha * total, side="right")) - 1
    rcum = cum[-1] - cum[::-1]                                           # travel from frame T-1-k to the end
    e = T - (int(np.searchsorted(rcum, alpha * total, side="right")) - 1)
    if e - s < max(3, math.ceil(T / 2)):
        return 0, T
    return s, e


def edge_velocity(x, end):
    """Mean per-frame velocity of every joint over the last (end=True) / first <= 3 steps -> (76, 3)."""
    k = min(3, len(x) - 1)
    if k <= 0:
        return np.zeros(x.shape[1:], dtype=np.float32)
    return (x[-1] - x[-1 - k]) / k if end else (x[k] - x[0]) / k


def clip_features(x, cfg):
    """Canonical clip -> trim range, boundary wrist positions and edge velocities (of the trimmed part)."""
    s, e = trim_bounds(x, cfg.alpha_crop)
    seg = x[s:e]
    return {"x": x, "s": s, "e": e, "first": x[s, WRISTS], "last": x[e - 1, WRISTS],
            "v_in": edge_velocity(seg, end=False), "v_out": edge_velocity(seg, end=True)}


def synthetic_clip(T, seed):
    """Plausible (T, 76, 3) skeleton in extractor units (image heights, y down). --dry_run only."""
    rng = np.random.default_rng(seed)
    T = max(int(T), 1)
    t = np.linspace(0.0, 1.0, T)[:, None]
    pose = np.zeros((T, len(_P), 3))
    for name, xy in {"nose": (0, -0.42), "left_ear": (0.06, -0.44), "right_ear": (-0.06, -0.44),
                     "left_shoulder": (0.17, -0.25), "right_shoulder": (-0.17, -0.25),
                     "left_hip": (0.12, 0.25), "right_hip": (-0.12, 0.25)}.items():
        pose[:, _P[name], :2] = xy
    for side in ("left", "right"):
        a, b = rng.uniform([-0.3, -0.35, -0.1], [0.3, 0.1, 0.1], (2, 3))    # start / end wrist position
        wrist = (a + (b - a) * (3 * t ** 2 - 2 * t ** 3)
                 + 0.02 * np.sin(2 * np.pi * rng.uniform(1, 3) * t + rng.uniform(0, 6)))
        pose[:, _P[f"{side}_wrist"]] = wrist
        pose[:, _P[f"{side}_elbow"]] = 0.5 * (wrist + pose[:, _P[f"{side}_shoulder"]]) + (0, 0.08, 0)
    pose += rng.normal(0, 1e-3, pose.shape)
    hand = rng.normal(0, 0.03, (2, 21, 3))
    hand[:, 0] = 0.0                                                     # landmark 0 == body wrist
    face = pose[:, [_P["nose"]]] + rng.normal(0, 0.02, (SLICES["face"][1] - SLICES["face"][0], 3))
    arr = np.concatenate([pose, pose[:, [L_WR]] + hand[0], pose[:, [R_WR]] + hand[1], face], axis=1)
    return (arr * rng.uniform(0.85, 1.15) + np.array([0.9, 0.55, 0.0]) + rng.normal(0, 0.03, 3)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Leak-free clip inventory
# --------------------------------------------------------------------------- #
class ClipBank:
    """Only split=="train" clips of data/raw_gloss_to_poses.json, indexed by clean lemma.
    Arrays are loaded lazily, canonicalized and cached by pose_path."""

    def __init__(self, base, cfg, manifest=None, synthetic_missing=False):
        self.base, self.cfg, self.synthetic_missing = Path(base), cfg, synthetic_missing
        data = self.base / "data"
        if manifest is None:
            manifest = load_json(data / "raw_gloss_to_poses.json")
        self.clean_to_raw = load_json(data / "clean_to_raw_map.json")
        raw_to_clean = load_json(data / "raw_to_clean_map.json")
        by_lemma, bad_fps = defaultdict(list), Counter()
        for raw, clips in manifest.items():
            lemma = raw_to_clean.get(raw)
            for c in clips:
                if abs(float(c["fps"]) - cfg.fps) > 1e-3:
                    bad_fps[c["fps"]] += 1
                if c["split"] == "train" and lemma is not None:   # never val / test / unassigned clips
                    by_lemma[lemma].append({**c, "raw_gloss": raw, "lemma": lemma,
                                            "signer": signer_of(c["source_eaf"])})
        assert not bad_fps, f"clips with fps != {cfg.fps}: {dict(bad_fps)} (resampling is not implemented)"
        self.by_lemma, self.good_signers, self.any_signers = {}, {}, {}
        self.signer_clips = Counter()
        self.avoided_variants = {}
        for lemma, clips in by_lemma.items():
            med = float(np.median([c["num_frames"] for c in clips]))
            avoid = dispreferred_variants({c["raw_gloss"] for c in clips}, lemma)
            if avoid:
                self.avoided_variants[lemma] = sorted(avoid)
            for c in clips:
                c["preferred"] = c["raw_gloss"] not in avoid
                # good = preferred variant + quality (so the cascade looks for a neutral form in other
                # signers' clips before accepting the anchor signer's location-marked / fingerspelled one)
                c["good"] = (c["preferred"] and c["tier"] == TIER_ACTIVE and c["num_frames"] >= 2
                             and 0.5 * med <= c["num_frames"] <= 2.0 * med
                             and c.get("valid_frac", {}).get("right_hand", 1.0) >= 0.5)
                self.signer_clips[c["signer"]] += 1
            self.by_lemma[lemma] = sorted(clips, key=lambda c: c["pose_path"])   # deterministic order
            self.good_signers[lemma] = {c["signer"] for c in clips if c["good"]}
            self.any_signers[lemma] = {c["signer"] for c in clips}
        self._cache, self.n_loaded, self.n_synthetic = {}, 0, 0
        n_clips = sum(map(len, self.by_lemma.values()))
        n_good = sum(c["good"] for cs in self.by_lemma.values() for c in cs)
        print(f"ClipBank: {n_clips} train clips ({n_good} pass the quality/variant filter) for {len(self.by_lemma)} "
              f"clean lemmas, {len(self.signer_clips)} signers; {len(self.avoided_variants)} lemmas avoid "
              f"location-marked / fingerspelled variants")

    def features(self, clip):
        """Cached canonical features of a clip (None if its skeleton is degenerate)."""
        key = clip["pose_path"]
        if key not in self._cache:
            path = self.base / key
            if path.exists():
                arr = np.load(path)
            elif self.synthetic_missing:
                arr = synthetic_clip(clip["num_frames"], zlib.crc32(key.encode()))
                self.n_synthetic += 1
            else:
                raise FileNotFoundError(path)
            assert arr.ndim == 3 and arr.shape[1:] == (N_KP, 3), (key, arr.shape)
            try:
                self._cache[key] = clip_features(canonicalize(arr), self.cfg)
            except ValueError as err:
                print(f"WARNING: skipping clip {key}: {err}")
                self._cache[key] = None
            self.n_loaded += 1
        return self._cache[key]


# --------------------------------------------------------------------------- #
# Clip selection (signer-anchored)
# --------------------------------------------------------------------------- #
def resolve_tokens(tokens, bank):
    """Gloss tokens -> (lemmas, oov). A token is in-vocabulary if it, or its standardize_gloss() form, is a
    clean lemma with at least one train clip. Consecutive duplicate lemmas are collapsed (as in the dataset)."""
    lemmas, oov = [], []
    for tok in tokens:
        lemma = tok if tok in bank.clean_to_raw else _cg.standardize_gloss(tok)
        if lemma not in bank.clean_to_raw:
            oov.append((tok, "unknown_lemma"))
        elif lemma not in bank.by_lemma:
            oov.append((tok, "no_train_clip"))
        elif not lemmas or lemmas[-1] != lemma:
            lemmas.append(lemma)
    return lemmas, oov


def choose_anchor(lemmas, bank, rng=None):
    """Signer whose train clips cover most lemmas of the sentence (good clips first, then any clip). Ties ->
    the signer with more train clips, or uniform among the tied signers when rng is given."""
    good, anyc = Counter(), Counter()
    for lemma in set(lemmas):
        good.update(bank.good_signers[lemma])
        anyc.update(bank.any_signers[lemma])
    if not anyc:
        return None
    score = {s: (good[s], anyc[s]) for s in anyc}
    best = max(score.values())
    tied = sorted(s for s in score if score[s] == best)
    if rng is not None:
        return tied[int(rng.integers(len(tied)))]
    return max(tied, key=lambda s: (bank.signer_clips[s], s))


def candidate_pool(lemma, anchor, bank):
    """First non-empty pool of the cascade good+anchor -> good -> anchor -> any (always train-only)."""
    clips = bank.by_lemma[lemma]
    tests = (lambda c: c["good"] and c["signer"] == anchor, lambda c: c["good"],
             lambda c: c["signer"] == anchor, lambda c: True)
    for level, test in zip(LEVELS, tests):
        pool = [c for c in clips if test(c)]
        if pool:
            return level, pool
    raise AssertionError(f"lemma {lemma!r} has no train clips")   # unreachable: by_lemma keys have clips


def select_clips(tokens, bank, rng=None, top_k=3, anchor=None):
    """Signer-anchored, leak-free clip selection (one plan shared by all render modes).

    Per in-vocabulary lemma: candidate pool (cascade above; "good" includes the variant preference of
    dispreferred_variants) -> raw variant = the pool's most frequent preferred raw gloss, i.e. the anchor
    signer's usual neutral form (rng: sampled in proportion to clip count) -> clip: the first
    gloss takes the length closest to the variant median; later glosses take the smallest mean L/R wrist
    distance between the previous clip's last kept frame and the candidate's first kept frame
    (rng: uniform among the top_k best).
    """
    lemmas, oov = resolve_tokens(tokens, bank)
    anchor = anchor or choose_anchor(lemmas, bank, rng)
    picks, feats, prev = [], [], None
    for lemma in lemmas:
        level, pool = candidate_pool(lemma, anchor, bank)
        counts = (Counter(c["raw_gloss"] for c in pool if c["preferred"])
                  or Counter(c["raw_gloss"] for c in pool))
        if rng is None:
            raw = min(counts, key=lambda r: (-counts[r], r))
        else:
            names = sorted(counts)
            p = np.array([counts[r] for r in names], dtype=float)
            raw = names[int(rng.choice(len(names), p=p / p.sum()))]
        cands = [(c, bank.features(c)) for c in pool if c["raw_gloss"] == raw]
        cands = [(c, f) for c, f in cands if f is not None]
        if not cands:
            oov.append((lemma, "degenerate_clips"))
            continue
        n = np.array([c["num_frames"] for c, _ in cands], dtype=float)
        dur_dev = np.abs(n - np.median(n))
        if prev is None:
            order = np.argsort(dur_dev, kind="stable")
        else:
            first = np.stack([f["first"] for _, f in cands])                    # (N, 2, 3)
            dist = np.linalg.norm(first - prev["last"], axis=-1).mean(-1)      # (N,)
            order = np.lexsort((dur_dev, dist))                                  # by distance, then length
        j = int(order[0] if rng is None else order[int(rng.integers(min(top_k, len(order))))])
        c, f = cands[j]
        assert c["split"] == "train", f"leak: selected a {c['split']!r} clip ({c['pose_path']})"
        picks.append({"lemma": lemma, "raw_gloss": raw, "signer": c["signer"], "level": level,
                      "pose_path": c["pose_path"], "num_frames": int(c["num_frames"]), "trim": [f["s"], f["e"]]})
        feats.append(f)
        prev = f
    n_tok = len(tokens)
    return {"glosses": list(tokens), "lemmas": [p["lemma"] for p in picks], "oov": oov,
            "coverage": (n_tok - len(oov)) / n_tok if n_tok else 0.0,
            "anchor_signer": anchor, "clips": picks, "_feats": feats}


def public(plan):
    """JSON-safe view of a selection plan (drops the cached arrays)."""
    return {k: v for k, v in plan.items() if not k.startswith("_")}


# --------------------------------------------------------------------------- #
# Rendering: raw / interp / interp_butterworth
# --------------------------------------------------------------------------- #
def make_bridge(a, b, va, vb, K, kind):
    """K transition frames strictly between pose a (last kept frame of clip i) and pose b (first kept frame of
    clip i+1). cubic: Hermite spline whose end tangents are the per-joint exit / entry velocities (C1 joins)."""
    s = (np.arange(1, K + 1, dtype=np.float64) / (K + 1))[:, None, None]
    if kind == "linear":
        return (1 - s) * a + s * b
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    return h00 * a + h10 * (K + 1) * va + h01 * b + h11 * (K + 1) * vb


def bridge_length(fa, fb, cfg):
    """K = gap / speed: the mean L/R wrist gap covered at the mean exit / entry wrist speed, clipped to
    [min_bridge, max_bridge] (a simplification of Walsh et al.'s velocity-bounded U_stitch)."""
    gap = float(np.linalg.norm(fb["first"] - fa["last"], axis=-1).mean())
    speed = 0.5 * float(np.linalg.norm(fa["v_out"][WRISTS], axis=-1).mean()
                        + np.linalg.norm(fb["v_in"][WRISTS], axis=-1).mean())
    k = round(gap / speed) if speed > 1e-6 else cfg.max_bridge
    return int(min(max(k, cfg.min_bridge), cfg.max_bridge))


def butterworth(x, cfg):
    """Zero-phase low-pass Butterworth (scipy butter + sosfiltfilt) along time, per joint coordinate."""
    from scipy.signal import butter, sosfiltfilt
    assert 0 < cfg.cutoff_hz < cfg.fps / 2, f"cutoff {cfg.cutoff_hz} Hz must be below Nyquist ({cfg.fps / 2} Hz)"
    T = len(x)
    if T < 4:
        return x
    sos = butter(cfg.order, cfg.cutoff_hz, btype="low", fs=cfg.fps, output="sos")
    padlen = min(3 * (2 * len(sos) + 1), T - 2)            # scipy default, shortened for short sequences
    y = sosfiltfilt(sos, x.reshape(T, -1).astype(np.float64), axis=0, padlen=padlen)
    return y.reshape(x.shape).astype(np.float32)


def render(plan, mode, cfg):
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


# --------------------------------------------------------------------------- #
# T2G (M2M100) + public API
# --------------------------------------------------------------------------- #
def resolve_t2g_checkpoint(base):
    """Best M2M100 T2G checkpoint: models/m2m_t2g itself if it holds a saved model, else the
    best_model_checkpoint of trainer_state.json in the latest checkpoint-*, else the latest checkpoint."""
    root = Path(base) / "models" / "m2m_t2g"
    if (root / "config.json").exists():
        return root, None

    def step(p):
        tail = p.name.rsplit("-", 1)[-1]
        return int(tail) if tail.isdigit() else -1

    ckpts = sorted(root.glob("checkpoint-*"), key=step)
    if not ckpts:
        sys.exit(f"No M2M100 T2G checkpoint under {root}; pass --t2g_ckpt.")
    state_file = ckpts[-1] / "trainer_state.json"
    if state_file.exists():
        state = load_json(state_file)
        best = state.get("best_model_checkpoint")
        if best:
            for cand in (Path(best), root / Path(best).name):
                if (cand / "config.json").exists():
                    return cand, state.get("best_metric")
    print(f"WARNING: no usable best_model_checkpoint in {state_file}; using the latest {ckpts[-1]}")
    return ckpts[-1], None


def to_gloss_tokens(decoded):
    """Decoded T2G string -> uppercase clean gloss tokens, consecutive duplicates collapsed."""
    toks = decoded.upper().split()
    return [t for k, t in enumerate(toks) if k == 0 or t != toks[k - 1]]


class T2G:
    """Catalan text -> clean LSC glosses with the fine-tuned M2M100 of 4_m2m_training.py
    (src_lang 'ca', forced BOS '__lsc__', lowercased targets -> uppercased by to_gloss_tokens)."""

    def __init__(self, ckpt, device=None, num_beams=5, batch_size=16, max_new_tokens=128):
        import torch
        from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
        self.torch, self.ckpt = torch, str(ckpt)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = M2M100Tokenizer.from_pretrained(ckpt)
        self.tok.src_lang = "ca"
        self.lsc_id = self.tok.convert_tokens_to_ids("__lsc__")
        assert self.lsc_id is not None and self.lsc_id != self.tok.unk_token_id, \
            f"{ckpt}: tokenizer has no '__lsc__' token (not the M2M100 T2G checkpoint?)"
        self.model = M2M100ForConditionalGeneration.from_pretrained(ckpt).to(self.device).eval()
        self.model.generation_config.forced_bos_token_id = self.lsc_id
        self.num_beams, self.batch_size, self.max_new_tokens = num_beams, batch_size, max_new_tokens
        print(f"T2G: {self.ckpt} on {self.device} (num_beams={num_beams})")

    def translate(self, texts):
        """Raw decoded (lowercase) gloss strings."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=128).to(self.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, forced_bos_token_id=self.lsc_id, num_beams=self.num_beams,
                                          max_new_tokens=self.max_new_tokens)
            out += [s.strip() for s in self.tok.batch_decode(gen, skip_special_tokens=True)]
        return out

    def __call__(self, texts):
        return [to_gloss_tokens(s) for s in self.translate(texts)]


def stitch_glosses(tokens, bank, mode="interp_butterworth", cfg=None, rng=None, top_k=3, anchor=None):
    """Clean gloss tokens -> stitched canonical sequence + selection metadata (select_clips + render)."""
    plan = select_clips(tokens, bank, rng=rng, top_k=top_k, anchor=anchor)
    poses, labels = render(plan, mode, cfg or bank.cfg)
    return {**public(plan), "mode": mode, "poses": poses, "frame_labels": labels}


class StitchContext:
    """Lazily built, cached T2G model + clip bank for repeated stitch_catalan_sentence() calls."""

    def __init__(self, base_dir=BASE_DIR, t2g_ckpt=None, cfg=None, device=None, num_beams=5, batch_size=16):
        self.base, self.cfg = Path(base_dir), cfg or StitchConfig()
        self.t2g_ckpt, self.device, self.num_beams, self.batch_size = t2g_ckpt, device, num_beams, batch_size
        self._bank = self._t2g = None

    @property
    def bank(self):
        if self._bank is None:
            self._bank = ClipBank(self.base, self.cfg)
        return self._bank

    @property
    def t2g(self):
        if self._t2g is None:
            ckpt = self.t2g_ckpt or resolve_t2g_checkpoint(self.base)[0]
            self._t2g = T2G(ckpt, device=self.device, num_beams=self.num_beams, batch_size=self.batch_size)
        return self._t2g


_DEFAULT_CTX = None


def stitch_catalan_sentence(ca_text, mode="interp_butterworth", ctx=None, rng=None):
    """End-to-end: Catalan sentence -> T2G glosses -> stitched canonical (T, 76, 3) float32 pose sequence.

    Returns a dict with: ca, glosses (predicted, uppercase), lemmas (stitched, in order),
    oov [(token, reason)], coverage, anchor_signer, clips (lemma / raw_gloss / signer / pose_path / trim of
    each stitched sign), mode, poses (T, 76, 3) and frame_labels (T,) (clip index, -1 = transition frame).
    Pass rng=np.random.default_rng(seed) for stochastic variants (synthetic data augmentation).
    """
    global _DEFAULT_CTX
    if ctx is None:
        _DEFAULT_CTX = _DEFAULT_CTX or StitchContext()
        ctx = _DEFAULT_CTX
    glosses = ctx.t2g([ca_text])[0]
    return {"ca": ca_text, **stitch_glosses(glosses, ctx.bank, mode=mode, cfg=ctx.cfg, rng=rng)}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def window_jerk(x, fps):
    """Jerk magnitude per 4-frame window t..t+3: mean over joints of ||Δ³x|| * fps³ -> (T-3,)."""
    if len(x) < 4:
        return np.zeros(0)
    x = x.astype(np.float64)
    d3 = x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]
    return np.linalg.norm(d3, axis=-1).mean(-1) * fps ** 3


def jerk_split(x, labels, fps):
    """(boundary, interior) window jerks. Boundary: the window touches a transition frame (-1) or spans two
    clips; interior: all 4 frames inside one clip. Windows touching an ignored frame (-2) are dropped."""
    j = window_jerk(x, fps)
    if not len(j):
        return j, j
    L = np.lib.stride_tricks.sliding_window_view(np.asarray(labels), 4)
    keep = ~(L == -2).any(1)
    interior = (L == L[:, :1]).all(1) & (L[:, 0] >= 0)
    return j[keep & ~interior], j[keep & interior]


def dtw_mje(a, b):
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


def index_val_clips(manifest):
    """source_eaf -> active-tier val annotations (only for the real-signing jerk reference; never stitched)."""
    out = defaultdict(list)
    for raw, clips in manifest.items():
        for c in clips:
            if c["split"] == "val" and c["tier"] == TIER_ACTIVE:
                out[c["source_eaf"]].append({**c, "raw_gloss": raw})
    return out


def gt_labels(row, val_clips, T, fps):
    """Per-frame labels of a GT sentence from its active-tier annotations: annotation index inside a gloss,
    -1 in gaps between glosses, -2 before the first / after the last gloss. Returns (labels, gloss names)."""
    def frame(ms):
        return int(round(ms * fps / 1000.0))      # same frame rule as 7_extract_3d_poses.py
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


def text_scores(hyps, refs):
    """Corpus BLEU / chrF of decoded T2G strings vs. reference glosses, both lowercased (as in training)."""
    try:
        import sacrebleu
    except ImportError:
        return {"bleu": None, "chrf": None, "note": "sacrebleu not installed"}
    h, r = [s.lower() for s in hyps], [[s.lower() for s in refs]]
    return {"bleu": round(sacrebleu.corpus_bleu(h, r).score, 2), "chrf": round(sacrebleu.corpus_chrf(h, r).score, 2)}


def new_acc():
    return {"b_sum": 0.0, "b_n": 0, "i_sum": 0.0, "i_n": 0, "ratio": [], "dtw": [], "dur": [], "T": [], "n_empty": 0}


def add_jerk(acc, b, i):
    acc["b_sum"] += float(b.sum())
    acc["b_n"] += len(b)
    acc["i_sum"] += float(i.sum())
    acc["i_n"] += len(i)
    if len(b) and len(i) and i.mean() > 0:
        acc["ratio"].append(float(b.mean() / i.mean()))


def _rnd(v, nd=4):
    return None if v is None else round(float(v), nd)


def jerk_summary(acc):
    b = acc["b_sum"] / acc["b_n"] if acc["b_n"] else None
    i = acc["i_sum"] / acc["i_n"] if acc["i_n"] else None
    return {"boundary_jerk_ratio": _rnd(b / i) if b is not None and i else None,
            "boundary_jerk_ratio_median_sentence": _rnd(np.median(acc["ratio"])) if acc["ratio"] else None,
            "boundary_jerk": _rnd(b, 2), "interior_jerk": _rnd(i, 2),
            "n_boundary_windows": acc["b_n"], "n_interior_windows": acc["i_n"]}


def mode_summary(acc, raw):
    """raw: jerk_summary() of the raw mode of the same gloss source (reference of the *_vs_raw ratios).
    The Butterworth filter also denoises clip interiors, so compare boundary_jerk_vs_raw across modes and
    read interior_jerk_vs_raw as articulation damping."""
    out = jerk_summary(acc)
    for key in ("boundary_jerk", "interior_jerk"):
        out[f"{key}_vs_raw"] = _rnd(out[key] / raw[key]) if out[key] and raw[key] else None
    for key, name in (("dtw", "dtw_mje"), ("dur", "duration_ratio")):
        out[f"{name}_mean"] = _rnd(np.mean(acc[key])) if acc[key] else None
        out[f"{name}_median"] = _rnd(np.median(acc[key])) if acc[key] else None
    out["frames_mean"] = _rnd(np.mean(acc["T"]), 1) if acc["T"] else None
    out["n_sentences"], out["n_empty"] = len(acc["dtw"]), acc["n_empty"]
    return out


def coverage_summary(plans):
    covs = [p["coverage"] for p in plans]
    n_tok = sum(len(p["glosses"]) for p in plans)
    n_oov = sum(len(p["oov"]) for p in plans)
    top = Counter((t, why) for p in plans for t, why in p["oov"]).most_common(20)
    return {"token_coverage": _rnd((n_tok - n_oov) / max(n_tok, 1)),
            "sentence_coverage_mean": _rnd(np.mean(covs)) if covs else None,
            "n_sentences": len(plans), "n_full": sum(c == 1.0 for c in covs),
            "n_ge_0.90": sum(c >= 0.9 for c in covs), "n_ge_0.85": sum(c >= 0.85 for c in covs),
            "n_tokens": n_tok, "glosses_per_sentence": _rnd(n_tok / max(len(plans), 1), 2),
            "oov_by_reason": dict(Counter(why for p in plans for _, why in p["oov"])),
            "top_oov": [[t, why, k] for (t, why), k in top]}


def selection_summary(plans):
    picks = [(p["anchor_signer"], c) for p in plans for c in p["clips"]]
    return {"anchor_signers": dict(Counter(p["anchor_signer"] for p in plans if p["anchor_signer"]).most_common()),
            "pool_levels": {lv: sum(c["level"] == lv for _, c in picks) for lv in LEVELS},
            "frac_clips_from_anchor": _rnd(sum(c["signer"] == a for a, c in picks) / max(len(picks), 1)),
            "n_clips": len(picks)}


# --------------------------------------------------------------------------- #
# Visual sanity check
# --------------------------------------------------------------------------- #
_EDGES = None


def _skeleton_edges():
    """Edges + RGB colors of utils/visualize_3d_coords.py (pose green, L hand blue, R hand red, face yellow)."""
    global _EDGES
    if _EDGES is None:
        viz = _load_module("viz3d", REPO / "utils" / "visualize_3d_coords.py")
        _EDGES = (np.array([(a, b) for a, b, _ in viz.EDGES]),
                  [(c[2] / 255, c[1] / 255, c[0] / 255) for _, _, c in viz.EDGES])   # BGR -> RGB
    return _EDGES


def render_gif(path, panels, title, fps_out=12):
    """Side-by-side front projections (x, y) -> animated GIF + PNG of the middle frame.
    panels: list of (name, poses (T, 76, 3), labels (T,), gloss name per label index)."""
    import matplotlib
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


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def check_val_rows(rows, metas):
    """Split invariant: every val GT row is a validation sentence of the deterministic 80/10/10 split
    (train_test_split(random_state=42), as in 4_m2m_training.py) with identical file / text / glosses."""
    _, val_idx, _ = _ex.split_indices(len(metas))
    val_idx = set(val_idx)
    if len(val_idx) != 279:
        print(f"WARNING: expected 279 validation sentences, got {len(val_idx)}")
    for r in rows:
        i = r["sentence_idx"]
        assert i in val_idx, f"val_gt row {i} is not a validation sentence"
        m = metas[i]
        assert (m["file"], m["ca"], m["lsc"]) == (r["file"], r["ca"], r["lsc"]), f"val_gt row {i} != t2g line {i}"
    print(f"Split check OK: {len(rows)} val GT rows belong to the {len(val_idx)} validation sentences.")


def load_pose(path, num_frames, synthetic):
    if path.exists():
        arr = np.load(path)
    elif synthetic:
        arr = synthetic_clip(num_frames, zlib.crc32(path.name.encode()))
    else:
        raise FileNotFoundError(path)
    assert arr.ndim == 3 and arr.shape[1:] == (N_KP, 3) and np.isfinite(arr).all(), (path, arr.shape)
    return arr


def self_tests(cfg):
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


def evaluate(args):
    cfg = StitchConfig(alpha_crop=args.alpha_crop, bridge=args.bridge, min_bridge=args.min_bridge,
                       max_bridge=args.max_bridge, cutoff_hz=args.cutoff_hz)
    assert 1 <= cfg.min_bridge <= cfg.max_bridge, "need 1 <= --min_bridge <= --max_bridge"
    assert 0 < cfg.cutoff_hz < cfg.fps / 2, f"--cutoff_hz must be below Nyquist ({cfg.fps / 2} Hz)"
    base = Path(args.base_dir)
    data, logs = base / "data", base / "logs"
    t_start = time.time()
    print(f"Config: {asdict(cfg)}")
    if args.dry_run:
        print("DRY RUN: no T2G model; missing .npy files are replaced by synthetic skeletons.")
        self_tests(cfg)

    metas = _ex.load_t2g(data / "t2g_dataset.jsonl")
    rows_all = load_json(data / "val_gt_poses.json")
    check_val_rows(rows_all, metas)
    manifest = load_json(data / "raw_gloss_to_poses.json")
    bank = ClipBank(base, cfg, manifest, synthetic_missing=args.dry_run)
    val_clips = index_val_clips(manifest)
    del manifest

    # Oracle (GT gloss) coverage on all val sentences: needs no pose arrays.
    oracle_all = []
    for r in rows_all:
        toks = r["lsc"].split()
        _, oov = resolve_tokens(toks, bank)
        oracle_all.append({"glosses": toks, "oov": oov, "coverage": (len(toks) - len(oov)) / max(len(toks), 1)})
    oracle_cov_all = coverage_summary(oracle_all)
    print(f"Oracle coverage on all {len(rows_all)} val sentences (train clips only): "
          f"{oracle_cov_all['token_coverage']:.3f} of tokens, {oracle_cov_all['n_full']} sentences fully covered")

    max_samples = args.max_samples or (5 if args.dry_run else None)
    rows = rows_all[:max_samples] if max_samples else rows_all
    sources = ["oracle", "t2g"] if args.sources == "both" else [args.sources]
    glosses = {"oracle": [r["lsc"].split() for r in rows]}
    t2g_info = None
    if "t2g" in sources:
        if args.dry_run:
            decoded = [" ".join(g[:-1] + ["DRYRUN-OOV"]).lower() for g in glosses["oracle"]]
            t2g_info = {"checkpoint": "dry_run (simulated: oracle glosses minus the last + 1 OOV token)"}
        else:
            ckpt, best = (Path(args.t2g_ckpt), None) if args.t2g_ckpt else resolve_t2g_checkpoint(base)
            model = T2G(ckpt, num_beams=args.num_beams, batch_size=args.batch_size)
            t0 = time.time()
            decoded = model.translate([r["ca"] for r in rows])
            t2g_info = {"checkpoint": str(ckpt), "best_metric_in_trainer_state": best,
                        "num_beams": args.num_beams, "seconds": round(time.time() - t0, 1)}
            del model
        glosses["t2g"] = [to_gloss_tokens(s) for s in decoded]
        t2g_info.update(text_scores(decoded, [r["lsc"] for r in rows]))
        print(f"T2G on {len(rows)} val sentences: {t2g_info} (training log: best val BLEU 15.83)")

    # Visual examples: fully covered sentences with >= 3 glosses first (fixed seed).
    vis_src = sources[0]
    n_vis = min(1 if args.dry_run else args.n_visuals, len(rows))
    full = [k for k in range(len(rows)) if oracle_all[k]["coverage"] == 1.0 and len(glosses["oracle"][k]) >= 3]
    rest = [k for k in range(len(rows)) if k not in set(full) and oracle_all[k]["coverage"] > 0]
    rng_vis = np.random.default_rng(0)
    vis_idx = {int(k) for k in (list(rng_vis.permutation(full)) + list(rng_vis.permutation(rest)))[:max(n_vis, 0)]}

    acc = {s: {m: new_acc() for m in MODES} for s in sources}
    real = new_acc()
    real_all = []
    plans = {s: [] for s in sources}
    per_sentence, visuals = [], {}
    print(f"Stitching {len(rows)} val sentences x {sources} x {list(MODES)} ...")
    for k, row in enumerate(rows):
        gt = canonicalize(load_pose(base / row["pose_path"], row["num_frames"], args.dry_run))
        gt_m = gt[:, MANUAL]
        lab_gt, names_gt = gt_labels(row, val_clips, len(gt), cfg.fps)
        add_jerk(real, *jerk_split(gt_m, lab_gt, cfg.fps))
        real_all.append(window_jerk(gt_m, cfg.fps))
        rec = {"sentence_idx": row["sentence_idx"], "ca": row["ca"], "lsc": row["lsc"], "frames_gt": len(gt)}
        if k in vis_idx:
            visuals[k] = {"gt": (gt, lab_gt, names_gt)}
        for src in sources:
            plan = select_clips(glosses[src][k], bank)
            plans[src].append(public(plan))
            srec = {"glosses": " ".join(plan["glosses"]), "coverage": _rnd(plan["coverage"]),
                    "oov": plan["oov"], "anchor_signer": plan["anchor_signer"],
                    "clips": [f"{c['raw_gloss']}@{c['signer']}:{Path(c['pose_path']).stem}" for c in plan["clips"]],
                    "modes": {}}
            for mode in MODES:
                poses, labels = render(plan, mode, cfg)
                a = acc[src][mode]
                if not len(poses):
                    a["n_empty"] += 1
                    continue
                x = poses[:, MANUAL]
                b, i = jerk_split(x, labels, cfg.fps)
                add_jerk(a, b, i)
                d = dtw_mje(x, gt_m)
                a["dtw"].append(d)
                a["dur"].append(len(poses) / len(gt))
                a["T"].append(len(poses))
                srec["modes"][mode] = {
                    "frames": len(poses), "duration_ratio": _rnd(len(poses) / len(gt), 3), "dtw_mje": _rnd(d),
                    "boundary_jerk_ratio": _rnd(b.mean() / i.mean(), 3) if len(b) and len(i) and i.mean() > 0 else None}
                if k in vis_idx and src == vis_src:
                    visuals[k][mode] = (poses, labels, [c["raw_gloss"] for c in plan["clips"]])
            rec[src] = srec
        per_sentence.append(rec)
        if (k + 1) % 25 == 0 or k + 1 == len(rows):
            print(f"  {k + 1}/{len(rows)} sentences ({time.time() - t_start:.0f}s, {bank.n_loaded} clips loaded)",
                  flush=True)

    results = {}
    for src in sources:
        raw_jerk = jerk_summary(acc[src]["raw"])
        results[src] = {"coverage": coverage_summary(plans[src]), "selection": selection_summary(plans[src]),
                        "modes": {m: mode_summary(acc[src][m], raw_jerk) for m in MODES}}
    real_windows = np.concatenate(real_all) if real_all else np.zeros(0)
    real_ref = {**jerk_summary(real), "mean_jerk_all_windows": _rnd(real_windows.mean(), 2) if len(real_windows) else None,
                "n_sentences": len(rows),
                "note": "same joints/windows as the stitched metrics; boundaries = gaps between the active-tier "
                        "annotations of each val sentence; lead-in/out frames ignored"}

    # ---------------- visuals ----------------
    n_written = 0
    if visuals:
        out_dir = logs / "stitch_visuals"
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, v in sorted(visuals.items()):
            if not all(key in v for key in ("gt", "raw", "interp_butterworth")):
                continue
            row = rows[k]
            gif = out_dir / f"{'dry_run_' if args.dry_run else ''}val_{row['sentence_idx']:04d}.gif"
            render_gif(gif, [("real GT", *v["gt"]), (f"{vis_src} raw", *v["raw"]),
                                (f"{vis_src} interp_butterworth", *v["interp_butterworth"])],
                        title=f"[val {row['sentence_idx']}] {row['ca'][:90]}\nGT: {row['lsc'][:110]}")
            n_written += 1
            print(f"Wrote {gif}")

    report = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": args.dry_run,
        "config": {**asdict(cfg), "sources": sources, "n_val_sentences": len(rows), "max_samples": max_samples,
                   "metric_joints": "pose + both hands (53 of 76 keypoints; face excluded)",
                   "units": "canonical shoulder widths; jerk in shoulder widths / s^3",
                   "selection": "signer-anchored: anchor signer -> its most frequent raw variant -> clip nearest "
                                "to the previous clip's end (first gloss: median length); train split only"},
        "t2g": t2g_info,
        "oracle_coverage_all_val": oracle_cov_all,
        "real_gt_reference": real_ref,
        "results": results,
        "clips_loaded": bank.n_loaded,
        "synthetic_clip_arrays": bank.n_synthetic,
        "n_visuals": n_written,
        "runtime_s": round(time.time() - t_start, 1),
        "per_sentence": per_sentence,
    }
    out = logs / ("stitching_eval_report.dry_run.json" if args.dry_run else "stitching_eval_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(v, w=8, nd=3):
        return f"{v:{w}.{nd}f}" if v is not None else f"{'-':>{w}}"

    print(f"\n{'source':7s} {'mode':19s} {'cov':>6s} {'jerkR':>8s} {'jerkR~':>8s} {'bnd/raw':>8s} {'int/raw':>8s} "
          f"{'DTW-MJE':>8s} {'T/Treal':>8s}")
    for src in sources:
        cov = results[src]["coverage"]["token_coverage"]
        for m in MODES:
            r = results[src]["modes"][m]
            print(f"{src:7s} {m:19s} {cov:6.3f} {fmt(r['boundary_jerk_ratio'])} "
                  f"{fmt(r['boundary_jerk_ratio_median_sentence'])} {fmt(r['boundary_jerk_vs_raw'])} "
                  f"{fmt(r['interior_jerk_vs_raw'])} {fmt(r['dtw_mje_mean'])} {fmt(r['duration_ratio_mean'])}")
    print(f"{'real':7s} {'GT (annotations)':19s} {'':6s} {fmt(real_ref['boundary_jerk_ratio'])} "
          f"{fmt(real_ref['boundary_jerk_ratio_median_sentence'])}")
    print(f"\nReport written to {out} ({time.time() - t_start:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--t2g_ckpt", default=None,
                    help="Default: best checkpoint under <base_dir>/models/m2m_t2g (from trainer_state.json).")
    ap.add_argument("--sources", choices=["oracle", "t2g", "both"], default="both",
                    help="Gloss sources: GT validation glosses (oracle) and/or T2G predictions.")
    ap.add_argument("--max_samples", type=int, default=None,
                    help="Only the first N val sentences (default: all 279; 5 with --dry_run).")
    ap.add_argument("--n_visuals", type=int, default=10, help="GIFs written to logs/stitch_visuals/ (0 = none).")
    ap.add_argument("--alpha_crop", type=float, default=0.05, help="Rest-frame crop fraction (0 = no trimming).")
    ap.add_argument("--bridge", choices=["cubic", "linear"], default="cubic")
    ap.add_argument("--min_bridge", type=int, default=2)
    ap.add_argument("--max_bridge", type=int, default=8)
    ap.add_argument("--cutoff_hz", type=float, default=8.0)
    ap.add_argument("--num_beams", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true",
                    help="No T2G model; synthetic skeletons for missing .npy files; self-tests; writes "
                         "logs/stitching_eval_report.dry_run.json and one GIF.")
    evaluate(ap.parse_args())


if __name__ == "__main__":
    main()
