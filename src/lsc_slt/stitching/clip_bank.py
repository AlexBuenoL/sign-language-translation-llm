"""Leak-free clip inventory: train-split gloss clips per clean lemma, with the raw-variant preference."""
from __future__ import annotations

import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from lsc_slt.poses.keypoints import N_KP
from lsc_slt.stitching.canonical import canonicalize, clip_features, synthetic_clip
from lsc_slt.stitching.config import TIER_ACTIVE, StitchConfig
from lsc_slt.utils.io import load_json

# Raw-variant preference. A clean lemma pools morphological variants, but T2G lemmas carry no location or
# spelling information, so the neutral form is the safer guess: e.g. IX -> plain pointing, not IX-oïda-1 (ear).
BODY_LOCATIONS = {"MÀ", "MANS", "BRAÇ", "BRAÇOS", "CAP", "OÏDA", "ORELLA", "PEU", "PEUS", "COS", "ULL", "ULLS",
                  "ESPATLLA", "CARA", "PANXA", "NAS", "COLZE", "COLL", "BOCA", "GENOLL", "CAMA", "CAMES",
                  "LLENGUA", "CABELL", "PLANTA", "AIXELLA", "FETGE", "DRETA", "ESQUERRA"}
_RE_FINGERSPELLED = re.compile(r"^DC[.:\-\s]|^([A-ZÇÀ-Ú]-)+[A-ZÇÀ-Ú]$")   # 'dc: M-A-R', 'A-N-N-A'


def _gloss_tokens(gloss):
    g = gloss.strip('[]"@ ').upper().replace("_", "-")
    return g, {t.strip('"') for t in re.split(r"[-\s>]+", g) if t.strip('"')}


def variant_kind(raw: str, lemma: str) -> str | None:
    """'fingerspelled', 'location' (a body-location token that is not part of the lemma itself, e.g.
    IX-oïda-1, INFLAR-5d-peu, PICOR-E-mà) or None (neutral)."""
    g, toks = _gloss_tokens(raw)
    if _RE_FINGERSPELLED.match(g):
        return "fingerspelled"
    return "location" if (toks - _gloss_tokens(lemma)[1]) & BODY_LOCATIONS else None


def dispreferred_variants(raws: set[str], lemma: str) -> set[str]:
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


def signer_of(eaf_name: str) -> str:
    """'BSC_T4_DAD_00053_CW_20250513.eaf' -> 'CW' (5th '_' field; robust to '..eaf' / ' 2.eaf' names)."""
    parts = Path(eaf_name).name.split("_")
    return parts[4] if len(parts) > 5 else "UNK"


class ClipBank:
    """Only split=="train" clips of data/raw_gloss_to_poses.json, indexed by clean lemma.
    Arrays are loaded lazily, canonicalized and cached by pose_path."""

    def __init__(self, base: str | Path, cfg: StitchConfig, manifest: dict[str, list[dict]] | None = None,
                 synthetic_missing: bool = False):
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

    def features(self, clip: dict) -> dict | None:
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
