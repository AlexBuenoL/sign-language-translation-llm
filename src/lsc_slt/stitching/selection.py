"""Signer-anchored clip selection: clean gloss tokens -> one train clip per lemma."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from lsc_slt.glosses.normalize import standardize_gloss
from lsc_slt.stitching.config import LEVELS

if TYPE_CHECKING:
    from lsc_slt.stitching.clip_bank import ClipBank


def resolve_tokens(tokens: list[str], bank: ClipBank) -> tuple[list[str], list[tuple[str, str]]]:
    """Gloss tokens -> (lemmas, oov). A token is in-vocabulary if it, or its standardize_gloss() form, is a
    clean lemma with at least one train clip. Consecutive duplicate lemmas are collapsed (as in the dataset)."""
    lemmas, oov = [], []
    for tok in tokens:
        lemma = tok if tok in bank.clean_to_raw else standardize_gloss(tok)
        if lemma not in bank.clean_to_raw:
            oov.append((tok, "unknown_lemma"))
        elif lemma not in bank.by_lemma:
            oov.append((tok, "no_train_clip"))
        elif not lemmas or lemmas[-1] != lemma:
            lemmas.append(lemma)
    return lemmas, oov


def choose_anchor(lemmas: list[str], bank: ClipBank, rng: np.random.Generator | None = None) -> str | None:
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


def candidate_pool(lemma: str, anchor: str | None, bank: ClipBank) -> tuple[str, list[dict]]:
    """First non-empty pool of the cascade good+anchor -> good -> anchor -> any (always train-only)."""
    clips = bank.by_lemma[lemma]
    tests = (lambda c: c["good"] and c["signer"] == anchor, lambda c: c["good"],
             lambda c: c["signer"] == anchor, lambda c: True)
    for level, test in zip(LEVELS, tests):
        pool = [c for c in clips if test(c)]
        if pool:
            return level, pool
    raise AssertionError(f"lemma {lemma!r} has no train clips")   # unreachable: by_lemma keys have clips


def select_clips(tokens: list[str], bank: ClipBank, rng: np.random.Generator | None = None, top_k: int = 3,
                 anchor: str | None = None) -> dict:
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


def public(plan: dict) -> dict:
    """JSON-safe view of a selection plan (drops the cached arrays)."""
    return {k: v for k, v in plan.items() if not k.startswith("_")}
