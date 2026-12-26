"""Corpus scores from per-sentence statistics, and the paired bootstrap (Koehn 2004)."""
import numpy as np


class Scorer:
    """Corpus BLEU / chrF from per-sentence sufficient statistics (sums over a resample = the corpus score of that
    resample). Verified against sacrebleu's corpus scores on the full set; falls back to re-scoring if the
    statistics API is unavailable."""

    def __init__(self):
        from sacrebleu.metrics import BLEU, CHRF
        self.m = {"bleu": BLEU(), "chrf": CHRF()}

    def corpus(self, hyps: list[str], refs: list[str], nd: int = 4) -> dict[str, float]:
        """Corpus BLEU and chrF (sacreBLEU)."""
        return {k: round(m.corpus_score(hyps, [refs]).score, nd) for k, m in self.m.items()}

    def stats(self, hyps: list[str], refs: list[str]) -> dict[str, np.ndarray] | None:
        """Per-sentence statistics of both metrics, or None if they do not reproduce sacreBLEU's corpus scores."""
        try:
            out = {k: np.asarray(m._extract_corpus_statistics(hyps, [refs]), dtype=np.int64) for k, m in self.m.items()}
        except Exception:                                 # sacrebleu API change -> slow exact path
            return None
        full = self.corpus(hyps, refs, nd=12)
        for k, s in out.items():
            got = self.from_stats(k, s.sum(0))
            if abs(got - full[k]) > 1e-6:
                return None
        return out

    def from_stats(self, metric: str, summed: np.ndarray) -> float:
        """Corpus score of summed per-sentence statistics."""
        return self.m[metric]._compute_score_from_stats([int(x) for x in summed]).score


def align(rows_by_sys: dict[str, list[dict]], ref_rows: list[dict]) -> tuple[dict[str, list[str]], list[str]]:
    """Predictions of several systems -> hyps aligned to the reference order (sentence_idx); refs must agree."""
    order = [r["sentence_idx"] for r in ref_rows]
    refs = [r["ref"] for r in ref_rows]
    out = {}
    for name, rows in rows_by_sys.items():
        by = {r["sentence_idx"]: r for r in rows}
        missing = [i for i in order if i not in by]
        if missing:
            raise ValueError(f"{name}: {len(missing)} test sentences missing in its predictions")
        assert all(by[i]["ref"] == ref for i, ref in zip(order, refs)), f"{name}: references differ"
        out[name] = [by[i]["hyp"] for i in order]
    return out, refs


def bootstrap(scorer: Scorer, hyps_by_sys: dict[str, list[str]], refs: list[str], n_boot: int,
              seed: int = 12345) -> dict[str, dict[str, np.ndarray]]:
    """Paired bootstrap: the same n_boot resamples of sentence indices for every system ->
    {system: {metric: array(n_boot)}}."""
    rng = np.random.default_rng(seed)
    N = len(refs)
    idx = rng.integers(0, N, size=(n_boot, N))
    out = {}
    for name, hyps in hyps_by_sys.items():
        st = scorer.stats(hyps, refs)
        res = {}
        for metric in ("bleu", "chrf"):
            if st is not None:
                sums = st[metric][idx].sum(1)                     # (n_boot, n_stats)
                res[metric] = np.array([scorer.from_stats(metric, s) for s in sums])
            else:
                res[metric] = np.array([scorer.m[metric].corpus_score([hyps[i] for i in ix], [[refs[i] for i in ix]]).score
                                        for ix in idx])
        out[name] = res
    return out


def ci(a: np.ndarray) -> tuple[float, float]:
    """95% percentile interval."""
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def paired(boot: dict[str, dict[str, np.ndarray]], a: str, b: str, metric: str) -> dict:
    """A vs B: delta of the point estimates is computed by the caller; here the bootstrap CI of the delta and the
    one-sided p-value P(A <= B)."""
    d = boot[a][metric] - boot[b][metric]
    lo, hi = ci(d)
    return {"delta_ci": [round(lo, 2), round(hi, 2)], "p": round(float((d <= 0).mean()), 4)}
