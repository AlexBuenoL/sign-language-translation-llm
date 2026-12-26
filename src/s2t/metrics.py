"""Text metrics, checkpoint-selection keys and repetition / length diagnostics of decoded sentences."""
import re


def text_metrics(hyps: list[str], refs: list[str]) -> dict[str, float]:
    """sacreBLEU corpus BLEU / chrF and the percentage of exact matches."""
    import sacrebleu
    return {"bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 4),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 4),
            "exact_match": round(100.0 * sum(h == r for h, r in zip(hyps, refs)) / max(1, len(refs)), 4)}


# --select_metric -> comparison key of a val metrics dict (larger is better)
SELECT_KEYS = {"bleu": lambda m: (m["bleu"], m["chrf"], -m["loss"]),
               "chrf": lambda m: (m["chrf"], m["bleu"], -m["loss"]),
               "loss": lambda m: (-m["loss"], m["bleu"], m["chrf"])}


def _words(t):
    return re.findall(r"\w+|[^\w\s]", t.lower())


def is_looped(hyp: str, min_repeats: int = 4, max_n: int = 3) -> bool:
    """A word / punctuation n-gram (n <= max_n) repeated >= min_repeats times in a row ('sí, sí, sí, sí, ...')."""
    w = _words(hyp)
    for n in range(1, max_n + 1):
        for i in range(len(w) - min_repeats * n + 1):
            g = w[i:i + n]
            if all(w[i + k * n:i + (k + 1) * n] == g for k in range(1, min_repeats)):
                return True
    return False


def output_stats(rows: list[dict]) -> dict:
    """Repetition / length diagnostics of decoded rows: looped outputs, hypothesis / reference word-length ratio."""
    hyp_len = sum(len(r["hyp"].split()) for r in rows)
    ref_len = sum(len(r["ref"].split()) for r in rows)
    return {"looped": sum(is_looped(r["hyp"]) for r in rows), "len_ratio": round(hyp_len / max(1, ref_len), 3),
            "max_hyp_words": max((len(r["hyp"].split()) for r in rows), default=0)}
