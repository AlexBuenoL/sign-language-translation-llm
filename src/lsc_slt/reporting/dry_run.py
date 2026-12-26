"""Dry run of the thesis report on fake run directories in a temporary directory."""
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from lsc_slt.reporting.output import setup_mpl
from lsc_slt.reporting.runs import (
    BASELINE,
    CONTROL,
    FT50K,
    FULL_S1,
    FUNNELS,
    JOINT50K,
    LEGACY,
    MILESTONES,
    PRE50K,
    SCALING,
    SWEEP,
)
from lsc_slt.reporting.stats import Scorer
from lsc_slt.reporting.thesis_report import build_report

WORDS = ("et fa mal el cap la panxa des de quan tens febre has pres medicació avui respira fons on et fa "
         "torna d'aquí a una setmana necessites analítica pressió alta dorms bé menges tos").split()


def _fake_sentences(rng, n):
    return [" ".join(rng.choice(WORDS, size=int(rng.integers(3, 25)))).capitalize() + "?" for _ in range(n)]


def _fake_hyps(rng, refs, quality, loop=0):
    out = []
    for i, r in enumerate(refs):
        w = r.rstrip("?").split()
        keep = [x if rng.random() < quality else str(rng.choice(WORDS)) for x in w]
        h = " ".join(keep)
        if i < loop:
            h += " sí, sí, sí, sí, sí"
        out.append(h)
    return out


def write_fake_run(base: str | Path, name: str, rng: np.random.Generator, refs: dict[str, list[str]], quality: float,
                   scorer: Scorer, extra_cfg: dict | None = None, log: list[dict] | None = None,
                   done: dict | None = None, grid: bool = True, loop_plain: int = 3) -> None:
    """Fake models/<name>/ directory whose hypotheses keep a share `quality` of the reference words."""
    d = Path(base) / "models" / name
    d.mkdir(parents=True, exist_ok=True)
    res = {"checkpoint": str(d), "epoch": 5, "num_beams": 5}
    configs = []
    for dec, q, lp in (("base", quality, loop_plain), ("nr3", quality + 0.03, 0)):
        rec = {"name": dec}
        for split in ("val", "test"):
            hy = _fake_hyps(rng, refs[split], q, lp)
            preds = [{"sentence_idx": i + (0 if split == "val" else 1000), "ref": r, "hyp": h}
                     for i, (r, h) in enumerate(zip(refs[split], hy))]
            m = {**scorer.corpus(hy, refs[split]), "looped": lp, "len_ratio": 1.0, "n": len(hy)}
            rec[split] = m
            suffix = "" if (dec == "base" and not grid) else f"_dec-{dec}"
            (d / f"{split}_predictions_beam5{suffix}.jsonl").write_text(
                "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
            if dec == "base":
                res[split] = m
                (d / f"{split}_predictions_beam5.jsonl").write_text(
                    "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
        configs.append(rec)
    (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
    if grid:
        sel = max(configs, key=lambda c: (c["val"]["bleu"], c["val"]["chrf"]))["name"]
        (d / "decoding_grid.json").write_text(json.dumps({"selected": sel, "num_beams": 5, "configs": configs,
                                                          "loss": {"val": 2.0, "test": 2.1}}), encoding="utf-8")
    (d / "s2t_config.json").write_text(json.dumps({"init_from": None, **(extra_cfg or {})}), encoding="utf-8")
    (d / "train_composition.json").write_text(json.dumps({"real_fraction": 0.2, "n_total": 50000}), encoding="utf-8")
    log = log or [{"epoch": e, "val_bleu": 2 + e * quality, "val_chrf": 15 + e, "val_loss": 2.5 - 0.05 * e}
                  for e in range(1, 8)]
    (d / "train_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log), encoding="utf-8")
    if done:
        (d / "train_done.json").write_text(json.dumps(done), encoding="utf-8")


def dry_run(n_boot: int = 200) -> None:
    """Build the whole report on fake runs and check the val-only selection, the tables and the figures."""
    rng = np.random.default_rng(0)
    scorer = Scorer()
    tmp = Path(tempfile.mkdtemp(prefix="thesis_report_dry_"))
    try:
        refs = {"val": _fake_sentences(rng, 60), "test": _fake_sentences(rng, 60)}
        # bootstrap statistics == sacrebleu corpus scores
        hy = _fake_hyps(rng, refs["test"], 0.5)
        st = scorer.stats(hy, refs["test"])
        assert st is not None, "sacrebleu statistics API unavailable (slow fallback would be used)"
        full = scorer.corpus(hy, refs["test"], nd=12)
        assert all(abs(scorer.from_stats(k, st[k].sum(0)) - full[k]) < 1e-6 for k in full)
        qual = {BASELINE: 0.30, CONTROL: 0.33, JOINT50K: 0.45, PRE50K: 0.20, FULL_S1: 0.25,
                FT50K: 0.48, FT50K + "_seed43": 0.47, FT50K + "_seed44": 0.49}
        qual.update({n: 0.3 + 0.03 * k ** 0.3 for k, n in SWEEP.items()})
        for n, q in qual.items():
            write_fake_run(tmp, n, rng, refs, q, scorer)
        sizes = [50000, 100000, 200000, 400000, 834000]
        for (lab, n, s1n, s2n), size, q in zip(SCALING, sizes, (0.48, 0.5, 0.52, 0.53, 0.55)):
            log = [{"epoch": 1 + s // size, "samples": s, "val_chrf": 15 + 3 * math.log(s / 5e4 + 1) * q,
                    "val_bleu": 1.5, "val_loss": 2.6 - 0.1 * math.log(s / 5e4 + 1) + (0.05 * s / size if size < 2e5 else 0),
                    "train_loss": 1.0, **({"milestones": [f"samples_{s}"]} if s1n == FULL_S1 and s in
                                          (100000, 200000, 400000, 800000, 1600000) else {})}
                   for s in range(50000, 2000001, 50000)]
            best = max(log, key=lambda r: r["val_chrf"])
            write_fake_run(tmp, s1n, rng, refs, 0.2 + q / 10, scorer, log=log,
                           done={"best_at": {"samples": best["samples"], "val": {"chrf": best["val_chrf"],
                                                                               "loss": best["val_loss"]}},
                                 "train_hours": size / 3e4, "stop_reason": "early stopping"})
            write_fake_run(tmp, s2n, rng, refs, q, scorer, extra_cfg={"init_from": f"models/{s1n}"})
        for (ms, s2n), q in zip(MILESTONES[:5], (0.45, 0.5, 0.52, 0.56, 0.6)):
            write_fake_run(tmp, s2n, rng, refs, q, scorer, extra_cfg={"init_from": f"models/{FULL_S1}/milestones/{ms}"})
        write_fake_run(tmp, LEGACY, rng, refs, 0.48, scorer)
        (tmp / "data").mkdir()
        (tmp / FUNNELS[0]).write_text(json.dumps({"text": {"input": 1911198, "text_filtered": 1861046},
                                                  "gates": {"t2g_processed": 1861046, "drop_coverage_lt_0.85": 1e6},
                                                  "kept": {"n": 834000, "coverage_mean": 0.95, "frames_mean": 116.0}}),
                                      encoding="utf-8")
        rep = build_report(tmp, tmp / "reports/thesis", n_boot=n_boot)
        # selection uses val only: the candidate with the best val BLEU
        best = max((c for c in rep["candidates"]), key=lambda c: (c["val_bleu"], c["val_chrf"]))
        assert rep["final"] == best["run"], (rep["final"], best)
        out = tmp / "reports/thesis"
        for t in ("main_results", "data_scaling", "stage1_length", "upsample_sweep", "decoding", "length_buckets",
                  "significance", "qualitative_examples"):
            for ext in ("tex", "md", "csv"):
                assert (out / "tables" / f"{t}.{ext}").exists(), f"{t}.{ext} missing"
        if setup_mpl():
            for f in ("fig_main_results", "fig_data_scaling", "fig_stage1_length", "fig_stage1_curves",
                      "fig_stage2_curves", "fig_upsample_sweep", "fig_decoding", "fig_length_buckets"):
                assert (out / "figures" / f"{f}.pdf").exists() and (out / "figures" / f"{f}.csv").exists(), f
        m = rep["main"][rep["final"]]
        lo, hi = m["test_bleu_ci"]
        assert lo <= m["test"]["bleu"] + 1e-6 or lo <= hi, "CI malformed"
        keep = Path(tempfile.gettempdir()) / "thesis_report_dry_out"
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(out, keep)
        print(f"\nDRY RUN OK: final = {rep['final']}; {len(rep['figures'])} figures; outputs copied to {keep}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
