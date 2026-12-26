"""Report sections: each one builds its tables / figures and appends to the markdown page and the JSON report."""
from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np

from lsc_slt.reporting.output import INK, INK2, ORDINAL, SLOT, SURFACE, line, ref_line, save_fig, write_table
from lsc_slt.reporting.runs import (
    BASELINE,
    CANDIDATES,
    CONTROL,
    FT50K,
    FT50K_SEEDS,
    FULL_S1,
    FUNNELS,
    JOINT50K,
    LEGACY,
    MILESTONES,
    PRE50K,
    SCALING,
    SWEEP,
    Run,
    fmt,
    fmt_msd,
    get,
    mean_sd,
    read_json,
)
from lsc_slt.reporting.stats import Scorer, align, bootstrap, ci, paired


def select_final(runs: dict[str, Run],
                 override: str | None = None) -> tuple[str | None, list[tuple[str, float, float]]]:
    """Best Stage-2 val BLEU (val-selected decoding; ties chrF) among the full-MedDialog candidates."""
    rows = []
    for name in CANDIDATES:
        r = runs[name]
        v = r.metrics("val") if r.grid else None
        if v:
            rows.append((name, v["bleu"], v["chrf"]))
    if override:
        if not runs[override].ok:
            raise SystemExit(f"--final {override}: no results")
        return override, rows
    if not rows:
        return None, rows
    return max(rows, key=lambda t: (t[1], t[2]))[0], rows


def seed_group(runs: dict[str, Run], names: list[str]) -> dict:
    """Mean ± sd of val / test BLEU and chrF over the finished seed replicates of one configuration."""
    rs = [runs[n] for n in names if runs[n].ok]
    out = {}
    for split in ("val", "test"):
        for k in ("bleu", "chrf"):
            out[f"{split}_{k}"] = mean_sd([get(r.metrics(split), k, 4) for r in rs])
    out["runs"] = [r.name for r in rs]
    return out


def main_section(runs: dict[str, Run], final: str | None, scorer: Scorer | None, n_boot: int, out: Path, md: list[str],
                 report: dict, plt: ModuleType | None, figures: list[str]) -> tuple | None:
    """Main systems table + figure + significance."""
    systems = [("Real only (baseline)", BASELINE, "LSC-UPF 2,228"),
               ("Real only, 22x upsampled (control)", CONTROL, "LSC-UPF x22"),
               ("Synthetic only, 50k", PRE50K, "MedDialog 50k"),
               ("Synthetic only, all", FULL_S1, "MedDialog all"),
               ("Joint 50k (K=5)", JOINT50K, "real x5 + 38.9k synth."),
               ("Two-stage 50k", FT50K, "50k → real"),
               ("Two-stage all (final)", final, "all → real" if final else "-")]
    systems = [(lab, n, d) for lab, n, d in systems if n and runs[n].ok]
    # bootstrap over the systems that have test predictions (val-selected decoding)
    preds, pred_files = {}, {}
    for _, n, _ in systems:
        rows, f = runs[n].predictions("test")
        if rows:
            preds[n], pred_files[n] = rows, f
    boot, refs, hyps = {}, None, {}
    if preds and scorer:
        ref_rows = sorted(next(iter(preds.values())), key=lambda r: r["sentence_idx"])
        hyps, refs = align(preds, ref_rows)
        boot = bootstrap(scorer, hyps, refs, n_boot)
    report["prediction_files"] = pred_files
    cols = ["System", "Training data", "val BLEU", "test BLEU [95% CI]", "test chrF [95% CI]", "looped (test)",
            "Δ BLEU vs baseline (p)"]
    rows, fig_rows, main = [], [], {}
    for lab, n, data in systems:
        r = runs[n]
        v, t = r.metrics("val"), r.metrics("test")
        tb, tc = get(t, "bleu"), get(t, "chrf")
        if n in hyps:                                       # the bootstrap uses exactly these predictions
            full = scorer.corpus(hyps[n], refs)
            tb, tc = round(full["bleu"], 2), round(full["chrf"], 2)
        cb = ci(boot[n]["bleu"]) if n in boot else None
        cc = ci(boot[n]["chrf"]) if n in boot else None
        sig = "-"
        if n in boot and BASELINE in boot and n != BASELINE:
            p = paired(boot, n, BASELINE, "bleu")
            b0 = scorer.corpus(hyps[BASELINE], refs)["bleu"]
            sig = f"{tb - b0:+.2f} (p={p['p']:.3f})" if tb is not None else "-"
        rows.append([lab, data, fmt(get(v, "bleu")), f"{fmt(tb)}" + (f" [{cb[0]:.2f}, {cb[1]:.2f}]" if cb else ""),
                     f"{fmt(tc)}" + (f" [{cc[0]:.2f}, {cc[1]:.2f}]" if cc else ""), fmt(t.get("looped") if t else None),
                     sig])
        main[n] = {"label": lab, "val": v, "test": t, "test_bleu_ci": cb, "test_chrf_ci": cc}
        fig_rows.append([lab, tb, cb[0] if cb else None, cb[1] if cb else None, tc, cc[0] if cc else None,
                         cc[1] if cc else None])
    # seed groups (mean +- sd): the 50k two-stage (Phase 0) and the final model
    groups = {"Two-stage 50k (3 seeds)": seed_group(runs, FT50K_SEEDS)}
    if final:
        groups["Two-stage all, final (Stage-2 seeds)"] = seed_group(runs, [final, final + "_seed43", final + "_seed44"])
        if runs[final + "_s1seed43"].ok:
            groups["Two-stage all, Stage-1 seed 43"] = seed_group(runs, [final + "_s1seed43"])
    for lab, g in groups.items():
        if g["runs"]:
            rows.append([lab, "mean ± sd over runs", fmt_msd(*g["val_bleu"]), fmt_msd(*g["test_bleu"]),
                         fmt_msd(*g["test_chrf"]), "-", "-"])
    write_table(out, "main_results", cols, rows, "Main results on the real LSC-UPF splits (beam 5, val-selected "
                "repetition guard; CIs: paired bootstrap over the 279 test sentences)", md)
    report["main"] = main
    report["seed_groups"] = groups
    # significance between the key systems
    sig_rows, sig = [], {}
    pairs = [(final, FT50K), (final, BASELINE), (final, JOINT50K), (FT50K, BASELINE), (JOINT50K, BASELINE),
             (FULL_S1, PRE50K)]
    for a, b in pairs:
        if not (a and b and a in boot and b in boot):
            continue
        for metric in ("bleu", "chrf"):
            pa = scorer.corpus(hyps[a], refs)[metric]
            pb = scorer.corpus(hyps[b], refs)[metric]
            p = paired(boot, a, b, metric)
            sig[f"{a}__vs__{b}__{metric}"] = {"a": pa, "b": pb, **p}
            sig_rows.append([main[a]["label"], main[b]["label"], metric, f"{pa:.2f}", f"{pb:.2f}", f"{pa - pb:+.2f}",
                             f"[{p['delta_ci'][0]:+.2f}, {p['delta_ci'][1]:+.2f}]", f"{p['p']:.4f}"])
    if sig_rows:
        write_table(out, "significance", ["A", "B", "metric", "score A", "score B", "Δ (A − B)", "95% CI of Δ", "p (A ≤ B)"], sig_rows,
                    f"Paired bootstrap on the test split ({n_boot} resamples)", md)
    report["significance"] = sig
    if plt and any(r[1] is not None for r in fig_rows):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(fig_rows) + 0.9), sharey=True)
        labels = [r[0] for r in fig_rows][::-1]
        for ax, (k, lo, hi, title) in zip(axes, ((1, 2, 3, "test BLEU"), (4, 5, 6, "test chrF"))):
            vals = [r[k] for r in fig_rows][::-1]
            y = np.arange(len(vals))
            cols_ = [SLOT[0] if lab.startswith("Two-stage all") else "#84b9f3" for lab in labels]
            ax.barh(y, [v or 0 for v in vals], height=0.56, color=cols_, edgecolor=SURFACE, linewidth=1.5, zorder=2)
            for yi, row in zip(y, fig_rows[::-1]):
                if row[lo] is not None:
                    ax.plot([row[lo], row[hi]], [yi, yi], color=INK, lw=1.0, zorder=3)
                if row[k] is not None:
                    ax.annotate(f"{row[k]:.2f}", ((row[hi] if row[hi] is not None else row[k]), yi), xytext=(4, 0),
                                textcoords="offset points", va="center", fontsize=7.5, color=INK)
            ax.set_yticks(y, labels)
            ax.set_title(title, loc="left")
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0, max((r[hi] or r[k] or 0) for r in fig_rows) * 1.18)
        save_fig(plt, fig, out, "fig_main_results",
                 ["system", "test_bleu", "bleu_ci_lo", "bleu_ci_hi", "test_chrf", "chrf_ci_lo", "chrf_ci_hi"],
                 fig_rows, figures)
    return hyps, refs


def scaling_section(runs: dict[str, Run], base: str | Path, out: Path, md: list[str], report: dict,
                    plt: ModuleType | None, figures: list[str]) -> None:
    """Stage-2 val / test scores vs. the number of synthetic Stage-1 rows (best Stage-1 checkpoint of every size)."""
    rows, data = [], []
    n_all = None
    funnel = read_json(Path(base) / FUNNELS[0])
    if funnel:
        n_all = (funnel.get("kept") or {}).get("n")
    for lab, n, s1n, s2n in SCALING:
        s1, s2 = runs[s1n], runs[s2n]
        n_rows = n or n_all or (s1.comp or {}).get("n_total")
        b = (s1.done or {}).get("best_at") or {}
        v2, t2 = s2.metrics("val"), s2.metrics("test")
        rec = {"label": lab, "rows": n_rows, "s1_best_samples": b.get("samples"),
               "s1_val_chrf": get(b.get("val"), "chrf"), "s1_val_loss": get(b.get("val"), "loss", 3),
               "s1_hours": (s1.done or {}).get("train_hours"), "s1_stop": (s1.done or {}).get("stop_reason"),
               "s1_test_bleu": get(s1.metrics("test"), "bleu"),
               "s2_val_bleu": get(v2, "bleu"), "s2_test_bleu": get(t2, "bleu"), "s2_val_chrf": get(v2, "chrf"),
               "s2_test_chrf": get(t2, "chrf"), "s2_decoding": (v2 or {}).get("decoding")}
        data.append(rec)
        rows.append([lab, fmt(n_rows), fmt(rec["s1_best_samples"]), fmt(rec["s1_val_chrf"]), fmt(rec["s1_hours"]),
                     fmt(rec["s1_test_bleu"]), fmt(rec["s2_val_bleu"]), fmt(rec["s2_test_bleu"]),
                     fmt(rec["s2_test_chrf"])])
    leg = runs[LEGACY]
    if leg.ok:
        rows.append(["50k (earlier Stage 1, cosine)", "50000", "-", "-", "-", fmt(get(runs[PRE50K].metrics("test"), "bleu")),
                     fmt(get(leg.metrics("val"), "bleu")), fmt(get(leg.metrics("test"), "bleu")),
                     fmt(get(leg.metrics("test"), "chrf"))])
    write_table(out, "data_scaling", ["Synthetic rows", "n", "S1 best @ samples", "S1 val chrF", "S1 hours",
                                      "S1 test BLEU", "S2 val BLEU", "S2 test BLEU", "S2 test chrF"], rows,
                "Data scaling: Stage 1 on nested MedDialog prefixes, then the same real-only Stage 2", md)
    report["data_scaling"] = data
    pts = sorted([d for d in data if d["rows"] and d["s2_test_bleu"] is not None], key=lambda d: d["rows"])
    if plt and pts:
        base_t = runs[BASELINE].metrics("test")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for ax, metric, title in ((axes[0], "bleu", "BLEU"), (axes[1], "chrf", "chrF")):
            xs = [d["rows"] for d in pts]
            line(ax, xs, [d[f"s2_test_{metric}"] for d in pts], SLOT[0], "test", end_label="test")
            line(ax, xs, [d[f"s2_val_{metric}"] for d in pts], SLOT[1], "val", marker="s", end_label="val")
            ref_line(ax, get(base_t, metric), "real-only baseline (test)")
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{round(x / 1000)}k" for x in xs])
            ax.minorticks_off()
            ax.set_xlabel("synthetic MedDialog rows in Stage 1")
            ax.set_title(f"Two-stage {title} vs synthetic data", loc="left")
        axes[0].legend(loc="lower right")
        save_fig(plt, fig, out, "fig_data_scaling", ["rows", "s2_val_bleu", "s2_test_bleu", "s2_val_chrf", "s2_test_chrf"],
                 [[d["rows"], d["s2_val_bleu"], d["s2_test_bleu"], d["s2_val_chrf"], d["s2_test_chrf"]] for d in pts],
                 figures)


def length_section(runs: dict[str, Run], out: Path, md: list[str], report: dict, plt: ModuleType | None,
                   figures: list[str]) -> None:
    """Full run: Stage-2 result vs the Stage-1 milestone it starts from."""
    s1 = runs[FULL_S1]
    by_ms = {}
    for rec in s1.log:
        for m in rec.get("milestones", []):
            by_ms[m] = rec
    rows, data = [], []
    for ms, s2n in MILESTONES + [("best", "full_s2_mdall")]:
        s2 = runs[s2n]
        rec = by_ms.get(ms) if ms != "best" else (s1.done or {}).get("best_at")
        if not rec and not s2.ok:
            continue
        samples = (rec or {}).get("samples")
        s1chrf = (rec or {}).get("val_chrf", ((rec or {}).get("val") or {}).get("chrf"))
        v2, t2 = s2.metrics("val"), s2.metrics("test")
        d = {"milestone": ms, "samples": samples, "s1_val_chrf": s1chrf, "s2_run": s2n,
             "s2_val_bleu": get(v2, "bleu"), "s2_test_bleu": get(t2, "bleu"), "s2_test_chrf": get(t2, "chrf")}
        data.append(d)
        rows.append([ms, fmt(samples), fmt(round(s1chrf, 2) if s1chrf is not None else None), fmt(d["s2_val_bleu"]),
                     fmt(d["s2_test_bleu"]), fmt(d["s2_test_chrf"])])
    if not rows:
        return
    write_table(out, "stage1_length", ["Stage-1 checkpoint", "samples seen", "S1 val chrF", "S2 val BLEU",
                                       "S2 test BLEU", "S2 test chrF"], rows,
                "Full MedDialog run: how long to pre-train (Stage-2 result per Stage-1 milestone)", md)
    report["stage1_length"] = data
    pts = sorted([d for d in data if d["samples"] and d["s2_val_bleu"] is not None and d["milestone"] != "best"],
                 key=lambda d: d["samples"])
    if plt and pts:
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        xs = [d["samples"] / 1e6 for d in pts]
        line(ax, xs, [d["s2_test_bleu"] for d in pts], SLOT[0], "test", end_label="test")
        line(ax, xs, [d["s2_val_bleu"] for d in pts], SLOT[1], "val", marker="s", end_label="val")
        ref_line(ax, get(runs[BASELINE].metrics("test"), "bleu"), "real-only baseline (test)")
        for d, x in zip(pts, xs):
            if d["milestone"].startswith("epoch_"):
                ax.annotate(d["milestone"].replace("_", " "), (x, d["s2_val_bleu"]), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=7, color=INK2)
        ax.set_xlabel("Stage-1 training samples seen (millions)")
        ax.set_ylabel("BLEU after Stage 2")
        ax.set_title("Full MedDialog: Stage-1 length vs final BLEU", loc="left")
        ax.legend(loc="lower right")
        save_fig(plt, fig, out, "fig_stage1_length", ["milestone", "samples", "s1_val_chrf", "s2_val_bleu", "s2_test_bleu"],
                 [[d["milestone"], d["samples"], d["s1_val_chrf"], d["s2_val_bleu"], d["s2_test_bleu"]] for d in pts],
                 figures)


def curves_section(runs: dict[str, Run], out: Path, report: dict, plt: ModuleType | None, figures: list[str]) -> None:
    """Stage-1 val curves per data size (sample axis) and Stage-2 val BLEU per epoch."""
    if not plt:
        return
    s1 = [(lab, runs[s1n].log, runs[s1n].done) for lab, _, s1n, _ in SCALING if runs[s1n].log]
    if s1:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        csv_rows = []
        for (lab, log, done), color in zip(s1, ORDINAL[-len(s1):] if len(s1) < 5 else ORDINAL):
            xs = [r["samples"] / 1e6 for r in log if "samples" in r]
            for ax, k in ((axes[0], "val_chrf"), (axes[1], "val_loss")):
                line(ax, xs, [r.get(k) for r in log if "samples" in r], color, lab, marker=None, end_label=lab, lw=1.4)
                b = (done or {}).get("best_at")
                if b and k == "val_chrf":
                    ax.plot([b["samples"] / 1e6], [b["val"]["chrf"]], "o", color=color, markeredgecolor=SURFACE,
                            markeredgewidth=1.2, zorder=4)
            csv_rows += [[lab, r["samples"], r.get("val_chrf"), r.get("val_bleu"), r.get("val_loss"), r.get("train_loss")]
                         for r in log if "samples" in r]
        axes[0].set_title("Stage 1: real val chrF (nr3 greedy)", loc="left")
        axes[1].set_title("Stage 1: real val loss", loc="left")
        for ax in axes:
            ax.set_xlabel("training samples (millions)")
        axes[0].legend(title="synthetic rows", title_fontsize=7.5, loc="lower right")
        save_fig(plt, fig, out, "fig_stage1_curves", ["size", "samples", "val_chrf", "val_bleu", "val_loss", "train_loss"],
                 csv_rows, figures)
    s2 = [(lab, runs[s2n].log) for lab, _, _, s2n in SCALING if runs[s2n].log]
    if s2:
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        csv_rows = []
        for (lab, log), color in zip(s2, ORDINAL[-len(s2):] if len(s2) < 5 else ORDINAL):
            line(ax, [r["epoch"] for r in log], [r.get("val_bleu") for r in log], color, lab, marker=None,
                 end_label=lab, lw=1.4)
            csv_rows += [[lab, r["epoch"], r.get("val_bleu"), r.get("val_chrf"), r.get("val_loss")] for r in log]
        ax.set_xlabel("Stage-2 epoch (real LSC-UPF train)")
        ax.set_ylabel("val BLEU (greedy, nr3)")
        ax.set_title("Stage 2 by Stage-1 data size", loc="left")
        ax.legend(title="synthetic rows", title_fontsize=7.5, loc="lower right")
        save_fig(plt, fig, out, "fig_stage2_curves", ["size", "epoch", "val_bleu", "val_chrf", "val_loss"], csv_rows,
                 figures)


def sweep_section(runs: dict[str, Run], out: Path, md: list[str], report: dict, plt: ModuleType | None,
                  figures: list[str]) -> None:
    """Joint training: scores vs. --real_upsample K, with plain beam search and with the val-selected decoding."""
    rows, data = [], []
    for k, n in SWEEP.items():
        r = runs[n]
        if not r.ok:
            continue
        frac = (r.comp or {}).get("real_fraction")
        if frac is None and r.results:
            frac = (r.results.get("train_composition") or {}).get("real_fraction")
        d = {"K": k, "real_fraction": frac}
        for which in ("plain", "sel"):
            for split in ("val", "test"):
                d[f"{which}_{split}_bleu"] = get(r.metrics(split, which), "bleu")
        d["sel_decoding"] = r.decoding("sel")[0]
        data.append(d)
        rows.append([k, fmt(round(100 * frac, 1) if frac is not None else None), fmt(d["plain_val_bleu"]),
                     fmt(d["plain_test_bleu"]), fmt(d["sel_val_bleu"]), fmt(d["sel_test_bleu"]), d["sel_decoding"]])
    if not rows:
        return
    write_table(out, "upsample_sweep", ["K", "real %", "val BLEU (plain)", "test BLEU (plain)", "val BLEU (guard)",
                                        "test BLEU (guard)", "guard"], rows,
                "Joint training on 50k synthetic rows: effect of --real_upsample K", md)
    report["upsample_sweep"] = data
    if plt:
        fig, ax = plt.subplots(figsize=(5.2, 2.8))
        xs = [d["K"] for d in data]
        line(ax, xs, [d["sel_test_bleu"] for d in data], SLOT[0], "repetition guard (val-selected)",
             end_label="guard")
        line(ax, xs, [d["plain_test_bleu"] for d in data], SLOT[1], "plain beam", marker="s", end_label="plain")
        ref_line(ax, get(runs[CONTROL].metrics("test"), "bleu"), "real only, 22x (test)")
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel("real upsampling factor K (50k synthetic rows fixed)")
        ax.set_ylabel("test BLEU")
        ax.set_title("Joint training: real upsampling", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
        save_fig(plt, fig, out, "fig_upsample_sweep", ["K", "real_fraction", "plain_test_bleu", "sel_test_bleu"],
                 [[d["K"], d["real_fraction"], d["plain_test_bleu"], d["sel_test_bleu"]] for d in data], figures)


def decoding_section(runs: dict[str, Run], final: str | None, out: Path, md: list[str], report: dict,
                     plt: ModuleType | None, figures: list[str]) -> None:
    """Test BLEU, looped outputs and length ratio of the main systems: plain beam search vs. the val-selected
    decoding."""
    names = [("Baseline", BASELINE), ("Real only 22x", CONTROL), ("Joint 50k", JOINT50K), ("Two-stage 50k", FT50K),
             ("Two-stage all (final)", final)]
    rows, data = [], []
    for lab, n in names:
        if not n or not runs[n].grid:
            continue
        p, s = runs[n].metrics("test", "plain"), runs[n].metrics("test", "sel")
        d = {"label": lab, "run": n, "selected": runs[n].grid["selected"], "plain_bleu": get(p, "bleu"),
             "sel_bleu": get(s, "bleu"), "plain_looped": p.get("looped"), "sel_looped": s.get("looped"),
             "plain_len": p.get("len_ratio"), "sel_len": s.get("len_ratio")}
        data.append(d)
        rows.append([lab, d["selected"], fmt(d["plain_bleu"]), fmt(d["plain_looped"]), fmt(d["plain_len"]),
                     fmt(d["sel_bleu"]), fmt(d["sel_looped"]), fmt(d["sel_len"])])
    if not rows:
        return
    write_table(out, "decoding", ["System", "guard (val)", "test BLEU plain", "looped", "len ratio", "test BLEU guard",
                                  "looped", "len ratio"], rows,
                "Repetition guard at decoding (no_repeat_ngram_size / repetition_penalty chosen on val)", md)
    report["decoding"] = data
    if plt:
        fig, ax = plt.subplots(figsize=(5.6, 0.5 * len(data) + 0.9))
        y = np.arange(len(data))[::-1]
        h = 0.36
        ax.barh(y + h / 2, [d["plain_bleu"] or 0 for d in data], height=h, color=SLOT[1], edgecolor=SURFACE,
                linewidth=1.5, label="plain beam", zorder=2)
        ax.barh(y - h / 2, [d["sel_bleu"] or 0 for d in data], height=h, color=SLOT[0], edgecolor=SURFACE,
                linewidth=1.5, label="repetition guard", zorder=2)
        for yi, d in zip(y, data):
            for off, k in ((h / 2, "plain_bleu"), (-h / 2, "sel_bleu")):
                if d[k] is not None:
                    ax.annotate(f"{d[k]:.2f}", (d[k], yi + off), xytext=(3, 0), textcoords="offset points",
                                va="center", fontsize=7, color=INK)
        ax.set_yticks(y, [d["label"] for d in data])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("test BLEU (beam 5)")
        ax.set_title("Effect of the repetition guard", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        save_fig(plt, fig, out, "fig_decoding", ["system", "selected", "plain_bleu", "sel_bleu", "plain_looped", "sel_looped"],
                 [[d["label"], d["selected"], d["plain_bleu"], d["sel_bleu"], d["plain_looped"], d["sel_looped"]]
                  for d in data], figures)


def bucket_section(scorer: Scorer | None, hyps: dict[str, list[str]], refs: list[str], runs: dict[str, Run],
                   final: str | None, out: Path, md: list[str], report: dict, plt: ModuleType | None,
                   figures: list[str]) -> None:
    """Test chrF by reference length (quartile buckets)."""
    systems = [(n, lab) for n, lab in ((BASELINE, "Baseline"), (FT50K, "Two-stage 50k"), (final, "Two-stage all"))
               if n in hyps]
    if not systems or not scorer:
        return
    lens = np.array([len(r.split()) for r in refs])
    q = np.percentile(lens, [25, 50, 75]).astype(int)
    edges = [(1, q[0]), (q[0] + 1, q[1]), (q[1] + 1, q[2]), (q[2] + 1, int(lens.max()))]
    labels = [f"{a}-{b}" for a, b in edges]
    rows, data = [], []
    for (a, b), lab in zip(edges, labels):
        idx = [i for i, n in enumerate(lens) if a <= n <= b]
        rec = {"bucket": lab, "n": len(idx)}
        for n, _ in systems:
            rec[n] = round(scorer.corpus([hyps[n][i] for i in idx], [refs[i] for i in idx])["chrf"], 2) if idx else None
        data.append(rec)
        rows.append([lab, len(idx)] + [fmt(rec[n]) for n, _ in systems])
    write_table(out, "length_buckets", ["reference words", "n"] + [lab for _, lab in systems], rows,
                "Test chrF by reference length (quartile buckets)", md)
    report["length_buckets"] = data
    if plt:
        fig, ax = plt.subplots(figsize=(5.2, 2.7))
        x = np.arange(len(data))
        w = 0.8 / len(systems)
        for j, (n, lab) in enumerate(systems):
            ax.bar(x + (j - (len(systems) - 1) / 2) * w, [d[n] or 0 for d in data], width=w, color=SLOT[j],
                   edgecolor=SURFACE, linewidth=1.5, label=lab, zorder=2)
        ax.set_xticks(x, [f"{d['bucket']} words\n(n={d['n']})" for d in data])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("test chrF")
        ax.set_title("chrF by sentence length", loc="left")
        ax.legend(loc="upper right", ncol=len(systems))
        ax.set_ylim(0, max(d[n] or 0 for d in data for n, _ in systems) * 1.25)
        save_fig(plt, fig, out, "fig_length_buckets", ["bucket", "n"] + [n for n, _ in systems],
                 [[d["bucket"], d["n"]] + [d[n] for n, _ in systems] for d in data], figures)


def examples_section(scorer: Scorer | None, hyps: dict[str, list[str]], refs: list[str], final: str | None, out: Path,
                     md: list[str], report: dict, k: int = 10) -> None:
    """Up to k test sentences: largest gains over the baseline, typical ones, largest losses, lowest scores."""
    if not scorer or not final or final not in hyps or BASELINE not in hyps:
        return
    from sacrebleu.metrics import CHRF
    chrf = CHRF()
    s_f = [chrf.sentence_score(h, [r]).score for h, r in zip(hyps[final], refs)]
    s_b = [chrf.sentence_score(h, [r]).score for h, r in zip(hyps[BASELINE], refs)]
    gain = np.array(s_f) - np.array(s_b)
    order = np.argsort(-gain)
    pick = list(order[:4]) + list(order[len(order) // 2 - 1:len(order) // 2 + 1]) + list(order[-2:]) + \
        list(np.argsort(s_f)[:2])                                  # best gains, typical, worst losses, worst final
    seen, rows = set(), []
    for i in pick:
        if i in seen:
            continue
        seen.add(i)
        rows.append([refs[i], hyps[BASELINE][i], hyps.get(FT50K, [None] * len(refs))[i] or "-", hyps[final][i],
                     f"{s_b[i]:.1f} → {s_f[i]:.1f}"])
    write_table(out, "qualitative_examples", ["Reference", "Baseline", "Two-stage 50k", "Two-stage all", "chrF"],
                rows[:k], "Test examples (largest gains, typical, largest losses, hardest)", md)
    report["examples"] = rows[:k]


def funnel_section(base: str | Path, out: Path, md: list[str], report: dict) -> None:
    """How many MedDialog sentences each filter of the synthetic-data stage keeps (the *.funnel.json files)."""
    rows = []
    for rel in FUNNELS:
        f = read_json(Path(base) / rel)
        if not f:
            continue
        t, g, kept = f.get("text", {}), f.get("gates", {}), f.get("kept", {})
        rows.append([Path(rel).name, fmt(t.get("input")), fmt(t.get("text_filtered")), fmt(g.get("t2g_processed")),
                     fmt(g.get("drop_coverage_lt_0.85")), fmt(kept.get("n")),
                     fmt(round(100 * kept["n"] / g["t2g_processed"], 1) if kept.get("n") and g.get("t2g_processed") else None),
                     fmt(kept.get("coverage_mean")), fmt(kept.get("frames_mean"))])
        report.setdefault("funnel", {})[rel] = {"text": t, "gates": g, "kept": kept}
    if rows:
        write_table(out, "synthetic_funnel", ["manifest", "MedDialog sentences", "after text filter", "T2G processed",
                                              "dropped (coverage < 0.85)", "kept", "keep %", "gloss coverage",
                                              "frames (mean)"], rows,
                    "Synthetic data generation funnel (MedDialog En → Ca → glosses → stitched 3D poses)", md)
