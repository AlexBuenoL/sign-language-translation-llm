"""
Thesis / paper report for the Sign2Text experiments (Stage 6): collects every run under <base_dir>/models, selects
the final full-MedDialog model on VAL only, computes paired-bootstrap confidence intervals / significance on the real
test split, and writes figures + tables to <base_dir>/reports/thesis/ (or --out):

  figures/  (PDF for LaTeX + PNG, each with a CSV twin holding the plotted numbers)
    fig_main_results        test BLEU / chrF of the main systems with 95% bootstrap CIs
    fig_data_scaling        Stage-2 val / test BLEU and chrF vs synthetic rows (50k ... all), real-only baseline line
    fig_stage1_length       full run: Stage-2 BLEU vs Stage-1 samples seen (milestone checkpoints)
    fig_stage1_curves       Stage-1 val chrF and val loss vs samples, one line per data size
    fig_stage2_curves       Stage-2 val BLEU per epoch, one line per Stage-1 data size
    fig_upsample_sweep      joint training: test BLEU vs --real_upsample K, plain beam vs repetition guard
    fig_decoding            test BLEU with plain beam search vs the val-selected repetition guard
    fig_length_buckets      test chrF by reference length (quartile buckets): baseline / two-stage 50k / final
  tables/   (.tex booktabs, .md, .csv)
    main_results, data_scaling, stage1_length, upsample_sweep, decoding, length_buckets, significance,
    synthetic_funnel, qualitative_examples
  report.md (everything in one page), report.json (all numbers)

Metrics: sacreBLEU corpus BLEU / chrF, beam 5. "sel" = the repetition setting chosen on val by
s2t/evaluate.py --decoding_grid (decoding_grid.json), "plain" = plain beam search (results.json). The final Stage-1
checkpoint is the slurm/s2t/full_stage2.sh candidate with the best Stage-2 val BLEU (sel; ties chrF); test numbers are
reported, never used to choose. Bootstrap: --n_boot paired resamples of the 279 test sentences (Koehn 2004);
p = share of resamples in which system A does not beat system B.

  python -m lsc_slt.reporting.thesis_report                       (login node, env-slt: numpy + sacrebleu (+ matplotlib for figures))
  python -m lsc_slt.reporting.thesis_report --final full_s2_mdall_ep2   override the val-based selection
  python -m lsc_slt.reporting.thesis_report --dry_run             fake run directories in a temp dir (checks the whole report)
Missing runs are skipped (rows show '-'), so the report can be run at any stage of the experiments.
"""
import argparse
import csv
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

BASE_DIR = "/home/usuaris.new/alex.bueno/stitching"

BASELINE = "baseline_qwen_st2"
CONTROL = "q07_1.5b_conv_rel_real_up22"
JOINT50K = "q07_1.5b_conv_rel_meddialog50k_joint"
PRE50K = "q07_1.5b_conv_rel_meddialog50k_pretrain"
FT50K = "q07_1.5b_conv_rel_meddialog50k_ft"
FT50K_SEEDS = [FT50K, FT50K + "_seed43", FT50K + "_seed44"]
SWEEP = {k: f"q07_1.5b_conv_rel_md50k_up{k}" for k in (1, 2, 5, 10, 20)}
# (label, synthetic rows or None = all, Stage-1 run, Stage-2 run)  -- slurm/s2t/full_stage1.sh / slurm/s2t/full_stage2.sh
SCALING = [("50k", 50000, "full_s1_md50k", "full_s2_md50k"), ("100k", 100000, "full_s1_md100k", "full_s2_md100k"),
           ("200k", 200000, "full_s1_md200k", "full_s2_md200k"), ("400k", 400000, "full_s1_md400k", "full_s2_md400k"),
           ("all", None, "full_s1_mdall", "full_s2_mdall")]
FULL_S1 = "full_s1_mdall"
MILESTONES = [("samples_100000", "full_s2_mdall_s100k"), ("samples_200000", "full_s2_mdall_s200k"),
              ("samples_400000", "full_s2_mdall_s400k"), ("samples_800000", "full_s2_mdall_s800k"),
              ("epoch_1", "full_s2_mdall_ep1"), ("samples_1600000", "full_s2_mdall_s1600k"),
              ("epoch_2", "full_s2_mdall_ep2"), ("samples_2400000", "full_s2_mdall_s2400k"),
              ("epoch_3", "full_s2_mdall_ep3"), ("samples_3200000", "full_s2_mdall_s3200k"),
              ("epoch_4", "full_s2_mdall_ep4")]
LEGACY = "full_s2_legacy50k"
CANDIDATES = [s2 for _, _, _, s2 in SCALING] + [r for _, r in MILESTONES] + [LEGACY]
FUNNELS = ["data/meddialog_stitched.funnel.json", "data/meddialog_stitched_50k.funnel.json"]

# Colours: reference palette of the dataviz method (validated: categorical slots 1-3 all-pairs, light; ordinal blue
# ramp 250-650). Light mode only (print). Slots 2-3 sit below 3:1 on white -> every figure is direct-labelled
# and has a CSV twin + table.
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894"]
ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
REF = "#9c9c9c"                                        # reference lines (baseline): neutral, labelled directly


# --------------------------------------------------------------------------- #
# Reading runs
# --------------------------------------------------------------------------- #
def read_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


class Run:
    """One models/<name>/ directory: results.json (plain beam), decoding_grid.json (val-selected decoding),
    train_log.jsonl, train_done.json, s2t_config.json, train_composition.json, predictions."""

    def __init__(self, base, name):
        self.name, self.dir = name, Path(base) / "models" / name
        self.results = read_json(self.dir / "results.json")
        self.grid = read_json(self.dir / "decoding_grid.json")
        self.log = read_jsonl(self.dir / "train_log.jsonl")
        self.done = read_json(self.dir / "train_done.json")
        self.config = read_json(self.dir / "s2t_config.json")
        self.comp = read_json(self.dir / "train_composition.json")

    @property
    def ok(self):
        return bool(self.results or self.grid)

    def _grid_cfg(self, name):
        return next((c for c in (self.grid or {}).get("configs", []) if c["name"] == name), None)

    def decoding(self, which="sel"):
        """-> (decoding name, config dict | None). sel = the val-selected setting; plain = 'base'."""
        if self.grid:
            name = self.grid["selected"] if which == "sel" else "base"
            return name, self._grid_cfg(name)
        return "base", None

    def metrics(self, split, which="sel"):
        name, cfg = self.decoding(which)
        if cfg and split in cfg:
            m = dict(cfg[split])
            if self.grid.get("loss", {}).get(split) is not None:
                m["loss"] = self.grid["loss"][split]
            return {**m, "decoding": name}
        if self.results and split in self.results:
            return {**self.results[split], "decoding": "base (results.json)"}
        return None

    def predictions(self, split, which="sel"):
        nb = (self.grid or self.results or {}).get("num_beams", 5)
        name, cfg = self.decoding(which)
        files = ([f"{split}_predictions_beam{nb}_dec-{name}.jsonl"] if cfg else []) + [f"{split}_predictions_beam{nb}.jsonl"]
        for f in files:
            rows = read_jsonl(self.dir / f)
            if rows:
                return rows, f
        return None, None

    @property
    def init_from(self):
        return (self.config or {}).get("init_from")


def get(m, k, nd=2):
    return None if m is None or m.get(k) is None else round(float(m[k]), nd)


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def mean_sd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def fmt_msd(m, s, n, nd=2):
    if m is None:
        return "-"
    return f"{m:.{nd}f} ± {s:.{nd}f} (n={n})" if s is not None else f"{m:.{nd}f} (n={n})"


# --------------------------------------------------------------------------- #
# Scoring + paired bootstrap
# --------------------------------------------------------------------------- #
class Scorer:
    """Corpus BLEU / chrF from per-sentence sufficient statistics (sums over a resample = the corpus score of that
    resample). Verified against sacrebleu's corpus scores on the full set; falls back to re-scoring if the
    statistics API is unavailable."""

    def __init__(self):
        from sacrebleu.metrics import BLEU, CHRF
        self.m = {"bleu": BLEU(), "chrf": CHRF()}

    def corpus(self, hyps, refs, nd=4):
        return {k: round(m.corpus_score(hyps, [refs]).score, nd) for k, m in self.m.items()}

    def stats(self, hyps, refs):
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

    def from_stats(self, metric, summed):
        return self.m[metric]._compute_score_from_stats([int(x) for x in summed]).score


def align(rows_by_sys, ref_rows):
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


def bootstrap(scorer, hyps_by_sys, refs, n_boot, seed=12345):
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


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def paired(boot, a, b, metric):
    """A vs B: delta of the point estimates is computed by the caller; here the bootstrap CI of the delta and the
    one-sided p-value P(A <= B)."""
    d = boot[a][metric] - boot[b][metric]
    lo, hi = ci(d)
    return {"delta_ci": [round(lo, 2), round(hi, 2)], "p": round(float((d <= 0).mean()), 4)}


# --------------------------------------------------------------------------- #
# Output helpers: tables
# --------------------------------------------------------------------------- #
def tex_escape(s):
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("Δ", r"$\Delta$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$")):
        s = s.replace(a, b)
    return s


def write_table(out, name, cols, rows, caption, md_parts):
    """rows: list of lists (already formatted strings) -> tables/<name>.{csv,md,tex}; markdown also into report.md."""
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    md = [f"| {' | '.join(cols)} |", "|" + "|".join("---" for _ in cols) + "|"]
    md += [f"| {' | '.join(str(c) for c in r)} |" for r in rows]
    (d / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
           r"\toprule", " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{tex_escape(caption)}}}", rf"\label{{tab:{name}}}",
            r"\end{table}"]
    (d / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    md_parts += [f"### {caption}", "", *md, ""]


# --------------------------------------------------------------------------- #
# Output helpers: figures (dataviz method: thin marks, hairline grid, direct labels, legend for >= 2 series)
# --------------------------------------------------------------------------- #
def setup_mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> figures skipped (pip install matplotlib in env-slt to get them)")
        return None
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8,
        "legend.labelcolor": INK2, "lines.linewidth": 1.6, "lines.markersize": 5.5, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save_fig(plt, fig, out, name, cols, rows, figures):
    for ax in fig.axes:                                   # limits are final now: place the queued end labels
        label_ends(ax)
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    figures.append(name)


def line(ax, xs, ys, color, label=None, marker="o", end_label=None, lw=1.6, z=3):
    """Thin line + ringed markers; the end label is queued on the axis and placed by label_ends()."""
    pts = sorted((x, y) for x, y in zip(xs, ys) if y is not None)
    if not pts:
        return
    x, y = zip(*pts)
    ax.plot(x, y, color=color, lw=lw, marker=marker, markeredgecolor=SURFACE, markeredgewidth=1.0, label=label,
            zorder=z)
    if end_label:
        if not hasattr(ax, "_end_labels"):
            ax._end_labels = []
        ax._end_labels.append((x[-1], y[-1], end_label))


def label_ends(ax, min_gap=0.07):
    """Direct labels at line ends. Labels closer than min_gap (share of the y range) form a cluster that is spaced
    evenly and centred on its lines' end values, so each label stays next to its own line. Room for the labels is
    reserved inside the axes (right margin), so they never run into a neighbouring panel."""
    items = sorted(getattr(ax, "_end_labels", []), key=lambda t: t[1])
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap
    clusters = [[it] for it in items]

    def place(c):
        mid = sum(t[1] for t in c) / len(c)
        return [mid + (k - (len(c) - 1) / 2) * gap for k in range(len(c))]

    merged = True
    while merged:
        merged = False
        for i in range(len(clusters) - 1):
            if place(clusters[i])[-1] + gap > place(clusters[i + 1])[0]:
                clusters[i:i + 2] = [clusters[i] + clusters[i + 1]]
                merged = True
                break
    x0, x1 = ax.get_xlim()
    if ax.get_xscale() == "log":
        ax.set_xlim(x0, x1 * (x1 / x0) ** 0.16)
    else:
        ax.set_xlim(x0, x1 + 0.16 * (x1 - x0))
    for c in clusters:
        ys = place(c)
        shift = max(0.0, ys[-1] - (hi - gap / 2)) - max(0.0, (lo + gap / 2) - ys[0])
        for (x, _, text), ly in zip(c, ys):
            ax.annotate(text, (x, ly - shift), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK2, annotation_clip=False)
    ax.set_ylim(lo, hi)
    ax._end_labels = []


def ref_line(ax, y, text):
    if y is None:
        return
    ax.axhline(y, color=REF, lw=1.0, zorder=1)
    ax.annotate(text, (0.01, y), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                fontsize=7, color=INK2, va="bottom")


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #
def select_final(runs, override=None):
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


def seed_group(runs, names):
    rs = [runs[n] for n in names if runs[n].ok]
    out = {}
    for split in ("val", "test"):
        for k in ("bleu", "chrf"):
            out[f"{split}_{k}"] = mean_sd([get(r.metrics(split), k, 4) for r in rs])
    out["runs"] = [r.name for r in rs]
    return out


def main_section(runs, final, scorer, n_boot, out, md, report, plt, figures):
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


def scaling_section(runs, base, out, md, report, plt, figures):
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


def length_section(runs, out, md, report, plt, figures):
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


def curves_section(runs, out, report, plt, figures):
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


def sweep_section(runs, out, md, report, plt, figures):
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


def decoding_section(runs, final, out, md, report, plt, figures):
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


def bucket_section(scorer, hyps, refs, runs, final, out, md, report, plt, figures):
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


def examples_section(scorer, hyps, refs, final, out, md, report, k=10):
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


def funnel_section(base, out, md, report):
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


# --------------------------------------------------------------------------- #
def build_report(base, out, n_boot=1000, final_override=None, figures_on=True):
    base, out = Path(base), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = {BASELINE, CONTROL, JOINT50K, PRE50K, FULL_S1, LEGACY, *FT50K_SEEDS, *SWEEP.values(),
             *(x for row in SCALING for x in row[2:]), *(r for _, r in MILESTONES)}
    runs = {n: Run(base, n) for n in names}
    final, cand_rows = select_final(runs, final_override)
    if final:
        for n in (final, final + "_seed43", final + "_seed44", final + "_s1seed43"):
            runs.setdefault(n, Run(base, n))
    try:
        scorer = Scorer()
    except ImportError:
        print("sacrebleu not installed -> no bootstrap / length buckets / examples")
        scorer = None
    plt = setup_mpl() if figures_on else None
    md, figures = ["# Sign2Text (LSC → Catalan): results report", ""], []
    report = {"base_dir": str(base), "n_boot": n_boot, "final": final,
              "final_selected_on": "Stage-2 val BLEU (val-selected decoding), ties val chrF",
              "candidates": [{"run": n, "val_bleu": b, "val_chrf": c} for n, b, c in cand_rows]}
    md += ["## Final model selection (val only)", ""]
    if cand_rows:
        md += ["| Stage-2 candidate | val BLEU | val chrF |", "|---|---|---|"]
        md += [f"| {n}{' **(selected)**' if n == final else ''} | {b:.2f} | {c:.2f} |"
               for n, b, c in sorted(cand_rows, key=lambda t: (-t[1], -t[2]))]
        md += ["", f"Selected: `{final}` (init_from `{runs[final].init_from}`). Replicates: "
                   f"`sbatch slurm/s2t/final_seeds.sh {final}`", ""]
    else:
        md += ["No full-MedDialog Stage-2 candidate finished yet.", ""]
    md += ["## Tables", ""]
    hyps, refs = main_section(runs, final, scorer, n_boot, out, md, report, plt, figures)
    scaling_section(runs, base, out, md, report, plt, figures)
    length_section(runs, out, md, report, plt, figures)
    curves_section(runs, out, report, plt, figures)
    sweep_section(runs, out, md, report, plt, figures)
    decoding_section(runs, final, out, md, report, plt, figures)
    bucket_section(scorer, hyps, refs, runs, final, out, md, report, plt, figures)
    examples_section(scorer, hyps, refs, final, out, md, report)
    funnel_section(base, out, md, report)
    md += ["## Figures", ""] + [f"![{f}](figures/{f}.png)" for f in figures] + [""]
    report["figures"] = figures
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n".join(md[:40]))
    print(f"\n-> {out}/report.md, report.json, tables/ ({len(list((out / 'tables').glob('*.tex')))} tables), "
          f"figures/ ({len(figures)} figures)")
    return report


# --------------------------------------------------------------------------- #
# Dry run: fake run directories
# --------------------------------------------------------------------------- #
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


def write_fake_run(base, name, rng, refs, quality, scorer, extra_cfg=None, log=None, done=None, grid=True,
                   loop_plain=3):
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


def dry_run(n_boot=200):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--out", default=None, help="default: <base_dir>/reports/thesis")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--final", default=None, help="override the val-based choice of the final Stage-2 run")
    ap.add_argument("--no_figures", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    random.seed(0)
    if args.dry_run:
        dry_run()
        return
    build_report(args.base_dir, args.out or Path(args.base_dir) / "reports" / "thesis", args.n_boot, args.final,
                 not args.no_figures)


if __name__ == "__main__":
    sys.exit(main())
