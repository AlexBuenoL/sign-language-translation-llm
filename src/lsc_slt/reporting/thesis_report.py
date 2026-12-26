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
import json
import random
import sys
from pathlib import Path

from lsc_slt.reporting.output import setup_mpl
from lsc_slt.reporting.runs import (
    BASELINE,
    CONTROL,
    FT50K_SEEDS,
    FULL_S1,
    JOINT50K,
    LEGACY,
    MILESTONES,
    PRE50K,
    SCALING,
    SWEEP,
    Run,
)
from lsc_slt.reporting.sections import (
    bucket_section,
    curves_section,
    decoding_section,
    examples_section,
    funnel_section,
    length_section,
    main_section,
    scaling_section,
    select_final,
    sweep_section,
)
from lsc_slt.reporting.stats import Scorer
from lsc_slt.utils.paths import BASE_DIR


def build_report(base: str | Path, out: str | Path, n_boot: int = 1000, final_override: str | None = None,
                 figures_on: bool = True) -> dict:
    """Collect the runs, select the final model on val, write every table and figure -> the report.json content."""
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


def main() -> None:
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
        from lsc_slt.reporting.dry_run import dry_run  # imports this module
        dry_run()
        return
    build_report(args.base_dir, args.out or Path(args.base_dir) / "reports" / "thesis", args.n_boot, args.final,
                 not args.no_figures)


if __name__ == "__main__":
    sys.exit(main())
