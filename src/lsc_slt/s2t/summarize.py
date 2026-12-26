"""
One table for the Sign2Text runs of Stage 6 (baseline, two-stage, joint, --real_upsample ablation).

Per run directory models/<run>/ it reads results.json (beam-5 real val / test, written by s2t/evaluate.py or
final_eval), train_log.jsonl (per-epoch curve), train_composition.json and the beam-5 val predictions:
  K, real%      --real_upsample and the share of real rows per epoch
  rows          training rows per epoch
  best/ran      selected epoch / epochs run
  realExp       real exposures at the selected epoch = K x best epoch (how often each real sentence was seen)
  minLoss@ep    lowest real val loss and its epoch (where overconfidence starts)
  dist          distinct val hypotheses / 279 (low = collapse onto a few sentences)
  inReal/inSyn  val hypotheses that are verbatim real-train / synthetic-train sentences (memorisation)

  python -m lsc_slt.s2t.summarize                 default run list (below), missing runs shown as '-'
  python -m lsc_slt.s2t.summarize --runs a b c    any run directories under <base_dir>/models
  python -m lsc_slt.s2t.summarize --decoding      decoding grids (slurm/s2t/decoding_grid.sh): plain beam vs the setting
                                                  selected on val, per run -> models/s2t_decoding_summary.tsv
  python -m lsc_slt.s2t.summarize --dry_run       fake run directories in a temp dir (checks the parsing)
Standard library only (runs on the login node). Writes <base_dir>/models/s2t_runs_summary.tsv.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR

DEFAULT_RUNS = ["baseline_qwen_st2", "q07_1.5b_conv_rel_meddialog50k_pretrain", "q07_1.5b_conv_rel_meddialog50k_ft",
                "q07_1.5b_conv_rel_meddialog50k_joint"] + \
               [f"q07_1.5b_conv_rel_md50k_up{k}" for k in (1, 2, 5, 10, 20)] + ["q07_1.5b_conv_rel_real_up22"] + \
               [f"q07_1.5b_conv_rel_meddialog50k_ft_{v}" for v in ("lr0.5x", "lr2x", "seed43", "seed44", "replay20")] + \
               ["q07_1.5b_conv_rel_md50k_up5_ft"]                                    # Phase 0 (slurm/s2t/phase0_stage2.sh)
REAL_TRAIN = "data/train_gt_poses.json"


def read_json(p: Path) -> dict | list | None:
    """Parsed JSON file, or None if it does not exist."""
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_jsonl(p: Path) -> list[dict]:
    """Rows of a JSON-lines file ([] if it does not exist)."""
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(t: str) -> str:
    """Lowercased text with collapsed whitespace, for verbatim-copy checks."""
    return " ".join(t.lower().split())


def manifest_texts(base: str | Path, rel: str, cache: dict) -> set[str] | None:
    """Normalized sentences of a training manifest (cached); None if the file is missing."""
    if rel not in cache:
        rows = read_json(Path(base) / rel)
        cache[rel] = {norm(r["ca"]) for r in rows} if rows else None
    return cache[rel]


def collect(base: str | Path, run: str, cache: dict) -> dict:
    """One run directory -> table row: composition, best epoch, metrics and memorisation diagnostics."""
    d = Path(base) / "models" / run
    res = read_json(d / "results.json")
    r = {"run": run, "status": "done" if res else ("partial" if (d / "train_log.jsonl").exists() else "missing")}
    if r["status"] == "missing":
        return r
    cfg = read_json(d / "s2t_config.json") or {}
    comp = read_json(d / "train_composition.json") or {}
    log = read_jsonl(d / "train_log.jsonl")
    k = comp.get("real_upsample", cfg.get("real_upsample", 1))
    extra = comp.get("extra_train_json", cfg.get("extra_train_json") or [])
    n_total = comp.get("n_total")
    r.update(K=k, real_frac=comp.get("real_fraction", 1.0 if not extra else None), rows=n_total,
             init_from=Path(cfg["init_from"]).name if cfg.get("init_from") else "")
    if log:
        improved = [x for x in log if x.get("improved")]
        best = improved[-1]["epoch"] if improved else None
        lmin = min(log, key=lambda x: x["val_loss"])
        r.update(best_epoch=best, epochs_run=len(log), real_exposures=(k * best if best else None),
                 min_val_loss=lmin["val_loss"], min_loss_epoch=lmin["epoch"])
    if res:
        nb = res.get("num_beams", 5)
        r.update(val_bleu=res["val"]["bleu"], val_chrf=res["val"]["chrf"],
                 test_bleu=res.get("test", {}).get("bleu"), test_chrf=res.get("test", {}).get("chrf"),
                 test_loss=res.get("test", {}).get("loss"))
        hyps = [norm(x["hyp"]) for x in read_jsonl(d / f"val_predictions_beam{nb}.jsonl")]
        if hyps:
            r["dist"] = len(set(hyps)) / len(hyps)
            real = manifest_texts(base, REAL_TRAIN, cache) if k > 0 else set()
            if real is not None:
                r["in_real"] = sum(h in real for h in hyps) / len(hyps)
            syn = set()
            for rel in extra:
                t = manifest_texts(base, rel, cache)
                syn |= t or set()
            r["in_syn"] = sum(h in syn for h in hyps) / len(hyps) if extra else 0.0
    return r


def fmt(v: float | int | None, spec: str = ".2f", w: int = 6) -> str:
    """Right-aligned table cell ('-' for None)."""
    if v is None:
        return "-".rjust(w)
    return format(v, spec).rjust(w)


def print_table(rows: list[dict]) -> None:
    """Print the summary table with its column notes."""
    head = (f"{'run':<42} {'K':>3} {'real%':>6} {'rows':>7} {'best/ran':>8} {'realExp':>7} {'minLoss@ep':>10} "
            f"{'valBLEU':>7} {'valChrF':>7} {'tstBLEU':>7} {'tstChrF':>7} {'tstLoss':>7} {'dist':>5} {'inReal':>6} "
            f"{'inSyn':>5}")
    print(head + "\n" + "-" * len(head))
    for r in rows:
        if r["status"] == "missing":
            print(f"{r['run']:<42}   - (missing)")
            continue
        be = f"{r.get('best_epoch') or '-'}/{r.get('epochs_run') or '-'}"
        ml = f"{r['min_val_loss']:.2f}@{r['min_loss_epoch']}" if r.get("min_val_loss") is not None else "-"
        rf = None if r.get("real_frac") is None else 100 * r["real_frac"]
        print(f"{r['run']:<42} {r.get('K', '-'):>3} {fmt(rf, '.1f')} {fmt(r.get('rows'), 'd', 7)} {be:>8} "
              f"{fmt(r.get('real_exposures'), 'd', 7)} {ml:>10} {fmt(r.get('val_bleu'), '.2f', 7)} "
              f"{fmt(r.get('val_chrf'), '.2f', 7)} {fmt(r.get('test_bleu'), '.2f', 7)} {fmt(r.get('test_chrf'), '.2f', 7)} "
              f"{fmt(r.get('test_loss'), '.3f', 7)} {fmt(r.get('dist'), '.2f', 5)} {fmt(r.get('in_real'), '.3f')} "
              f"{fmt(r.get('in_syn'), '.3f', 5)}" + ("" if r["status"] == "done" else "   (partial)"))
    print("\nrealExp = K x best epoch; inReal / inSyn = share of beam-5 val hypotheses that are verbatim real / "
          "synthetic training sentences; single seed: BLEU differences < ~1 are within seed noise")


def write_tsv(rows: list[dict], path: Path) -> None:
    """Write the summary rows as a TSV file."""
    cols = ["run", "status", "K", "real_frac", "rows", "init_from", "best_epoch", "epochs_run", "real_exposures",
            "min_val_loss", "min_loss_epoch", "val_bleu", "val_chrf", "test_bleu", "test_chrf", "test_loss", "dist",
            "in_real", "in_syn"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")


def summarize(base: str | Path, runs: list[str]) -> list[dict]:
    """Table of all runs on stdout + models/s2t_runs_summary.tsv."""
    cache = {}
    rows = [collect(base, run, cache) for run in runs]
    print_table(rows)
    out = Path(base) / "models" / "s2t_runs_summary.tsv"
    write_tsv(rows, out)
    print(f"-> {out}")
    return rows


def summarize_decoding(base: str | Path, runs: list[str]) -> list[dict]:
    """decoding_grid.json per run: plain beam ('base') vs the setting selected on val."""
    head = (f"{'run':<42} {'selected':<10} | {'base val':>8} {'sel val':>8} {'d':>6} | {'base tst':>8} {'sel tst':>8} "
            f"{'d':>6} | {'tst chrF':>13} | {'loops tst':>9} | {'len tst':>11}")
    print("BLEU (beam 5), base = plain beam search, sel = setting selected on val\n" + head + "\n" + "-" * len(head))
    out = []
    for run in runs:
        g = read_json(Path(base) / "models" / run / "decoding_grid.json")
        if not g:
            print(f"{run:<42} - (no decoding_grid.json)")
            continue
        cfg = {c["name"]: c for c in g["configs"]}
        b, s_ = cfg.get("base"), cfg[g["selected"]]
        if b is None:
            continue
        row = {"run": run, "selected": g["selected"], "base_val_bleu": b["val"]["bleu"], "sel_val_bleu": s_["val"]["bleu"],
               "base_test_bleu": b["test"]["bleu"], "sel_test_bleu": s_["test"]["bleu"],
               "base_test_chrf": b["test"]["chrf"], "sel_test_chrf": s_["test"]["chrf"],
               "base_test_looped": b["test"]["looped"], "sel_test_looped": s_["test"]["looped"],
               "base_test_len": b["test"]["len_ratio"], "sel_test_len": s_["test"]["len_ratio"]}
        out.append(row)
        print(f"{run:<42} {g['selected']:<10} | {row['base_val_bleu']:>8.2f} {row['sel_val_bleu']:>8.2f} "
              f"{row['sel_val_bleu'] - row['base_val_bleu']:>+6.2f} | {row['base_test_bleu']:>8.2f} "
              f"{row['sel_test_bleu']:>8.2f} {row['sel_test_bleu'] - row['base_test_bleu']:>+6.2f} | "
              f"{row['base_test_chrf']:>6.2f}>{row['sel_test_chrf']:<6.2f} | {row['base_test_looped']:>4}>{row['sel_test_looped']:<4} | "
              f"{row['base_test_len']:>5.2f}>{row['sel_test_len']:<5.2f}")
    if out:
        path = Path(base) / "models" / "s2t_decoding_summary.tsv"
        cols = list(out[0])
        with open(path, "w", encoding="utf-8") as f:
            f.write("\t".join(cols) + "\n")
            for r in out:
                f.write("\t".join(str(r[c]) for c in cols) + "\n")
        print(f"-> {path}  (selection on val only; per-setting numbers in models/<run>/decoding_grid.json)")
    return out


def dry_run() -> None:
    """Check the tables on two fake run directories."""
    tmp = Path(tempfile.mkdtemp(prefix="s2t_summary_dry_"))
    try:
        (tmp / "data").mkdir()
        (tmp / "data/train_gt_poses.json").write_text(json.dumps([{"ca": "Hola."}, {"ca": "Et fa mal?"}]))
        (tmp / "data/syn.json").write_text(json.dumps([{"ca": "Pren-te la pastilla."}]))
        d = tmp / "models/up5"
        d.mkdir(parents=True)
        (d / "results.json").write_text(json.dumps({"num_beams": 5, "val": {"bleu": 9.3, "chrf": 26.4},
                                                    "test": {"bleu": 9.6, "chrf": 26.6, "loss": 2.9}}))
        (d / "train_composition.json").write_text(json.dumps({"real_upsample": 5, "real_fraction": 0.182,
                                                              "n_total": 61140, "extra_train_json": ["data/syn.json"]}))
        (d / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in [
            {"epoch": 1, "val_loss": 2.2, "improved": True}, {"epoch": 2, "val_loss": 2.0, "improved": True},
            {"epoch": 3, "val_loss": 2.3, "improved": False}]))
        (d / "val_predictions_beam5.jsonl").write_text("\n".join(json.dumps({"hyp": h}) for h in
                                                                ["hola.", "Pren-te la pastilla.", "x", "x"]))
        base = tmp / "models/baseline"
        base.mkdir()
        (base / "results.json").write_text(json.dumps({"num_beams": 5, "val": {"bleu": 4.5, "chrf": 18.9},
                                                       "test": {"bleu": 4.4, "chrf": 19.5, "loss": 2.3}}))
        (d / "decoding_grid.json").write_text(json.dumps({"selected": "nr3", "configs": [
            {"name": n, "val": {"bleu": vb, "chrf": 20.0}, "test": {"bleu": tb, "chrf": 21.0, "looped": lp, "len_ratio": lr}}
            for n, vb, tb, lp, lr in (("base", 6.7, 6.6, 8, 1.53), ("nr3", 7.9, 7.5, 0, 1.02))]}))
        dec = summarize_decoding(tmp, ["up5", "baseline"])
        assert len(dec) == 1 and dec[0]["sel_test_bleu"] == 7.5 and dec[0]["base_test_looped"] == 8
        rows = summarize(tmp, ["baseline", "up5", "absent"])
        up5 = rows[1]
        assert up5["real_exposures"] == 10 and up5["min_loss_epoch"] == 2 and up5["dist"] == 0.75
        assert up5["in_real"] == 0.25 and up5["in_syn"] == 0.25 and rows[2]["status"] == "missing"
        assert rows[0]["K"] == 1 and rows[0]["real_frac"] == 1.0 and rows[0]["status"] == "done"
        print("DRY RUN OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--decoding", action="store_true", help="summarize the decoding grids instead")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
    elif args.decoding:
        summarize_decoding(args.base_dir, args.runs)
    else:
        summarize(args.base_dir, args.runs)


if __name__ == "__main__":
    main()
