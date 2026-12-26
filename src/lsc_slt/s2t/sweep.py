"""
Stage 4 baseline selection: hyperparameter sweep of s2t/train.py on the REAL LSC-UPF train split (2,228 sentences).

Goal: pick the single best (backbone, pose encoder, features, optimisation) configuration on the real val split and
keep it as the "real-data-only" baseline that the synthetic / stitched model (Stage 6) is compared against.
The same configuration is then re-trained on the synthetic data, so the comparison isolates the training data.

  GRID (below)                 one entry per run; its position = SLURM array index (append new entries at the end)
  python -m lsc_slt.s2t.sweep list                  grid + rough upper-bound GPU hours
  python -m lsc_slt.s2t.sweep check                 parse every entry with s2t.args.parse_args (needs env-slt)
  python -m lsc_slt.s2t.sweep submit [--concurrency 1] [--only b01,q03] [--seed 43] [--print]
        -> sbatch --array=<idx>%<concurrency> slurm/s2t/sweep.sh   (finished runs are skipped)
  python -m lsc_slt.s2t.sweep run --index I [--seed S]   (what each array task executes; skips runs with results.json)
  python -m lsc_slt.s2t.sweep summary [--show_test]       ranking on val -> models/sweep/summary.{tsv,json}

Every run trains with early stopping on real val, reloads its best epoch and decodes val + test with beam 5
(--eval_test). Selection uses ONLY the val numbers (beam-5 BLEU, ties -> chrF); the summary prints test metrics for
the selected configuration only (--show_test prints all, for the appendix; never select on them).
Outputs: <base_dir>/models/sweep/<name>[_seed<S>]/ (checkpoint, train_log.jsonl, predictions, results.json,
sweep_run.json); SLURM logs: logs/s2t_sweep_<jobid>_<index>.out.

Disk: by default only the model weights of the best finished run so far (on val) are kept; the weights of every other
finished or failed run are deleted (a ByT5-base checkpoint is ~2.3 GB). Logs, predictions, results.json and
s2t_config.json are always kept. A pruned run cannot be re-decoded without retraining it (`run --force`).
Disable with `submit --keep_weights`.

Only the standard library is imported at module level, so list / submit / summary run on the login node.
"""
import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from lsc_slt.utils.paths import BASE_DIR, REPO_ROOT as REPO

SWEEP_DIR = "models/sweep"
SBATCH_SCRIPT = "slurm/s2t/sweep.sh"
DEFAULT_SEED = 42
WEIGHTS = ("backbone", "lora_adapter", "pose_encoder.pt", "tokenizer")      # what save_s2t() writes besides the config

# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #
# Shared settings per backbone family. ByT5 targets are UTF-8 bytes: 512 = Zhang et al. (max_text_output_len) and
# covers every LSC-UPF sentence (max 444 bytes; 256 would truncate ~1%). Qwen: 192 subword tokens.
BYT5_MODEL = "--backbone byt5 --max_target_length 512"
BYT5_SMALL_MODEL = BYT5_MODEL + " --model_name google/byt5-small"
BYT5 = BYT5_MODEL + " --epochs 40 --patience 8 --min_epochs 15"
BYT5_SMALL = BYT5_SMALL_MODEL + " --epochs 40 --patience 8 --min_epochs 15"
QWEN3B = "--backbone qwen --max_target_length 192 --epochs 20 --patience 5 --min_epochs 8"
QWEN15B = QWEN3B + " --model_name Qwen/Qwen2.5-1.5B-Instruct"
# Zhang et al. (2024) downstream fine-tuning: Adafactor, constant lr 5e-4 (one lr for the whole model), batch 32,
# no weight decay / warmup; linear projection of stride-2 frames, <= 512 frames, beam 5 (= --final_num_beams default).
PAPER = ("--pose_encoder linear --frame_stride 2 --optimizer adafactor --lr_schedule constant --lr_pose 5e-4 "
         "--lr_backbone 5e-4 --weight_decay 0 --warmup_ratio 0 --batch_size 8 --grad_accum 4 "
         "--epochs 60 --patience 10 --min_epochs 15")
REL = "--features relative --standardize"

# Ordered by priority: if the weekend runs out, the entries at the end are the ones that are lost.
GRID = [
    # --- A. ByT5-base, Zhang et al. (2024) recipe (the paper's best single-language configuration: ByT5-Base)
    {"name": "b01_paper", "args": f"{BYT5_MODEL} {PAPER}",
     "note": "Zhang et al. 2024 fine-tuning recipe, canonical features"},
    {"name": "b02_paper_rel", "args": f"{BYT5_MODEL} {PAPER} {REL}",
     "note": "paper recipe + relative hand/face features + standardization"},
    # --- B. ByT5-base factorial: encoder {linear, conv1d_mlp} x features {canonical, relative+std} x backbone lr
    #        {1e-4, 3e-4}; AdamW + warmup/cosine, batch 16, pose-encoder lr 1e-3 (randomly initialised)
    {"name": "b03_lin_can_lr1e-4", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 1e-4"},
    {"name": "b04_lin_can_lr3e-4", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 3e-4"},
    {"name": "b05_lin_rel_lr1e-4", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 1e-4 {REL}"},
    {"name": "b06_lin_rel_lr3e-4", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 3e-4 {REL}",
     "note": "anchor of the one-factor ablations D"},
    {"name": "b07_conv_can_lr1e-4", "args": f"{BYT5} --pose_encoder conv1d_mlp --lr_pose 1e-3 --lr_backbone 1e-4"},
    {"name": "b08_conv_can_lr3e-4", "args": f"{BYT5} --pose_encoder conv1d_mlp --lr_pose 1e-3 --lr_backbone 3e-4"},
    {"name": "b09_conv_rel_lr1e-4", "args": f"{BYT5} --pose_encoder conv1d_mlp --lr_pose 1e-3 --lr_backbone 1e-4 {REL}"},
    {"name": "b10_conv_rel_lr3e-4", "args": f"{BYT5} --pose_encoder conv1d_mlp --lr_pose 1e-3 --lr_backbone 3e-4 {REL}"},
    # --- C. Qwen2.5-3B-Instruct + LoRA (r 16 / alpha 32). conv1d_mlp downsamples 4x; the linear encoder uses
    #        --frame_stride 4 so that both give the LLM the same number of pose tokens (<= 128)
    {"name": "q01_conv_can", "args": f"{QWEN3B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 2e-5",
     "note": "Stage 4 spec defaults"},
    {"name": "q02_conv_rel", "args": f"{QWEN3B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 2e-5 {REL}"},
    {"name": "q03_conv_rel_lora1e-4", "args": f"{QWEN3B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 1e-4 {REL}",
     "note": "usual LoRA learning rate"},
    {"name": "q04_lin_can", "args": f"{QWEN3B} --pose_encoder linear --frame_stride 4 --lr_pose 1e-3 --lr_backbone 2e-5"},
    {"name": "q05_lin_rel", "args": f"{QWEN3B} --pose_encoder linear --frame_stride 4 --lr_pose 1e-3 --lr_backbone 2e-5 {REL}"},
    {"name": "q06_conv_rel_reg", "args": f"{QWEN3B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 2e-5 {REL} "
                                         "--dropout 0.3 --lora_dropout 0.1 --weight_decay 0.05",
     "note": "stronger regularisation (r06 overfitted after epoch 5)"},
    # --- D. ByT5 one-factor ablations around b06 (linear, relative+std, lr 3e-4)
    {"name": "b11_lin_rel_stride1", "args": f"{BYT5} --pose_encoder linear --frame_stride 1 --lr_pose 1e-3 --lr_backbone 3e-4 {REL}"},
    {"name": "b12_lin_rel_stride4", "args": f"{BYT5} --pose_encoder linear --frame_stride 4 --lr_pose 1e-3 --lr_backbone 3e-4 {REL}"},
    {"name": "b13_lin_rel_drop0.3", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 3e-4 {REL} --dropout 0.3"},
    {"name": "b14_lin_canstd", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 3e-4 --standardize",
     "note": "standardization without relative features (separates the two)"},
    {"name": "b15_lin_can_defaults", "args": f"{BYT5} --pose_encoder linear --lr_pose 1e-4 --lr_backbone 1e-4",
     "note": "the first run's settings (s1_byt5_linear_s2) with the longer schedule"},
    # --- E. Smaller backbones (Zhang et al.: on limited data, smaller models can win)
    {"name": "b16_small_lin_rel", "args": f"{BYT5_SMALL} --pose_encoder linear --lr_pose 1e-3 --lr_backbone 3e-4 {REL}"},
    {"name": "b17_small_paper", "args": f"{BYT5_SMALL_MODEL} {PAPER}"},
    {"name": "q07_1.5b_conv_rel", "args": f"{QWEN15B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 2e-5 {REL}"},
    {"name": "q08_1.5b_conv_rel_lora1e-4", "args": f"{QWEN15B} --pose_encoder conv1d_mlp --lr_pose 1e-4 --lr_backbone 1e-4 {REL}"},
]
# Flags that the sweep owns (set per run by `run`); grid entries must not set them.
RESERVED = ("--output_dir", "--seed", "--eval_test", "--base_dir", "--train_data", "--eval_only", "--dry_run",
            "--max_samples")

# Rough cost model for `list` (minutes per epoch on the 16 GB GPU, measured on the first runs: ByT5-base ~1.8,
# Qwen-3B ~5.3; others scaled), + final beam-5 decoding of val + test. Upper bounds: early stopping usually cuts them.
MIN_PER_EPOCH = {"google/byt5-base": 1.8, "google/byt5-small": 0.8,
                 "Qwen/Qwen2.5-3B-Instruct": 5.3, "Qwen/Qwen2.5-1.5B-Instruct": 2.8}
FINAL_EVAL_MIN = {"byt5": 10, "qwen": 20}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def flag(argv: list[str], name: str, default: str | None = None) -> str | None:
    """Last value of --name in an argv list (argparse semantics), or default."""
    val = default
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            val = argv[i + 1]
        elif a.startswith(name + "="):
            val = a.split("=", 1)[1]
    return val


def entry_argv(entry: dict) -> list[str]:
    """Trainer flags of a grid entry."""
    return shlex.split(entry["args"])


def run_name(entry: dict, seed: int) -> str:
    """Directory name of a run; seeds other than the default one get a _seed<S> suffix."""
    return entry["name"] if seed == DEFAULT_SEED else f"{entry['name']}_seed{seed}"


def run_dir(base_dir: str | Path, entry: dict, seed: int) -> Path:
    """Output directory of a run."""
    return Path(base_dir) / SWEEP_DIR / run_name(entry, seed)


def estimate_hours(entry: dict) -> float:
    """Upper bound of the GPU hours of a grid entry (all --epochs, no early stopping)."""
    argv = entry_argv(entry)
    backbone = flag(argv, "--backbone")
    model = flag(argv, "--model_name", "google/byt5-base" if backbone == "byt5" else "Qwen/Qwen2.5-3B-Instruct")
    per_epoch = MIN_PER_EPOCH.get(model, 5.0)
    stride = int(flag(argv, "--frame_stride", "2"))
    if backbone == "byt5" and flag(argv, "--pose_encoder") == "linear":
        per_epoch *= {1: 1.6, 2: 1.0, 4: 0.8}.get(stride, 1.0)          # encoder length 2x / 0.5x
    return (int(flag(argv, "--epochs")) * per_epoch + FINAL_EVAL_MIN[backbone]) / 60


def select_entries(only: str | None) -> list[tuple[int, dict]]:
    """(index, entry) of the comma-separated names or id prefixes; None selects the whole grid."""
    if not only:
        return list(enumerate(GRID))
    wanted = [w.strip() for w in only.split(",") if w.strip()]
    by_name = {e["name"]: i for i, e in enumerate(GRID)}
    out = []
    for w in wanted:
        hits = [i for n, i in by_name.items() if n == w or n.split("_")[0] == w]      # full name or id prefix (b01)
        if not hits:
            sys.exit(f"unknown grid entry '{w}' (see `python -m lsc_slt.s2t.sweep list`)")
        out += [(i, GRID[i]) for i in hits]
    return sorted(set(out), key=lambda t: t[0])


def validate_grid() -> None:
    """Unique names and ids, and no flag that the sweep sets itself."""
    names = [e["name"] for e in GRID]
    assert len(names) == len(set(names)), "duplicate grid names"
    ids = [n.split("_")[0] for n in names]
    assert len(ids) == len(set(ids)), "duplicate grid id prefixes"
    for e in GRID:
        argv = entry_argv(e)
        bad = [a for a in argv if a.split("=")[0] in RESERVED]
        assert not bad, f"{e['name']}: {bad} is set by the sweep itself"
        assert flag(argv, "--backbone") in ("byt5", "qwen"), e["name"]
        assert flag(argv, "--epochs") is not None, e["name"]


def delete_weights(path: Path) -> int:
    """Remove the checkpoint files of one run directory -> bytes freed."""
    freed = 0
    for name in WEIGHTS:
        p = path / name
        if not p.exists():
            continue
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        freed += sum(f.stat().st_size for f in files if f.exists())
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)          # ignore_errors: another array task may prune concurrently
        else:
            p.unlink(missing_ok=True)
    return freed


def prune_weights(base_dir: str | Path) -> None:
    """Keep the weights of the best finished sweep run (val beam BLEU, ties -> chrF) and delete those of all other
    FINISHED runs. Runs without results.json (running or interrupted) and non-sweep directories are never touched."""
    done = []
    for p in sorted((Path(base_dir) / SWEEP_DIR).glob("*")):
        if (p / "sweep_run.json").exists() and (p / "results.json").exists():
            try:
                val = json.loads((p / "results.json").read_text(encoding="utf-8"))["val"]
            except (json.JSONDecodeError, KeyError):      # being written by another task
                continue
            done.append(((val["bleu"], val["chrf"]), p))
    if not done:
        return
    with_weights = [d for d in done if (d[1] / "pose_encoder.pt").exists()]
    if not with_weights:
        return
    best = max(with_weights, key=lambda d: d[0])[1]
    freed = sum(delete_weights(p) for _, p in done if p != best)
    print(f"[sweep] weights kept for {best.name} (best val so far); freed {freed / 1e9:.2f} GB from other finished runs",
          flush=True)


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_list(args: argparse.Namespace) -> None:
    """`list`: the grid with an upper bound of the GPU hours."""
    total = 0.0
    print(f"{'idx':>3}  {'name':<28} {'max h':>5}  args")
    for i, e in enumerate(GRID):
        h = estimate_hours(e)
        total += h
        note = f"   # {e['note']}" if e.get("note") else ""
        print(f"{i:>3}  {e['name']:<28} {h:>5.1f}  {e['args']}{note}")
    print(f"\n{len(GRID)} runs, <= {total:.0f} GPU hours in total (upper bound: every run hits --epochs; early stopping "
          f"typically saves 30-50%). Wall clock = GPU hours / --concurrency.")


def cmd_check(args: argparse.Namespace) -> None:
    """Every grid entry (+ the flags `run` adds) must parse with the real s2t.args.parse_args."""
    from lsc_slt.s2t.args import parse_args  # torch: only needed here
    from lsc_slt.s2t.runtime import setup_logging
    setup_logging()
    dirs = set()
    for i, e in enumerate(GRID):
        out = run_dir(args.base_dir, e, args.seed)
        a = parse_args(build_train_argv(e, args.base_dir, args.seed))
        assert a.train_data == "real", f"{e['name']}: the baseline is trained on the real split only"
        assert a.eval_test and Path(a.output_dir) == out and a.seed == args.seed
        assert str(out) not in dirs
        dirs.add(str(out))
        print(f"{i:>3} {e['name']:<28} ok: {a.backbone} {Path(a.model_name).name} {a.pose_encoder}"
              f"{'/s' + str(a.frame_stride) if a.pose_encoder == 'linear' else ''} features={a.features}"
              f"{'+std' if a.standardize else ''} {a.optimizer}/{a.lr_schedule} lr_pose={a.lr_pose:g} "
              f"lr_bb={a.lr_backbone:g} bs={a.batch_size}x{a.grad_accum} drop={a.dropout} "
              f"max_tgt={a.max_target_length} epochs={a.epochs}/p{a.patience}/min{a.min_epochs}")
    print(f"CHECK OK: {len(GRID)} grid entries parse; output dirs unique under {Path(args.base_dir) / SWEEP_DIR}")


def build_train_argv(entry: dict, base_dir: str | Path, seed: int) -> list[str]:
    """Complete argument list of the trainer for one grid entry."""
    return entry_argv(entry) + ["--base_dir", str(base_dir), "--train_data", "real", "--seed", str(seed),
                                "--output_dir", str(run_dir(base_dir, entry, seed)), "--eval_test"]


def cmd_submit(args: argparse.Namespace) -> None:
    """`submit`: sbatch a job array over the entries without results.json."""
    todo, done = [], []
    for i, e in select_entries(args.only):
        (done if (run_dir(args.base_dir, e, args.seed) / "results.json").exists() else todo).append(i)
    if done:
        print(f"skipping {len(done)} finished run(s): {', '.join(GRID[i]['name'] for i in done)}")
    if not todo:
        print("nothing to submit")
        return
    array = ",".join(map(str, todo)) + (f"%{args.concurrency}" if args.concurrency else "")
    cmd = ["sbatch", f"--array={array}", str(REPO / SBATCH_SCRIPT)]
    if args.seed != DEFAULT_SEED:
        cmd += ["--seed", str(args.seed)]
    if args.keep_weights:
        cmd.append("--keep_weights")
    hours = sum(estimate_hours(GRID[i]) for i in todo)
    print(f"{len(todo)} run(s), <= {hours:.0f} GPU hours (~{hours / max(1, args.concurrency or len(todo)):.0f} h wall "
          f"clock at concurrency {args.concurrency or 'unlimited'})")
    print(" ".join(shlex.quote(c) for c in cmd))
    if not args.print:
        subprocess.run(cmd, check=True, cwd=REPO)


def cmd_run(args: argparse.Namespace) -> int:
    """`run`: train and evaluate one grid entry -> the trainer's exit code."""
    if args.index is not None:
        if not 0 <= args.index < len(GRID):
            sys.exit(f"--index {args.index} outside the grid (0..{len(GRID) - 1})")
        entry = GRID[args.index]
    else:
        (_, entry), = select_entries(args.name)
    out = run_dir(args.base_dir, entry, args.seed)
    if (out / "results.json").exists() and not args.force:
        print(f"[sweep] {run_name(entry, args.seed)}: results.json exists -> skipped (use --force to retrain)")
        return 0
    argv = build_train_argv(entry, args.base_dir, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").unlink(missing_ok=True)        # --force: mark as unfinished, so it is not pruned mid-run
    if not args.keep_weights:
        prune_weights(args.base_dir)                      # free space left over from earlier runs before training
    meta = {"name": entry["name"], "seed": args.seed, "note": entry.get("note"), "argv": argv,
            "slurm_job": os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
            "slurm_task": os.environ.get("SLURM_ARRAY_TASK_ID"), "host": os.uname().nodename,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "sweep_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cmd = [sys.executable, "-u", "-m", "lsc_slt.s2t.train"] + argv
    print(f"[sweep] {run_name(entry, args.seed)} ({entry.get('note', '')})\n[sweep] {' '.join(map(shlex.quote, cmd))}",
          flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=REPO).returncode
    meta.update(returncode=rc, finished=time.strftime("%Y-%m-%d %H:%M:%S"), hours=round((time.time() - t0) / 3600, 2))
    (out / "sweep_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[sweep] {run_name(entry, args.seed)} finished with exit code {rc} after {meta['hours']} h", flush=True)
    if not args.keep_weights:
        if rc != 0:                                       # a resubmitted run retrains from scratch anyway
            print(f"[sweep] failed run: freed {delete_weights(out) / 1e9:.2f} GB of partial weights", flush=True)
        prune_weights(args.base_dir)
    return rc


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file ([] if it does not exist)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_sentences(base_dir: str | Path) -> set[str] | None:
    """Real training sentences, for the verbatim-copy diagnostic; None if the manifest is missing."""
    p = Path(base_dir) / "data/train_gt_poses.json"
    if not p.exists():
        return None
    return {r["ca"].strip() for r in json.loads(p.read_text(encoding="utf-8"))}


def collect_run(path: Path, train_texts: set[str] | None) -> dict:
    """One run directory -> metrics dict (status done | partial | failed)."""
    meta = json.loads((path / "sweep_run.json").read_text(encoding="utf-8")) if (path / "sweep_run.json").exists() else {}
    log = read_jsonl(path / "train_log.jsonl")
    res = json.loads((path / "results.json").read_text(encoding="utf-8")) if (path / "results.json").exists() else None
    status = "done" if res else ("failed" if meta.get("returncode") not in (None, 0) else "partial")
    r = {"run": path.name, "status": status, "seed": meta.get("seed"), "epochs_run": len(log),
         "hours": meta.get("hours")}
    if log:
        best = [x for x in log if x.get("improved")][-1]
        r.update(best_epoch=best["epoch"], greedy_val_bleu=best["val_bleu"], greedy_val_chrf=best["val_chrf"],
                 min_val_loss=min(x["val_loss"] for x in log), last_train_loss=log[-1]["train_loss"])
    if res:
        nb = res.get("num_beams")
        r.update(val_bleu=res["val"]["bleu"], val_chrf=res["val"]["chrf"], num_beams=nb)
        if "test" in res:
            r.update(test_bleu=res["test"]["bleu"], test_chrf=res["test"]["chrf"])
        hyps = [x["hyp"] for x in read_jsonl(path / f"val_predictions_beam{nb}.jsonl")]
        if hyps:
            r["val_distinct_hyp"] = round(len(set(hyps)) / len(hyps), 3)          # collapse diagnostic
            if train_texts is not None:
                r["val_hyp_in_train"] = round(sum(h.strip() in train_texts for h in hyps) / len(hyps), 3)
    return r


def mean_std(xs: list[float | None]) -> tuple[float | None, float | None]:
    """Mean and sample standard deviation (None for a single value) of the values that are not None."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return round(statistics.mean(xs), 3), (round(statistics.stdev(xs), 3) if len(xs) > 1 else None)


def fmt(v: float | None, sd: float | None = None, w: int = 6) -> str:
    """Right-aligned 'value±sd' table cell ('-' for None)."""
    if v is None:
        return "-".rjust(w)
    s = f"{v:.2f}" + (f"±{sd:.2f}" if sd is not None else "")
    return s.rjust(w)


def cmd_summary(args: argparse.Namespace) -> None:
    """`summary`: rank the finished configurations on val -> models/sweep/summary.{tsv,json}."""
    root = Path(args.base_dir) / SWEEP_DIR
    train_texts = train_sentences(args.base_dir)
    configs = []
    for i, e in enumerate(GRID):
        dirs = sorted(p for p in root.glob(e["name"] + "*") if p.is_dir() and
                      (p.name == e["name"] or p.name.startswith(e["name"] + "_seed")))
        runs = [collect_run(p, train_texts) for p in dirs]
        done = [r for r in runs if r["status"] == "done"]
        c = {"idx": i, "name": e["name"], "note": e.get("note"), "args": e["args"], "runs": runs,
             "n_done": len(done), "status": ",".join(sorted({r["status"] for r in runs})) or "missing"}
        for k in ("val_bleu", "val_chrf", "test_bleu", "test_chrf", "greedy_val_bleu", "min_val_loss",
                  "val_distinct_hyp", "val_hyp_in_train", "best_epoch", "epochs_run", "hours"):
            c[k], c[k + "_std"] = mean_std([r.get(k) for r in done])
        configs.append(c)

    ranked = sorted([c for c in configs if c["n_done"]], key=lambda c: (c["val_bleu"], c["val_chrf"]), reverse=True)
    print(f"Sweep summary ({root}); ranked by real-val beam-5 BLEU (ties -> chrF); mean ± std over seeds\n")
    head = (f"{'#':>2} {'name':<28} {'seeds':>5} {'val BLEU':>11} {'val chrF':>11} {'greedy':>6} {'minLoss':>7} "
            f"{'ep':>5} {'h':>5} {'dist':>5} {'inTr':>5}" + (f" {'test BLEU':>11} {'test chrF':>11}" if args.show_test else ""))
    print(head + "\n" + "-" * len(head))
    for rank, c in enumerate(ranked, 1):
        line = (f"{rank:>2} {c['name']:<28} {c['n_done']:>5} {fmt(c['val_bleu'], c['val_bleu_std'], 11)} "
                f"{fmt(c['val_chrf'], c['val_chrf_std'], 11)} {fmt(c['greedy_val_bleu'])} {fmt(c['min_val_loss'], w=7)} "
                f"{c['best_epoch'] or 0:>2.0f}/{c['epochs_run'] or 0:<2.0f} {fmt(c['hours'], w=5)} "
                f"{fmt(c['val_distinct_hyp'], w=5)} {fmt(c['val_hyp_in_train'], w=5)}")
        if args.show_test:
            line += f" {fmt(c['test_bleu'], c['test_bleu_std'], 11)} {fmt(c['test_chrf'], c['test_chrf_std'], 11)}"
        print(line)
    pending = [c for c in configs if not c["n_done"]]
    if pending:
        print("\nnot finished: " + ", ".join(f"{c['name']} ({c['status']})" for c in pending))
    print("\ncolumns: greedy = best per-epoch greedy val BLEU; minLoss = lowest val loss (bytes for ByT5, subwords for "
          "Qwen: not comparable across backbones); ep = best/run epochs; dist = distinct val hypotheses / 279 "
          "(low = collapsed to a few sentences); inTr = val hypotheses that are verbatim training sentences")

    summary = {"ranked_by": "val beam BLEU, then val chrF", "configs": configs,
               "selected": ranked[0]["name"] if ranked else None}
    if ranked:
        w = ranked[0]
        print(f"\nSELECTED baseline (best on real val): {w['name']}  [{w['args']}]")
        kept = [p.name for p in sorted(root.glob("*")) if (p / "pose_encoder.pt").exists()]
        print(f"   weights on disk: {', '.join(kept) or 'none'} (the best single run; other runs are pruned unless "
              f"--keep_weights)")
        print(f"   val  BLEU {fmt(w['val_bleu'], w['val_bleu_std'], 0)}  chrF {fmt(w['val_chrf'], w['val_chrf_std'], 0)}")
        print(f"   test BLEU {fmt(w['test_bleu'], w['test_bleu_std'], 0)}  chrF {fmt(w['test_chrf'], w['test_chrf_std'], 0)}"
              f"   <- report this; train the synthetic model with the same flags")
        top = [c["name"].split("_")[0] for c in ranked[:args.top]]
        if len(ranked) > 1 and all(c["n_done"] < 3 for c in ranked[:args.top]):
            print(f"\nBLEU differences below ~1 point are within seed noise on 279 sentences. To confirm the choice, "
                  f"re-run the top {len(top)} with 2 more seeds and summarise again:")
            for s in (43, 44):
                print(f"   python -m lsc_slt.s2t.sweep submit --only {','.join(top)} --seed {s}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["name", "n_done", "val_bleu", "val_bleu_std", "val_chrf", "val_chrf_std", "test_bleu", "test_chrf",
            "greedy_val_bleu", "min_val_loss", "best_epoch", "epochs_run", "hours", "val_distinct_hyp",
            "val_hyp_in_train", "args"]
    with open(root / "summary.tsv", "w", encoding="utf-8") as f:
        f.write("rank\t" + "\t".join(cols) + "\n")
        for rank, c in enumerate(ranked, 1):
            f.write(f"{rank}\t" + "\t".join("" if c[k] is None else str(c[k]) for k in cols) + "\n")
    print(f"\n-> {root / 'summary.tsv'}, {root / 'summary.json'}")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_dir", default=BASE_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show the grid and rough GPU hours")
    p = sub.add_parser("check", help="parse every grid entry with s2t.args.parse_args (env-slt)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p = sub.add_parser("submit", help="sbatch a job array over the (unfinished) grid entries")
    p.add_argument("--only", default=None, help="comma-separated names or ids (b01,q03); default: whole grid")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="extra seeds -> <name>_seed<S>/ run dirs")
    p.add_argument("--concurrency", type=int, default=1, help="max array tasks running at once (0 = no limit)")
    p.add_argument("--print", action="store_true", help="print the sbatch command without submitting")
    p.add_argument("--keep_weights", action="store_true", help="keep every run's weights (~40 GB for the full grid)")
    p = sub.add_parser("run", help="train + evaluate one grid entry (called by the array task)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--index", type=int)
    g.add_argument("--name")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--force", action="store_true", help="retrain even if results.json exists")
    p.add_argument("--keep_weights", action="store_true", help="do not delete the weights of non-best runs")
    p = sub.add_parser("summary", help="rank finished runs on val")
    p.add_argument("--show_test", action="store_true", help="print test metrics of every run (reporting only)")
    p.add_argument("--top", type=int, default=3, help="configs suggested for seed replicates")
    args = ap.parse_args()
    validate_grid()
    rc = {"list": cmd_list, "check": cmd_check, "submit": cmd_submit, "run": cmd_run, "summary": cmd_summary}[args.cmd](args)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
