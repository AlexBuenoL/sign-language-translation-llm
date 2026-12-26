"""Sign2Text training: LSC 3D pose sequences + task prompt -> Catalan text (Qwen + LoRA, or ByT5).

Every option (backbones, pose encoders, synthetic-data merging, two-stage training, long runs and resume) is
documented in lsc_slt.s2t.args and printed by --help.

Usage (cluster):  sbatch slurm/s2t/train.sh --backbone qwen --pose_encoder conv1d_mlp --train_data real
Local check:      python -m lsc_slt.s2t.train --dry_run --backbone {byt5,qwen}
"""
import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path

import torch

from lsc_slt.s2t import data as sd, models as sm
from lsc_slt.s2t.args import lora_cfg, parse_args, pose_cfg
from lsc_slt.s2t.checkpoint import (
    DONE_FILE,
    STATE_DIR,
    check_init_compat,
    checkpoint_meta,
    find_resume_state,
    load_resume_state,
    reset_run_dir,
    resume_fingerprint,
    save_milestone,
    save_resume_state,
    set_rng_states,
)
from lsc_slt.s2t.evaluate import evaluate, evaluate_checkpoint, gen_kwargs_of, write_jsonl
from lsc_slt.s2t.loaders import load_split, load_train_set, make_loader, train_loader_for_epoch
from lsc_slt.s2t.metrics import SELECT_KEYS, output_stats
from lsc_slt.s2t.normalization import setup_standardization
from lsc_slt.s2t.optim import build_optimizer, total_train_steps, warmup_steps
from lsc_slt.s2t.runtime import autocast, quiet_http_logs, seed_all, setup_logging, to_device, use_bf16

logger = logging.getLogger("s2t")


def train(args: argparse.Namespace) -> dict | None:
    """Train; the val-best checkpoint goes to <out>/. Evaluation once per epoch (default) or every
    --eval_every_samples samples; after every evaluation the resume state is written to <out>/last/, so a job
    killed by the time limit continues where it stopped when the same command is run again. A finished run writes
    <out>/train_done.json and is skipped when re-run. -> the train_done dict (None if interrupted on purpose)."""
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = use_bf16(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    done_path = out / DONE_FILE
    if done_path.exists() and not args.no_resume:
        done = json.loads(done_path.read_text(encoding="utf-8"))
        logger.info(f"{out} already finished ({DONE_FILE}: {done.get('stop_reason')}, best at "
                    f"{(done.get('best_at') or {}).get('samples')} samples) -> not retrained (--no_resume retrains)")
        return done
    resume_dir = None if args.no_resume else find_resume_state(out)
    if resume_dir is None:
        reset_run_dir(out)
    logger.info(f"backbone={args.backbone} ({args.model_name}) pose_encoder={args.pose_encoder} "
                f"train_data={args.train_data} features={args.features} standardize={args.standardize} "
                f"device={device} bf16={bf16} -> {out}")
    logger.info(f"optimizer={args.optimizer} lr_schedule={args.lr_schedule} lr_pose={args.lr_pose:.1e} "
                f"lr_backbone={args.lr_backbone:.1e} wd={args.weight_decay} warmup={args.warmup_samples or args.warmup_ratio} "
                f"batch={args.batch_size}x{args.grad_accum} dropout={args.dropout} seed={args.seed} "
                f"select={args.select_metric} val decoding nr={args.val_no_repeat_ngram_size} "
                f"rp={args.val_repetition_penalty}")

    val_rows, test_rows = load_split(args, "val"), load_split(args, "test")
    init_cfg = check_init_compat(args) if args.init_from else None
    train_ds, composition = load_train_set(args, val_rows, test_rows)
    (out / "train_composition.json").write_text(json.dumps(composition, indent=2), encoding="utf-8")
    val_ds = sd.PoseTextDataset(val_rows, args.base_dir, args.max_pose_frames, name="val[real]",
                                features=args.features)
    val_loader = make_loader(val_ds, args.eval_batch_size, False, args)
    n_train = len(train_ds)
    fingerprint = resume_fingerprint(args, n_train)
    ck = load_resume_state(resume_dir, fingerprint) if resume_dir else None

    model = sm.build_s2t(args.backbone, args.model_name, pose_cfg(args), args.max_target_length, lora_cfg(args),
                         backbone_dtype=torch.bfloat16 if bf16 else torch.float32,
                         gradient_checkpointing=args.gradient_checkpointing)
    if ck:                                                # the interrupted run's weights (incl. Stage-2 init)
        sm.load_init_weights(model, resume_dir)
        run_meta = ck["state"]["run_meta"]
    else:
        init_summary = None
        if args.init_from:
            init_summary = sm.load_init_weights(model, args.init_from)
            logger.info(f"initialised from {args.init_from} (epoch {init_cfg.get('epoch')}, val BLEU "
                        f"{(init_cfg.get('val_metrics') or {}).get('bleu')}): {init_summary}")
        run_meta = {"train_composition": composition, "init_summary": init_summary, "norm_stats": None}
    model = model.to(device)
    if args.standardize:                                  # training data only: val/test never leak into the stats
        if ck:                                            # never recomputed on resume: the run's own norm_stats.pt
            mean, std, _ = sm.load_norm_stats(out)
            pe = model.pose_encoder
            assert torch.equal(pe.feat_mean.cpu(), mean) and torch.equal(pe.feat_std.cpu(), std), \
                f"{out / sm.NORM_STATS} != the resume state's pose encoder buffers"
        else:
            run_meta["norm_stats"] = setup_standardization(args, model, train_ds, out)
    n_pose = sum(p.numel() for p in model.pose_encoder.parameters())
    n_bb = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    logger.info(f"trainable params: pose encoder {n_pose / 1e6:.2f}M, backbone {n_bb / 1e6:.2f}M")

    total, n_epochs, max_samples = total_train_steps(args, n_train)
    opt, sched = build_optimizer(args, model, total)
    trainable = [p for g in opt.param_groups for p in g["params"]]
    nb = math.ceil(n_train / args.batch_size)             # micro-batches per epoch
    sample_mode = args.eval_every_samples > 0
    val_gen = gen_kwargs_of(args.val_no_repeat_ngram_size, args.val_repetition_penalty)
    milestones = sorted(set(args.save_at_samples))
    log_path = out / "train_log.jsonl"
    if ck:
        st = ck["state"]
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        set_rng_states(ck["rng"])
        kept = [ln for ln in log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and json.loads(ln).get("samples", 0) <= st["samples"]] if log_path.exists() else []
        log_path.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")   # drop evals after the state
        st["resumes"] = st.get("resumes", 0) + 1
        logger.info(f"RESUMED from {resume_dir}: epoch {st['epoch']} micro-batch {st['batch']}/{nb}, step "
                    f"{st['step']}/{total}, {st['samples']:,}/{max_samples:,} samples, {st['n_evals']} evals, best "
                    f"{st['best_at']}, {st['bad_evals']} evals without improvement")
    else:
        st = {"epoch": 1, "batch": 0, "step": 0, "samples": 0, "best": None, "best_at": None, "bad_evals": 0,
              "n_evals": 0, "next_eval": args.eval_every_samples, "milestones_done": [], "train_seconds": 0.0,
              "fingerprint": fingerprint, "run_meta": run_meta, "resumes": 0}
        log_path.write_text("", encoding="utf-8")
    logger.info(f"plan: {n_train:,} rows/epoch, up to {n_epochs} epochs = {max_samples:,} samples = {total:,} steps "
                f"(warmup {warmup_steps(args, total)}); evaluation "
                + (f"every {args.eval_every_samples:,} samples, patience {args.patience} evals, min "
                   f"{args.min_train_samples:,} samples" if sample_mode else
                   f"every epoch, patience {args.patience}, min epoch {args.min_epochs}")
                + (f"; milestones {milestones}" if milestones else ""))

    stop_reason, interrupted = None, False
    t_mark, run_loss, n_loss = time.time(), 0.0, 0
    while stop_reason is None and st["epoch"] <= n_epochs:
        epoch = st["epoch"]
        loader = train_loader_for_epoch(train_ds, args, epoch, st["batch"])
        model.train()
        opt.zero_grad(set_to_none=True)
        i = st["batch"]
        for batch in loader:
            poses, mask = to_device(batch, device)
            with autocast(device, bf16):
                loss, _ = model(poses, mask, batch["texts"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} micro-batch {i}: {loss.item()}")
            (loss / args.grad_accum).backward()
            run_loss, n_loss = run_loss + loss.item(), n_loss + 1
            st["samples"] += len(batch["texts"])
            i += 1
            if i % args.grad_accum and i != nb:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            st["step"] += 1
            epoch_done = i == nb
            st["epoch"], st["batch"] = (epoch + 1, 0) if epoch_done else (epoch, i)   # where a resume continues
            if st["step"] % args.log_every == 0:
                logger.info(f"epoch {epoch} step {st['step']}/{total} samples {st['samples']:,} loss "
                            f"{run_loss / max(1, n_loss):.4f} lr_pose {sched.get_last_lr()[0]:.2e}")
            finished = st["samples"] >= max_samples
            due_ms = [m for m in milestones if m not in st["milestones_done"] and st["samples"] >= m]
            epoch_ms = args.save_epoch_ends and epoch_done
            due_eval = (st["samples"] >= st["next_eval"] or finished) if sample_mode else epoch_done
            if not (due_eval or due_ms or epoch_ms):
                continue

            # ---- evaluation on the real val split (every evaluation counts for --patience)
            val, rows = evaluate(model, val_loader, device, bf16, args.num_beams, gen_kwargs=val_gen)
            val.update(output_stats(rows))
            key = SELECT_KEYS[args.select_metric](val)
            improved = st["best"] is None or key > tuple(st["best"])
            st["n_evals"] += 1
            st["train_seconds"] += time.time() - t_mark
            names = [f"samples_{m}" for m in due_ms] + ([f"epoch_{epoch}"] if epoch_ms else [])
            rec = {"epoch": epoch, "epoch_float": round(st["samples"] / n_train, 4), "step": st["step"],
                   "samples": st["samples"], "train_loss": round(run_loss / max(1, n_loss), 5),
                   **{f"val_{k}": v for k, v in val.items()}, "improved": improved,
                   "lr_pose": float(sched.get_last_lr()[0]), "minutes": round((time.time() - t_mark) / 60, 2),
                   "hours_total": round(st["train_seconds"] / 3600, 3), **({"milestones": names} if names else {})}
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"eval {st['n_evals']} (epoch {epoch}, {st['samples']:,} samples): train_loss "
                        f"{rec['train_loss']:.4f} | val loss {val['loss']:.4f} BLEU {val['bleu']:.2f} chrF "
                        f"{val['chrf']:.2f} looped {val['looped']} (beams={args.num_beams}, nr="
                        f"{args.val_no_repeat_ngram_size}){' *best*' if improved else ''}")
            for r in rows[:3]:
                logger.info(f"   ref: {r['ref']}\n   hyp: {r['hyp']}")
            here = {"epoch": epoch, "samples": st["samples"], "step": st["step"]}
            meta = checkpoint_meta(args, {**here, "val_metrics": val, "select_metric": args.select_metric,
                                          **run_meta})
            if improved:
                st["best"], st["best_at"], st["bad_evals"] = list(key), {**here, "val": val}, 0
                sm.save_s2t(model, out, meta)
                write_jsonl(out / "val_predictions.jsonl", rows)
            else:
                st["bad_evals"] += 1
            for name in names:
                d = save_milestone(model, out, name, meta, args.standardize)
                write_jsonl(d / "val_predictions.jsonl", rows)
                logger.info(f"milestone checkpoint -> {d}")
            st["milestones_done"] += due_ms
            if sample_mode:
                st["next_eval"] = (st["samples"] // args.eval_every_samples + 1) * args.eval_every_samples
            can_stop = st["samples"] >= args.min_train_samples and (sample_mode or epoch >= args.min_epochs)
            if st["bad_evals"] >= args.patience and can_stop:
                stop_reason = (f"early stopping: {st['bad_evals']} evaluations without improvement (best at "
                               f"{st['best_at']['samples']:,} samples)")
            elif finished:
                stop_reason = f"planned length reached ({max_samples:,} samples)"
            save_resume_state(out, model, opt, sched, st, meta)
            if stop_reason is None and args.debug_stop_after_samples and st["samples"] >= args.debug_stop_after_samples:
                stop_reason, interrupted = "debug_stop_after_samples", True
            t_mark, run_loss, n_loss = time.time(), 0.0, 0
            model.train()
            if stop_reason:
                break
    if stop_reason is None:
        stop_reason = f"planned length reached ({max_samples:,} samples)"
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if interrupted:
        logger.info(f"stopped on purpose after {st['samples']:,} samples (resume state in {out / STATE_DIR})")
        return None
    done = {"stop_reason": stop_reason, "select_metric": args.select_metric, "best_key": st["best"],
            "best_at": st["best_at"], "samples_seen": st["samples"], "steps": st["step"], "evals": st["n_evals"],
            "epochs_planned": n_epochs, "max_samples": max_samples, "n_train": n_train,
            "train_hours": round(st["train_seconds"] / 3600, 3), "resumes": st.get("resumes", 0),
            "milestones": st["milestones_done"]}
    done_path.write_text(json.dumps(done, indent=2), encoding="utf-8")
    b = st["best_at"]
    logger.info(f"{stop_reason}. Best ({args.select_metric}) at epoch {b['epoch']} / {b['samples']:,} samples: BLEU "
                f"{b['val']['bleu']:.2f} chrF {b['val']['chrf']:.2f} loss {b['val']['loss']:.4f} -> {out}")
    return done


def final_eval(args: argparse.Namespace) -> dict:
    """Reload the best checkpoint; decode val (+ test) with --final_num_beams -> results.json + predictions."""
    return evaluate_checkpoint(args.output_dir, args.base_dir, ["val", "test"] if args.eval_test else ["val"],
                               args.final_num_beams, args.eval_batch_size, args.num_workers, args.seed, args.no_bf16,
                               max_samples=args.max_samples)


def main() -> None:
    setup_logging()
    args = parse_args()
    quiet_http_logs()
    if args.dry_run:
        from lsc_slt.s2t.dry_run import dry_run  # imports this module
        dry_run(args)
        return
    if not args.eval_only and train(args) is None:
        return                                            # --debug_stop_after_samples: interrupted on purpose
    if args.eval_only or (not args.no_final_eval and (args.eval_test or args.final_num_beams != args.num_beams)):
        final_eval(args)


if __name__ == "__main__":
    main()
