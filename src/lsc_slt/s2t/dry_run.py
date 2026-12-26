"""Dry-run checks of the Sign2Text code on synthetic poses with a tiny random backbone (CPU).

dry_run_one() checks one pose encoder x feature mode (shapes, masks, standardization, loss masking, 2 optimisation
steps, decoding options, checkpoint round trip). dry_run_pipeline() runs merging, two-stage training, resume,
milestones and evaluation end to end on fake manifests. Run with `python -m lsc_slt.s2t.train --dry_run`.
"""
import argparse
import contextlib
import gc
import json
import logging
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from lsc_slt.s2t import data as sd, evaluate as ev, models as sm
from lsc_slt.s2t.args import lora_cfg, parse_args, pose_cfg
from lsc_slt.s2t.checkpoint import DONE_FILE, MILESTONE_DIR, STATE_DIR, STATE_FILE, check_init_compat, checkpoint_meta
from lsc_slt.s2t.evaluate import DECODING_GRID
from lsc_slt.s2t.metrics import text_metrics
from lsc_slt.s2t.normalization import apply_feature_stats
from lsc_slt.s2t.optim import build_optimizer
from lsc_slt.s2t.runtime import autocast, seed_all, to_device, use_bf16
from lsc_slt.s2t.train import train

logger = logging.getLogger("s2t")


@contextlib.contextmanager
def strict_fp32() -> Iterator[None]:
    """Disable TF32 (cuDNN convs use it by default on Ampere+: ~1e-3 relative error) for exact-ish comparisons."""
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


def synthetic_poses(rng: np.random.Generator, B: int = 2, T: int = 64) -> np.ndarray:
    """(B, T, 76, 3) raw-unit skeletons (shoulders ~0.25 apart, hips below) with random motion."""
    x = 0.5 + 0.05 * rng.standard_normal((B, T, sd.N_KP, 3)).astype(np.float32)
    x[:, :, 3, 0] -= 0.125      # left shoulder   (POSE_NAMES order: nose, l/r ear, l/r shoulder, ..., l/r hip)
    x[:, :, 4, 0] += 0.125      # right shoulder
    x[:, :, 9:11, 1] += 0.5     # hips lower in the image
    return x


def check_relative_features(raw: np.ndarray, max_frames: int) -> None:
    """relative_features(): pose block untouched, hands / face in their own units, degenerate blocks -> 0."""
    can = sd.prepare_pose(raw, max_frames, "canonical").reshape(-1, 76, 3)
    rel = sd.prepare_pose(raw, max_frames, "relative").reshape(-1, 76, 3)
    assert np.array_equal(rel[:, :11], can[:, :11]), "pose block must stay canonical"
    for sl in sd.HANDS:
        h = rel[:, sl]
        assert (h[:, sd.HAND_WRIST] == 0).all(), "hand lm0 must be the origin"
        size = np.median(np.linalg.norm(h[:, sd.HAND_MIDDLE_MCP] - h[:, sd.HAND_WRIST], axis=-1))
        assert abs(size - 1) < 1e-4, f"hand size {size}"
    f = rel[:, sd.FACE]
    eye = np.median(np.linalg.norm(f[:, sd.FACE_EYE_OUTER[0]] - f[:, sd.FACE_EYE_OUTER[1]], axis=-1))
    assert abs(eye - 1) < 1e-4, f"eye distance {eye}"
    lost = raw.copy()
    lost[:, sd.HANDS[0]] = lost[:, 7:8]                              # left hand never seen: collapsed onto the wrist
    lost[:, sd.FACE] = lost[:, 0:1]                                  # face never seen: at the nose
    rel_lost = sd.prepare_pose(lost, max_frames, "relative").reshape(-1, 76, 3)
    assert np.isfinite(rel_lost).all() and (rel_lost[:, sd.HANDS[0]] == 0).all() and (rel_lost[:, sd.FACE] == 0).all()
    assert np.array_equal(rel_lost[:, sd.HANDS[1]], rel[:, sd.HANDS[1]]), "other blocks must be unaffected"


def _strip_special(seq, model):
    """Generated ids of one row -> the real tokens (drop the ByT5 decoder start, cut at eos / padding)."""
    special = {model.tokenizer.eos_token_id, model.tokenizer.pad_token_id, getattr(model, "eos_id", None)}
    out = list(seq)
    if model.kind == "byt5" and out and out[0] == model.tokenizer.pad_token_id:
        out = out[1:]
    for i, t in enumerate(out):
        if t in special:
            return out[:i]
    return out


def check_decoding_options(model: sm.S2TBase, poses: torch.Tensor, mask: torch.Tensor, device: torch.device, bf16: bool,
                           greedy: list[str], tag: str) -> None:
    """Default decoding is unchanged; no_repeat_ngram_size N leaves no repeated token N-gram; repetition_penalty runs."""
    with torch.no_grad(), autocast(device, bf16):
        same = model.generate(poses, mask, num_beams=1, max_new_tokens=8, no_repeat_ngram_size=0,
                              repetition_penalty=1.0)
        free, free_ids = model.generate(poses, mask, num_beams=1, max_new_tokens=32, return_ids=True)
        _, ids = model.generate(poses, mask, num_beams=2, max_new_tokens=32, no_repeat_ngram_size=2, return_ids=True)
        model.generate(poses, mask, num_beams=2, max_new_tokens=8, repetition_penalty=1.2)
    assert same == greedy, "explicit default decoding options changed the output"
    reps_free = 0
    for row_free, row in zip(free_ids.tolist(), ids.tolist()):
        tf, t = _strip_special(row_free, model), _strip_special(row, model)
        bigrams = list(zip(t, t[1:]))
        assert len(bigrams) == len(set(bigrams)), f"repeated bigram despite no_repeat_ngram_size=2: {t}"
        reps_free += len(list(zip(tf, tf[1:]))) - len(set(zip(tf, tf[1:])))
    logger.info(f"{tag} decoding options ok: default unchanged, no_repeat_ngram_size=2 -> no repeated token bigram "
                f"(plain greedy repeated {reps_free}), repetition_penalty runs")


def dry_run_one(args: argparse.Namespace, pose_encoder: str, features: str, standardize: bool, model_dir: str,
                device: torch.device, bf16: bool, tmp: str) -> None:
    """All single-model checks for one pose encoder x feature mode: data, encoder, loss masking, 2 train steps,
    decoding, reload."""
    seed_all(args.seed)
    rng = np.random.default_rng(0)
    raw = synthetic_poses(rng)                                       # (2, 64, 76, 3)
    assert raw.shape == (2, 64, 76, 3)
    lengths = [64, 41]                                               # 2nd sequence padded -> exercises masks
    texts = ["Et fa mal el cap?", "Ara farem una exploració, pots estirar-te a la llitera."]
    if features == "relative":
        check_relative_features(raw[0], args.max_pose_frames)
    ds = sd.PoseTextDataset.from_arrays([raw[0], raw[1, :lengths[1]]], texts, args.max_pose_frames,
                                        features=features)
    batch = sd.collate_s2t([ds[0], ds[1]])
    poses, mask = to_device(batch, device)
    assert poses.shape == (2, 64, sd.FEAT_DIM) and poses.dtype == torch.float32, poses.shape
    assert mask.dtype == torch.bool and mask.sum(1).tolist() == lengths
    assert torch.isfinite(poses).all() and (poses[1, lengths[1]:] == 0).all()
    canon = poses[0].reshape(-1, 76, 3).cpu().numpy()                # pose block (both modes): hips 0, shoulders 1
    assert np.allclose(np.median(0.5 * (canon[:, 9] + canon[:, 10]), 0), 0, atol=1e-5)
    assert abs(np.median(np.linalg.norm(canon[:, 3] - canon[:, 4], axis=-1)) - 1) < 1e-4
    capped = sd.prepare_pose(synthetic_poses(rng, 1, 700)[0], args.max_pose_frames)
    assert capped.shape == (args.max_pose_frames, sd.FEAT_DIM), capped.shape

    model = sm.build_s2t(args.backbone, model_dir, pose_cfg(args, pose_encoder, standardize), args.max_target_length,
                         lora_cfg(args), backbone_dtype=torch.bfloat16 if bf16 else torch.float32,
                         gradient_checkpointing=args.gradient_checkpointing).to(device)
    pe = model.pose_encoder
    tag = f"[{args.backbone}/{pose_encoder}/{features}{'+std' if standardize else ''}]"

    # --- standardization: stats from the "training" data, z-scored valid frames, padding kept at 0
    if standardize:
        mean, std, info = apply_feature_stats(model, ds)
        assert info["n_positions"] == len(ds) and not info["sampled"]
        assert mean.shape == std.shape == (sd.FEAT_DIM,) and (std >= sd.STD_FLOOR).all()
        with torch.no_grad():
            z = pe._normalize(poses, mask)
        valid = z[mask]                                              # (sum of lengths, 228)
        assert valid.mean(0).abs().max() < 1e-4, "standardized train frames must have mean 0"
        assert (z[~mask] == 0).all(), "padded frames must stay 0 after standardization"
        logger.info(f"{tag} standardization ok: |mean| {valid.mean(0).abs().max():.1e}, "
                    f"std range {valid.std(0).min():.3f}..{valid.std(0).max():.3f} (constant dims -> 0)")
    else:
        assert not hasattr(pe, "feat_mean"), "no standardization buffers without --standardize"

    # --- pose encoder: output lengths + padding invariance
    model.eval()
    with torch.no_grad(), strict_fp32():
        h, hm = pe(poses, mask)
        exp = sm.pose_out_lengths(pe.config, torch.tensor(lengths)).tolist()
        assert hm.sum(1).tolist() == exp, (hm.sum(1).tolist(), exp)
        assert h.shape[:2] == hm.shape and h.size(-1) == pe.config["d_model"]
        assert (h[~hm] == 0).all(), "padded encoder outputs must be zero"
        h1, _ = pe(poses[1:, :lengths[1]], mask[1:, :lengths[1]])
        diff = (h[1, :exp[1]] - h1[0, :exp[1]]).abs().max().item()
        tol = 1e-4 if device.type == "cuda" else 1e-5     # different cuDNN algorithms per length: fp32 rounding only
        assert diff < tol, f"encoder output depends on batch padding (max diff {diff:.2e} >= {tol:.0e})"
    logger.info(f"{tag} pose encoder: (2, 64, 228) -> {tuple(h.shape)}, valid lengths {exp} (padding-invariant, max diff {diff:.1e})")

    # --- loss masking + batch invariance of the per-sample target logits
    with torch.no_grad(), autocast(device, bf16):
        loss, ex = model(poses, mask, texts)
        _, ex1 = model(poses[1:, :lengths[1]], mask[1:, :lengths[1]], texts[1:])
    labels = ex["labels"]
    assert torch.isfinite(loss), loss
    if args.backbone == "qwen":
        ctx = ex["ctx_lens"]
        n_pre, n_suf = model.prefix_ids.numel(), model.suffix_ids.numel()
        assert ctx == [n_pre + n + n_suf for n in exp], (ctx, exp)
        for i, t in enumerate(ex["target_ids"]):
            assert (labels[i, :ctx[i]] == -100).all(), "prompt/pose positions must be ignored"
            assert labels[i, ctx[i]:ctx[i] + len(t)].tolist() == t and (labels[i, ctx[i] + len(t):] == -100).all()
            assert t[-1] == model.eos_id and ex["attention_mask"][i].sum().item() == ctx[i] + len(t)
            assert model.tokenizer.decode(t[:-1]) == texts[i], model.tokenizer.decode(t[:-1])
        assert (labels != -100).sum().item() == sum(len(t) for t in ex["target_ids"])
        n0 = ctx[1] + len(ex["target_ids"][1])                       # sample 1 alone vs. inside the batch
        a, b = ex["logits"][1, ctx[1] - 1:n0 - 1].float(), ex1["logits"][0, ctx[1] - 1:n0 - 1].float()
        logger.info(f"{tag} prompt prefix {n_pre} + pose {exp} + suffix {n_suf} tokens; loss on "
                    f"{(labels != -100).sum().item()} target tokens only")
    else:
        n_prompt = model.prompt_ids.numel()
        assert ex["attention_mask"].sum(1).tolist() == [n_prompt + n for n in exp]
        dec = model.tokenizer.batch_decode(labels.masked_fill(labels == -100, model.tokenizer.pad_token_id),
                                           skip_special_tokens=True)
        assert dec == texts, dec
        n1 = (labels[1] != -100).sum().item()
        assert labels[1, n1 - 1].item() == model.tokenizer.eos_token_id
        a, b = ex["logits"][1, :n1].float(), ex1["logits"][0, :n1].float()
        logger.info(f"{tag} encoder input = prompt {n_prompt} + pose {exp}; labels end with </s>, padding = -100")
    if bf16:     # bf16 kernels differ slightly with sequence length: require the same predictions, ~same logits
        agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        assert agree >= 0.9 and (a - b).abs().mean() < 0.1, f"padding changes predictions ({agree:.2f} agree)"
    else:
        assert torch.allclose(a, b, atol=1e-4), f"target logits depend on batch padding (max diff {(a - b).abs().max()})"

    # --- 2 optimisation steps: gradients reach the pose encoder and the trainable backbone params only
    model.train()
    opt, sched = build_optimizer(args, model, 2)               # --optimizer / --lr_schedule as on the cluster
    before = {k: v.detach().clone() for k, v in pe.state_dict().items()}
    for step in range(2):
        with autocast(device, bf16):
            loss, _ = model(poses, mask, texts)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pe.parameters()), "pose encoder grads"
        trainable = [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad]
        assert trainable and all(p.grad is not None for _, p in trainable), "backbone grads missing"
        frozen = [n for n, p in model.backbone.named_parameters() if not p.requires_grad]
        if args.backbone == "qwen":
            assert all("lora_" in n for n, _ in trainable), "only LoRA weights may train"
            assert all(p.dtype == torch.float32 for _, p in trainable), "LoRA weights must be fp32"
            assert frozen
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.max_grad_norm)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        logger.info(f"{tag} train step {step + 1}: loss {loss.item():.4f}")
    assert any(not torch.equal(before[k], v) for k, v in pe.state_dict().items()), "pose encoder did not update"
    n_tr = sum(p.numel() for _, p in trainable)
    logger.info(f"{tag} trainable backbone params {n_tr:,} ({len(frozen)} frozen tensors)")

    # --- generation (greedy + beam) and metrics
    model.eval()
    with torch.no_grad(), autocast(device, bf16):
        greedy = model.generate(poses, mask, num_beams=1, max_new_tokens=8)
        beam = model.generate(poses, mask, num_beams=2, max_new_tokens=8)
    assert len(greedy) == len(beam) == 2 and all(isinstance(s, str) for s in greedy + beam)
    check_decoding_options(model, poses, mask, device, bf16, greedy, tag)
    m = text_metrics(greedy, texts)
    logger.info(f"{tag} generate ok (random weights -> noise): greedy {greedy!r} | metrics {m}")

    # --- checkpoint round trip
    ck = Path(tmp) / f"ck_{args.backbone}_{pose_encoder}_{features}"
    meta = checkpoint_meta(args, {"epoch": 0, "features": features, "standardize": standardize})
    meta["base_model"] = model_dir
    sm.save_s2t(model, ck, meta)
    with torch.no_grad(), autocast(device, bf16):
        l0 = model(poses, mask, texts)[0].float().item()
    pe_state = {k: v.detach().cpu().clone() for k, v in pe.state_dict().items()}
    del model, pe, opt, sched                        # free the backbone before reloading (one 3B copy on a 16 GB GPU)
    gc.collect()
    torch.cuda.empty_cache()
    re_model, cfg = sm.load_s2t(ck, backbone_dtype=torch.bfloat16 if bf16 else torch.float32, device=device)
    assert ("feat_mean" in pe_state) == standardize and cfg["features"] == features
    for k, v in pe_state.items():
        assert torch.equal(v, re_model.pose_encoder.state_dict()[k].cpu()), f"pose encoder mismatch {k}"
    with torch.no_grad(), autocast(device, bf16):
        assert re_model.generate(poses, mask, num_beams=1, max_new_tokens=8) == greedy, "reloaded model differs"
        l1 = re_model(poses, mask, texts)[0].float().item()
    assert abs(l0 - l1) < (1e-2 if bf16 else 1e-5), f"reloaded loss differs: {l0} vs {l1}"
    logger.info(f"{tag} checkpoint save/reload ok (loss {l0:.4f} == {l1:.4f}): {sorted(p.name for p in ck.iterdir())}")
    del re_model
    gc.collect()
    torch.cuda.empty_cache()


def check_composition() -> None:
    """compose_train_rows at the real sizes (2,228 LSC-UPF train rows, 50,000 MedDialog rows); no files."""
    real = [{"sentence_idx": i, "pose_path": f"r/{i}.npy", "ca": f"r{i}"} for i in range(2228)]
    synth = [{"sentence_idx": -1 - i, "pose_path": f"s/{i}.npy", "ca": f"s{i}"} for i in range(50000)]
    is_real = lambda r: r["sentence_idx"] >= 0
    # real only (the baseline): unchanged, one position per row
    rows, index, info = sd.compose_train_rows(real, [], 1)
    assert rows == real and index == list(range(2228)) and info["n_total"] == 2228
    # --real_upsample 0: synthetic-only pre-training
    rows, index, info = sd.compose_train_rows(real, synth, 0)
    assert len(index) == 50000 and not any(is_real(rows[j]) for j in index) and info["n_real_positions"] == 0
    rows, index, _ = sd.compose_train_rows(real, synth, 0, max_total=20000)
    assert len(index) == len(set(index)) == 20000 and not any(is_real(rows[j]) for j in index)
    small, big = (sd.compose_train_rows(real, synth, 0, max_total=n, subset="prefix")[0] for n in (10000, 20000))
    assert small == synth[:10000] and big == synth[:20000], "prefix subsets must be the nested manifest prefixes"
    # --real_upsample 5 --max_total_train 50000: 11,140 real positions (each sentence 5x) + 38,860 synthetic
    rows, index, info = sd.compose_train_rows(real, synth, 5, max_total=50000)
    n_real = sum(is_real(rows[j]) for j in index)
    counts = np.bincount([j for j in index if is_real(rows[j])], minlength=2228)
    syn = [rows[j]["sentence_idx"] for j in index if not is_real(rows[j])]
    assert len(index) == 50000 and n_real == 11140 and (counts == 5).all(), (len(index), n_real)
    assert len(syn) == len(set(syn)) == 38860 and info["real_fraction"] == round(11140 / 50000, 4)
    assert len(rows) == 2228 + 38860, "upsampled rows must not be duplicated in memory"
    rows2, index2, _ = sd.compose_train_rows(real, synth, 5, max_total=50000)
    assert rows2 == rows and index2 == index, "synthetic subset must be deterministic"
    _, _, info = sd.compose_train_rows(real, synth[:100], 5, max_total=50000)          # not enough synthetic rows
    assert info["n_total"] == 11240
    for bad in ((real, [], 0, None), (real, synth, 5, 10000), (real, synth, -1, None)):
        try:
            sd.compose_train_rows(*bad)
        except ValueError:
            continue
        raise AssertionError(f"compose_train_rows accepted {bad[2:]}")
    logger.info("[pipeline] composition ok: real x1 = 2,228; upsample 0 -> 50,000 synthetic only; upsample 5 + "
                "max_total 50,000 -> 11,140 real (5 x 2,228) + 38,860 synthetic (seeded, deterministic)")


def check_streaming_stats(rng: np.random.Generator) -> None:
    """feature_stats: streaming == np.mean / np.std over the concatenated frames (with repeats), sampling cap."""
    arrays = [synthetic_poses(rng, 1, int(T))[0] for T in rng.integers(20, 90, size=7)]
    ds = sd.PoseTextDataset.from_arrays(arrays, [f"t{i}" for i in range(7)], features="relative")
    ds.index = [0, 1, 2, 3, 4, 5, 6, 0, 0, 3]                         # upsampled positions count once per position
    X = np.concatenate([ds.items[j]["poses"] for j in ds.index]).astype(np.float64)
    mean, std, info = sd.feature_stats(ds)
    assert np.allclose(mean, X.mean(0), atol=1e-5) and np.allclose(std, np.maximum(X.std(0), sd.STD_FLOOR), atol=1e-5)
    assert info["n_positions"] == 10 and info["n_unique_sequences"] == 7 and info["n_frames"] == len(X)
    _, _, info = sd.feature_stats(ds, max_sequences=4, seed=1)
    assert info["sampled"] and info["n_positions"] == 4
    logger.info("[pipeline] streaming standardization stats == concatenated mean/std (incl. upsampled repeats); "
                "sampling cap ok")


def write_fake_base(base: Path, rng: np.random.Generator) -> tuple[dict[str, list[dict]], list[dict]]:
    """Fake <base>/data manifests + .npy: real train / val / test (raw units) and two overlapping synthetic manifests
    whose motion is 3x larger (different standardization stats than the real data)."""
    texts = ["Et fa mal el cap?", "Has pres la medicació avui?", "Respira fons.", "On et fa mal?",
             "Tens febre des de fa dies?", "Torna d'aquí a una setmana."]

    def make(kind, n, idx0, split, amp=1.0, text_of=None):
        rows = []
        for i in range(n):
            T = int(rng.integers(24, 80))
            x = synthetic_poses(rng, 1, T)[0]
            x = 0.5 + amp * (x - 0.5)
            rel = f"data/poses/{kind}/{i}.npy"
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            np.save(base / rel, x.astype(np.float32))
            idx = idx0 + i if idx0 >= 0 else idx0 - i
            rows.append({"sentence_idx": idx, "ca": text_of(i) if text_of else texts[i % len(texts)] + f" {kind}{i}",
                         "pose_path": rel, "num_frames": T, "split": split})
        return rows

    real = {"train": make("train", 6, 0, "train"), "val": make("val", 3, 100, "val"),
            "test": make("test", 3, 200, "test")}
    synth = make("synth", 20, -1, "train", amp=3.0)
    synth[7]["ca"] = real["test"][1]["ca"].upper()               # verbatim test sentence -> must be dropped
    (base / "data").mkdir(exist_ok=True)
    for split, rows in real.items():
        (base / f"data/{split}_gt_poses.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (base / "data/fake_synth_a.json").write_text(json.dumps(synth[:14], ensure_ascii=False), encoding="utf-8")
    (base / "data/fake_synth_b.json").write_text(json.dumps(synth[10:], ensure_ascii=False), encoding="utf-8")
    return real, synth                                            # b repeats 4 rows of a


def _log_records(run_dir):
    drop = ("minutes", "hours_total")
    return [{k: v for k, v in json.loads(ln).items() if k not in drop}
            for ln in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


def _trained_tensors(ck_dir):
    """pose encoder state + LoRA adapter tensors of a save_s2t() directory."""
    from peft import load_peft_weights
    out = {f"pe.{k}": v for k, v in torch.load(ck_dir / "pose_encoder.pt", map_location="cpu")["state_dict"].items()}
    if (ck_dir / "lora_adapter").exists():
        out.update({f"lora.{k}": v for k, v in load_peft_weights(str(ck_dir / "lora_adapter"), device="cpu").items()})
    return out


def check_long_run(args: argparse.Namespace, base: Path, common: list[str], synth_flags: list[str]) -> None:
    """Long-run machinery on fake data: sample-based evaluation, milestones (usable with --init_from), nr3-guarded val
    decoding, chrF selection, warmup_samples + constant lr, prefix subsets; an interrupted run resumed with the same
    command ends bit-identical to the uninterrupted one; changed settings are refused; a finished run is skipped."""
    models = base / "models"
    long = common + synth_flags + ["--real_upsample", "0", "--extra_subset", "prefix", "--max_total_train", "15",
                                   "--batch_size", "2", "--grad_accum", "2", "--eval_every_samples", "8",
                                   "--max_train_samples", "40", "--save_at_samples", "12", "24",
                                   "--select_metric", "chrf", "--val_no_repeat_ngram_size", "3",
                                   "--lr_schedule", "constant", "--warmup_samples", "8", "--patience", "100"]
    a = parse_args(long + ["--run_name", "long_a"])
    done = train(a)
    ra = models / "long_a"
    recs = _log_records(ra)
    # 15 rows, micro-batch 2, accum 2 -> steps of 4 samples (3 at each epoch end): 4 8 12 15 | 19 23 27 30 | 34 38 42
    assert [r["samples"] for r in recs] == [8, 12, 19, 27, 34, 42], [r["samples"] for r in recs]
    assert [r.get("milestones") for r in recs] == [None, ["samples_12"], None, ["samples_24"], None, None]
    assert all(abs(r["lr_pose"] - a.lr_pose) < 1e-12 for r in recs), "constant lr after 2 warmup steps"
    assert all("val_looped" in r and "val_chrf" in r for r in recs)
    assert done["samples_seen"] == 42 and done["steps"] == 11 and done["evals"] == 6 and done["epochs_planned"] == 3
    best = max(recs, key=lambda r: (r["val_chrf"], r["val_bleu"], -r["val_loss"]))
    assert done["best_at"]["samples"] == best["samples"], "selection must follow --select_metric chrf"
    comp = json.loads((ra / "train_composition.json").read_text(encoding="utf-8"))
    assert comp["n_extra"] == 15 and comp["extra_subset"] == "prefix" and comp["n_extra_available"] == 19, comp
    for m in ("samples_12", "samples_24"):
        d = ra / MILESTONE_DIR / m
        cfg = json.loads((d / "s2t_config.json").read_text(encoding="utf-8"))
        assert (d / sm.NORM_STATS).exists() and (d / "val_predictions.jsonl").exists() and "val_metrics" in cfg
    assert json.loads((ra / MILESTONE_DIR / "samples_24/s2t_config.json").read_text())["samples"] == 27
    # interrupted after the first resume-state save at >= 20 samples (the evaluation at 27), then resumed
    b_args = long + ["--run_name", "long_b"]
    assert train(parse_args(b_args + ["--debug_stop_after_samples", "20"])) is None
    rb = models / "long_b"
    assert not (rb / DONE_FILE).exists() and (rb / STATE_DIR / STATE_FILE).exists()
    assert [r["samples"] for r in _log_records(rb)] == [8, 12, 19, 27]
    with open(rb / "train_log.jsonl", "a", encoding="utf-8") as f:            # an evaluation logged after the state
        f.write(json.dumps({"samples": 30, "val_bleu": -1}) + "\n")
    try:
        train(parse_args(b_args + ["--lr_pose", "2e-4"]))
    except ValueError as e:
        logger.info(f"[pipeline] resume with changed settings refused: {str(e)[:110]}...")
    else:
        raise AssertionError("resume accepted a changed --lr_pose")
    done_b = train(parse_args(b_args))
    assert done_b["resumes"] == 1 and done_b["samples_seen"] == 42 and done_b["best_at"] == done["best_at"]
    assert _log_records(rb) == recs, "resumed run's evaluations differ from the uninterrupted run"
    for sub in (STATE_DIR, f"{MILESTONE_DIR}/samples_24", "."):
        ta, tb = _trained_tensors(ra / sub), _trained_tensors(rb / sub)
        assert ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta), f"{sub}: weights differ"
    before = (rb / "train_log.jsonl").read_bytes()
    assert train(parse_args(b_args))["samples_seen"] == 42 and (rb / "train_log.jsonl").read_bytes() == before
    # a milestone is a complete Stage-1 checkpoint for --init_from
    a2 = parse_args(common + ["--run_name", "from_milestone", "--init_from", f"models/long_a/{MILESTONE_DIR}/samples_12"])
    check_init_compat(a2)
    fresh = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    sm.load_init_weights(fresh, a2.init_from)
    ms = _trained_tensors(Path(a2.init_from))
    assert all(torch.equal(v.cpu(), ms[f"pe.{k}"]) for k, v in fresh.pose_encoder.state_dict().items())
    mean, std, _ = sm.load_norm_stats(a2.init_from)
    assert torch.equal(mean, ms["pe.feat_mean"]) and torch.equal(std, ms["pe.feat_std"])
    del fresh
    gc.collect()
    logger.info("[pipeline] long-run training ok: evaluation every 8 samples + milestones 12 / 24, chrF selection, "
                "constant lr after warmup_samples, prefix subset; interrupted + resumed run == uninterrupted run "
                "(log, last/, milestone and best weights bit-identical); changed settings refused; finished run "
                "skipped; milestone loads with --init_from")


def dry_run_pipeline(args: argparse.Namespace, model_dir: str, tmp: str) -> None:
    """Merging + two-stage path end to end on fake data with the tiny backbone: Stage 1 synthetic only
    (--real_upsample 0, lazy loading, sampled stats) -> joint (--real_upsample 5 --max_total_train) ->
    Stage 2 (--init_from, real only) -> s2t/evaluate.py. Checks composition files, norm_stats.pt reuse and the
    weight initialisation."""
    rng = np.random.default_rng(1)
    check_composition()
    check_streaming_stats(rng)
    base = Path(tmp) / "fake_base"
    base.mkdir()
    real, synth = write_fake_base(base, rng)
    common = ["--base_dir", str(base), "--backbone", args.backbone, "--model_name", model_dir,
              "--pose_encoder", "conv1d_mlp", "--features", "relative", "--standardize", "--max_target_length", "24",
              "--epochs", "1", "--min_epochs", "1", "--batch_size", "4", "--grad_accum", "1", "--eval_batch_size", "4",
              "--num_workers", "0", "--log_every", "1000", "--no_final_eval"]
    if args.no_bf16:
        common.append("--no_bf16")
    synth_flags = ["--extra_train_json", "data/fake_synth_a.json", "data/fake_synth_b.json"]

    def composition(name):
        return json.loads((base / "models" / name / "train_composition.json").read_text(encoding="utf-8"))

    # CLI guards
    for bad in (["--real_upsample", "0"], synth_flags):                   # no extras | no --run_name
        try:
            parse_args(common + bad)
        except SystemExit:
            continue
        raise AssertionError(f"parse_args accepted {bad}")

    # --- Stage 1: synthetic only, lazily loaded (> --preload_max_rows), stats from 8 sampled positions
    a1 = parse_args(common + synth_flags + ["--run_name", "stage1", "--real_upsample", "0",
                                            "--preload_max_rows", "5", "--stats_max_sequences", "8"])
    train(a1)
    s1 = base / "models" / "stage1"
    c1 = composition("stage1")
    assert c1["n_real_positions"] == 0 and c1["extra_dropped_duplicates"] == 4, c1
    assert c1["extra_dropped_eval_text_overlap"] == 1 and c1["n_total"] == 19 and c1["lazy"], c1
    ns1 = torch.load(s1 / sm.NORM_STATS)
    assert ns1["info"]["sampled"] and ns1["info"]["n_positions"] == 8 and ns1["info"]["source"] == "computed"
    pe1 = torch.load(s1 / "pose_encoder.pt")["state_dict"]
    assert torch.equal(pe1["feat_mean"], ns1["mean"]) and torch.equal(pe1["feat_std"], ns1["std"])
    keep = [r for r in synth if r["ca"] != synth[7]["ca"]]
    lazy_ds = sd.PoseTextDataset(keep[:3], base, a1.max_pose_frames, features="relative", lazy=True)
    eager_ds = sd.PoseTextDataset(keep[:3], base, a1.max_pose_frames, features="relative")
    assert all(np.array_equal(lazy_ds[i]["poses"], eager_ds[i]["poses"]) for i in range(3)), "lazy != preloaded"
    logger.info(f"[pipeline] stage 1 (--real_upsample 0) ok: {c1['n_total']} synthetic rows "
                f"(4 duplicate pose files + 1 test-sentence overlap dropped), lazy loading, norm_stats.pt == buffers")
    check_long_run(args, base, common, synth_flags)

    # --- Method 1: joint merge, --real_upsample 5 --max_total_train 40 -> 30 real + 10 synthetic positions
    a_j = parse_args(common + synth_flags + ["--run_name", "joint", "--real_upsample", "5", "--max_total_train", "40"])
    train(a_j)
    cj = composition("joint")
    assert (cj["n_real_positions"], cj["n_extra"], cj["n_total"], cj["lazy"]) == (30, 10, 40, False), cj
    nsj = torch.load(base / "models/joint" / sm.NORM_STATS)
    assert nsj["info"]["n_positions"] == 40 and not nsj["info"]["sampled"]
    logger.info("[pipeline] joint (--real_upsample 5 --max_total_train 40) ok: 30 real (6 x 5) + 10 synthetic")

    # --- Stage 2: --init_from stage 1 (relative path, resolved against base_dir), real only
    a2 = parse_args(common + ["--run_name", "stage2", "--init_from", "models/stage1", "--real_upsample", "1",
                              "--lr_pose", "3e-5", "--lr_backbone", "5e-6"])
    assert a2.init_from == str(s1)
    # the initialised model computes exactly what the Stage-1 checkpoint computes (one model in memory at a time)
    ds = sd.PoseTextDataset(real["val"], base, a2.max_pose_frames, features="relative")
    batch = sd.collate_s2t([ds[0], ds[1]])

    def val_loss(model):
        model.eval()
        with torch.no_grad():
            loss = model(batch["poses"], batch["pose_attention_mask"], batch["texts"])[0].item()
        del model
        gc.collect()
        return loss

    l_ref = val_loss(sm.load_s2t(s1)[0])
    fresh = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    summary = sm.load_init_weights(fresh, a2.init_from)
    l_fresh = val_loss(fresh)
    empty = sm.build_s2t(a2.backbone, a2.model_name, pose_cfg(a2), a2.max_target_length, lora_cfg(a2))
    empty.pose_encoder.set_feature_stats(ns1["mean"], ns1["std"])
    l_empty = val_loss(empty)
    del fresh, empty
    assert abs(l_fresh - l_ref) < 1e-5, f"--init_from model differs from stage 1: {l_fresh} vs {l_ref}"
    assert abs(l_fresh - l_empty) > 1e-6, "--init_from did not change the model"
    train(a2)
    s2 = base / "models" / "stage2"
    c2 = composition("stage2")
    assert (c2["n_real_positions"], c2["n_extra"], c2["n_total"]) == (6, 0, 6), c2
    ns2 = torch.load(s2 / sm.NORM_STATS)
    pe2 = torch.load(s2 / "pose_encoder.pt")["state_dict"]
    assert torch.equal(ns2["mean"], ns1["mean"]) and torch.equal(ns2["std"], ns1["std"]), "stage 2 recomputed stats"
    assert torch.equal(pe2["feat_mean"], ns1["mean"]) and ns2["info"]["source"] == f"init_from:{s1}"
    own, _, _ = sd.feature_stats(sd.PoseTextDataset(real["train"], base, a2.max_pose_frames, features="relative"))
    assert not np.allclose(own, ns1["mean"].numpy(), atol=1e-3), "fake real / synthetic stats should differ"
    cfg2 = json.loads((s2 / "s2t_config.json").read_text(encoding="utf-8"))
    assert cfg2["init_from"] == str(s1) and cfg2["init_summary"]["pose_encoder_tensors"] == len(pe1)
    logger.info(f"[pipeline] stage 2 (--init_from) ok: weights loaded ({summary}; loss {l_fresh:.4f} == stage-1 "
                f"{l_ref:.4f}, random init {l_empty:.4f}); norm_stats.pt reused, not recomputed on the real data")
    try:
        check_init_compat(parse_args([a if a != "relative" else "canonical" for a in common] +
                                     ["--run_name", "bad", "--init_from", str(s1)]))
    except ValueError as e:
        logger.info(f"[pipeline] incompatible --init_from rejected: {str(e)[:100]}...")
    else:
        raise AssertionError("--init_from with other --features was accepted")

    # --- s2t/evaluate.py on the Stage-2 checkpoint (val + test), then the norm_stats.pt safeguards
    eval_args = ["--base_dir", str(base), "--checkpoint", "models/stage2", "--splits", "val", "test",
                 "--num_beams", "2", "--eval_batch_size", "4", "--num_workers", "0", "--strict_norm_stats"]
    res = ev.main(eval_args + (["--no_bf16"] if args.no_bf16 else []))
    assert res["test"]["n"] == 3 and res["val"]["n"] == 3 and res["norm_stats"]["file"] == str(s2 / sm.NORM_STATS)
    assert (s2 / "test_predictions_beam2.jsonl").exists() and (s2 / "results.json").exists()
    torch.save({**ns2, "mean": ns2["mean"] + 1.0}, s2 / sm.NORM_STATS)            # mixed-up checkpoint directory
    try:
        ev.main(eval_args)
    except ValueError:
        pass
    else:
        raise AssertionError("norm_stats.pt that disagrees with pose_encoder.pt was accepted")
    (s2 / sm.NORM_STATS).unlink()                                               # pre-norm_stats.pt checkpoint
    try:
        ev.main(eval_args)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("--strict_norm_stats accepted a checkpoint without norm_stats.pt")
    res = ev.main([a for a in eval_args if a != "--strict_norm_stats"])          # fallback: pose encoder buffers
    assert res["norm_stats"]["source"] == "pose_encoder.pt buffers"
    # decoding options: a tagged run never overwrites the default files; the grid reproduces results.json (base)
    loose = [a for a in eval_args if a != "--strict_norm_stats"]
    try:
        ev.main(loose + ["--no_repeat_ngram_size", "3"])
    except SystemExit:
        pass
    else:
        raise AssertionError("non-default decoding without --tag was accepted")
    before = (s2 / "results.json").read_bytes()
    res3 = ev.main(loose + ["--no_repeat_ngram_size", "3", "--tag", "nr3"])
    assert res3["decoding"] == {"no_repeat_ngram_size": 3, "repetition_penalty": 1.0}
    assert (s2 / "results_nr3.json").exists() and (s2 / "test_predictions_beam2_nr3.jsonl").exists()
    grid = ev.main(loose + ["--decoding_grid"])
    assert (s2 / "results.json").read_bytes() == before, "the decoding grid / tagged eval changed results.json"
    assert [c["name"] for c in grid["configs"]] == [n for n, _, _ in DECODING_GRID]
    assert grid["selected"] == max(grid["configs"], key=lambda c: (c["val"]["bleu"], c["val"]["chrf"]))["name"]
    assert grid["base_vs_results_json"] == {"val": 0.0, "test": 0.0}, grid["base_vs_results_json"]
    assert all((s2 / f"{sp}_predictions_beam2_dec-{n}.jsonl").exists() for n, _, _ in DECODING_GRID
               for sp in ("val", "test"))
    assert all("looped" in c["val"] and "len_ratio" in c["test"] for c in grid["configs"])
    logger.info("[pipeline] decoding options ok: --tag keeps results.json, --decoding_grid selects on val and its "
                "'base' setting reproduces results.json exactly")
    logger.info("[pipeline] s2t/evaluate.py ok: val/test decoded with the checkpoint's norm_stats.pt; mismatching / "
                "missing norm_stats.pt rejected (strict) or replaced by the encoder buffers (legacy)")


def dry_run(args: argparse.Namespace) -> None:
    """Run every check in a temporary directory (--dry_run)."""
    device = torch.device("cuda" if (args.dry_run_full_model and torch.cuda.is_available()) else "cpu")
    bf16 = use_bf16(args) and device.type == "cuda"
    tmp = tempfile.mkdtemp(prefix="s2t_dry_")
    try:
        if args.dry_run_full_model:
            model_dir = args.model_name
        else:
            model_dir = sm.make_tiny_checkpoint(args.backbone, args.model_name, Path(tmp) / "tiny_backbone")
            logger.info(f"tiny random {args.backbone} backbone with the {args.model_name} tokenizer -> {model_dir}")
        if not args.dry_run_pipeline:
            for features, standardize in (("canonical", False), ("relative", True)):
                for enc in ("linear", "conv1d_mlp"):
                    dry_run_one(args, enc, features, standardize, model_dir, device, bf16, tmp)
        dry_run_pipeline(args, model_dir, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info(f"DRY RUN OK ({args.backbone}; device={device}, bf16={bf16})")
