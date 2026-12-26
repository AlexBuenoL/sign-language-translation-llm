# Stages 5 & 7: Sign2Text (Qwen) Architecture, Baseline & Curriculum [TODO]
> Code paths are relative to `src/lsc_slt/`. Run `python -m lsc_slt...` commands from the repo root with
> `export PYTHONPATH=src` (the `slurm/` wrappers set it) or after `pip install -e .`.

## Goal
Train a multimodal Sign-to-Text model mapping LSC 3D pose sequences `(T, J, 3)` to Catalan text, and test the core thesis hypothesis by comparing a **Low-Resource LSC Baseline (Stage 5)** against a **Synthetic-Augmented Model (Stage 7)** on the exact same held-out real LSC-UPF test split.

## Model Architecture
1. **3D Pose Encoder / Projector:**
   - Input: Canonicalized 3D keypoints `(T, J, 3)` flattened per frame to `(T, 3*J)` (focusing on upper-body, hands, and key facial landmarks).
   - Temporal downsampling (e.g., 1D Conv / strided temporal pooling by `2x–4x` to bridge the sequence-length mismatch between video frames and text tokens) + 2-layer MLP with LayerNorm/GELU projecting into `qwen.config.hidden_size`.
2. **Embedding Fusion & Prompting:**
   - Prepend embedded system/user prompt tokens (e.g., `"Tradueix la següent seqüència de llengua de signes catalana (LSC) al català:\n"`) to the projected 3D pose embeddings, followed by the target Catalan text tokens during training.
   - Mask loss (`-100`) on all prompt and 3D pose positions so Cross-Entropy loss is computed strictly on the generated Catalan tokens.
3. **Adaptation Strategy:**
   - Freeze or LoRA-tune Qwen (`r=16` or `32` on attention + MLP projections) while fully training the 3D pose projector from scratch (use a higher learning rate for the projector, e.g., `1e-4`, than for Qwen LoRA weights, e.g., `2e-5`).

## Experimental Matrix & Training Protocol
1. **Stage 5 — LSC-UPF Baseline:**
   - Support `--train_data_mode {real, stitched}` (default `real`; verify with advisor whether to also log a stitched-LSC control run to isolate stitching domain shift from dataset size).
   - Train only on the 2,232 LSC-UPF training split; tune/early-stop on the 279 validation split.
2. **Stage 7 — MedDialog Synthetic + Real Curriculum:**
   - **Linear Annealing Sampler:** Start training predominantly on synthetic MedDialog stitched poses (`100%` synthetic at step 0) and linearly anneal batch sampling probability toward real LSC-UPF data (e.g., reaching `85%` real / `15%` synthetic in the final phase) so Qwen benefits from medical lexical scale without overfitting to stitching artifacts.
3. **Evaluation (Held-Out Real LSC-UPF Test Split — 279 samples):**
   - Always evaluate **both** Stage 5 and Stage 7 models on the exact same **real** 3D poses from the LSC-UPF test set (`random_state=42`).
   - Primary metrics: `sacrebleu`, `chrF`, and `ROUGE-L`, plus qualitative error analysis on medical terminology and question forms.
## Implementation: Stage 4 baseline (`s2t/train.py`) [DONE]
- **Files:**
  - `s2t/data.py`: manifests -> preloaded tensors, `collate_s2t`.
  - `s2t/models.py`: pose encoders, `ByT5S2T` / `QwenS2T`, `build_s2t` / `save_s2t` / `load_s2t`.
  - `s2t/train.py`: training loop and entry point; options in `s2t/args.py`, data loading in `s2t/loaders.py`, resume state and milestones in `s2t/checkpoint.py`.
  - `s2t/evaluate.py`: evaluation; `s2t/dry_run.py`: the dry run.
  - `slurm/s2t/train.sh`: SLURM wrapper (`env-slt`; needs `peft` for Qwen). Extra args are forwarded.
- **Data:**
  - Train: `--train_data real` = `data/train_gt_poses.json` (2,228 sentences extracted) | `stitched` = `data/train_stitched_poses.json` (2,232).
  - Validation is always the real `data/val_gt_poses.json`. Test (`data/test_gt_poses.json`) is used only with `--eval_test`.
  - Manifest `split` fields are asserted, and train/val/test `sentence_idx` sets are asserted disjoint.
- **Preprocessing:**
  - Every array goes through `stitching.canonical.canonicalize` (imported, not copied). This applies to stitched arrays too, although they are already canonical, so both kinds of input are normalized the same way.
  - Sequences are then flattened to `(T, 228)`.
  - Sequences longer than `--max_pose_frames 512` (1–2 per split, max 640) are **uniformly subsampled**, not truncated, so the end of the sentence is kept.
  - Batches are right-padded with a boolean `pose_attention_mask`.
- **Input features** (`--features`, `--standardize`; both opt-in, default = canonical only):
  - `relative`: the pose block (11 joints) stays canonical, which keeps both body wrists, i.e. where the hands are.
    - Each hand becomes `(h − lm0) / median‖lm9 − lm0‖`: wrist-relative, in hand-size units.
    - The face becomes `(f − nose) / median‖outer eye corners‖`.
    - Medians are per sequence. A never-detected hand or face becomes zeros.
    - Why: in canonical units a finger moves only about 0.05–0.1 shoulder widths and the arm about 1, so the hand shape is nearly invisible to a linear projection.
  - `--standardize`: per-dimension z-score using mean/std over the training frames (std floor 0.01; constant dims such as hand lm0 map to 0).
    - The stats come from the training data actually used (real, stitched, or a synthetic merge), never from val or test. They are weighted like training sees them: an upsampled real sentence counts `--real_upsample` times.
    - Computed by streaming (float64 pairwise mean/variance update, one sequence at a time; equal to `np.std` over the concatenated frames). Training sets with more than `--stats_max_sequences 20000` positions use a seeded sample of 20k positions, so startup stays fast at 50k or 1.9M rows.
    - Stored as buffers in `pose_encoder.pt` **and** in `models/<run>/norm_stats.pt` (`mean`, `std`, `info`). `--init_from` reuses the source checkpoint's `norm_stats.pt`; `s2t/evaluate.py` loads it from the evaluated checkpoint.
  - The checkpoint's `s2t_config.json` records `features` and `standardize`; `final_eval` uses those values, not the CLI flags.
- **Pose encoders** (fp32 weights; padded outputs are zeroed and valid outputs do not depend on batch padding):
  - `linear`: `x[:, ::frame_stride]` (default 2) -> `Linear(228, d)` -> `LayerNorm` -> dropout.
  - `conv1d_mlp`: `Conv1d(k5,s2,p2)` -> GELU -> `Conv1d(k5,s2,p2)` -> GELU -> `LayerNorm` -> `Linear-GELU-Linear` -> dropout. Valid length becomes `ceil(ceil(T/2)/2)`.
- **Backbones:**
  - `byt5` (`google/byt5-base`, full fine-tune):
    - Encoder `inputs_embeds = [prompt "tradueix LSC a català: " | pose]`.
    - Labels are ≤ `256` bytes incl. `</s>`; 27/2,790 sentences are longer and get truncated.
  - `qwen` (`Qwen/Qwen2.5-3B-Instruct`, bf16 base + fp32 LoRA r=16/α=32/dropout 0.05 on `q,k,v,o,gate,up,down`):
    - Inputs: `[chat prefix incl. the doc's prompt | pose | "<|im_end|>\n<|im_start|>assistant\n" | target + <|im_end|>]`.
    - Training batches are right-padded and generation batches left-padded.
    - Labels are `-100` everywhere except the target tokens.
- **Optimisation:**
  - AdamW (default) or `--optimizer adafactor` (no momentum, no parameter scaling, fixed lr), with LR groups pose `1e-4` / backbone `2e-5` (qwen LoRA) or `1e-4` (byt5).
  - Cosine schedule with 5% warmup (default) or `--lr_schedule constant`.
  - Zhang et al. (2024) fine-tuning recipe: `--optimizer adafactor --lr_schedule constant --lr_pose 5e-4 --lr_backbone 5e-4 --weight_decay 0 --warmup_ratio 0 --grad_accum 4` (batch 32).
  - bf16 autocast; gradient checkpointing on for qwen.
  - Effective batch size 16 (`--batch_size 8 --grad_accum 2`).
- **Selection and early stopping:**
  - Each epoch logs val loss and a greedy val decode (`--num_beams 1`) with sacreBLEU and chrF.
  - The best epoch is chosen by BLEU, with ties broken by chrF and then by val loss.
  - Early stopping uses patience 5, and never triggers before `--min_epochs 10`.
  - The best checkpoint is reloaded and decoded with `--final_num_beams 5`.
- **Outputs** (`models/s2t_<backbone>_<pose_encoder>_<train_data>/`):
  - `pose_encoder.pt`, `s2t_config.json`, `tokenizer/`
  - `backbone/` (byt5) | `lora_adapter/` (qwen)
  - `train_log.jsonl`, `val_predictions.jsonl`, `{val,test}_predictions_beam5.jsonl`, `results.json`
- **Commands:**
  - `sbatch slurm/s2t/train.sh --backbone qwen --pose_encoder conv1d_mlp --train_data real`
  - Re-evaluate a checkpoint: `python -m lsc_slt.s2t.train --eval_only --backbone qwen --pose_encoder conv1d_mlp --eval_test`.
- **Dry run** (`python -m lsc_slt.s2t.train --dry_run --backbone {byt5,qwen}`; CPU; only the tokenizer is downloaded):
  - Builds a tiny random backbone of the same class.
  - Uses synthetic `(2, 64, 76, 3)` poses, with the second sequence padded from 41 frames.
  - Asserts the canonical units, the encoder output lengths and padding invariance, the prompt/pose label masking (`-100`) and that target logits do not depend on batch padding.
  - Runs 2 optimiser steps and checks that only the pose encoder and the LoRA weights receive gradients.
  - Checks greedy and beam generation, and the checkpoint save/reload round trip.
  - Covers both pose encoders × {canonical, relative + standardize}. For relative features it also checks that the pose block is unchanged, hand lm0 = 0, hand size and eye distance = 1, and that never-detected blocks become 0. For standardization it checks zero mean on the training frames, zero padding, and that the buffers survive save/reload.
  - `--dry_run_full_model` runs the same checks with the real pretrained backbone on a GPU.

## Baseline selection sweep (`s2t/sweep.py`) [DONE; selected `q07_1.5b_conv_rel`]
- **Purpose:** the advisor's protocol. The baseline's absolute score is not the point. Pick the best configuration trained on the **real** train split only (2,228 sentences), selected on real val, and keep it fixed. The synthetic-data model (Stage 6) is then trained with the same flags, so the comparison isolates the training data.
- **Grid** (`GRID` in the script; the position is the SLURM array index, so append new entries at the end). There are 25 runs, at most ~39 GPU-hours (upper bound, before early stopping):
  - A. `b01`/`b02`: Zhang et al. recipe on ByT5-base (linear stride 2, Adafactor constant 5e-4, batch 32, beam 5, ≤ 512 frames), canonical / relative+std.
  - B. `b03`–`b10`: ByT5-base factorial, encoder {linear, conv1d_mlp} × features {canonical, relative+std} × backbone lr {1e-4, 3e-4}; pose lr 1e-3, AdamW cosine.
  - C. `q01`–`q06`: Qwen2.5-3B + LoRA:
    - conv vs linear (stride 4 = same token count);
    - canonical vs relative+std;
    - LoRA lr 2e-5 vs 1e-4;
    - stronger regularisation.
  - D. `b11`–`b15`: one-factor ablations around `b06`: stride 1/4, dropout 0.3, standardization alone, the first run's lr settings.
  - E. `b16`/`b17`, `q07`/`q08`: smaller backbones (ByT5-small, Qwen2.5-1.5B).
  - Shared settings: ByT5 `--max_target_length 512` (covers all sentences, max 444 bytes), epochs 40 / patience 8 / min 15; Qwen 192 tokens, epochs 20 / patience 5 / min 8.
- **Run:** every task trains on `--train_data real`, reloads its best epoch, and decodes val + test with beam 5 (`--eval_test`). Output goes to `models/sweep/<name>[_seed<S>]/` (+ `sweep_run.json`); the log to `logs/s2t_sweep_<job>_<idx>.out`. A run with `results.json` is skipped on resubmission; unfinished runs restart from scratch.
- **Disk:** by default only the weights of the best finished run on val are kept; other finished or failed runs lose `backbone/`, `lora_adapter/`, `pose_encoder.pt` and `tokenizer/` (logs, predictions, `results.json`, `s2t_config.json` stay). The peak is about two ByT5-base checkpoints (~5 GB) instead of ~40 GB. `submit --keep_weights` disables this; a pruned run needs `run --force` (retraining) to be decoded again.
- **Selection:** `python -m lsc_slt.s2t.sweep summary` ranks on **val** beam-5 BLEU (ties → chrF), averaged over seeds. Test metrics are printed only for the selected configuration (`--show_test` prints all, for reporting only).
  - Extra columns: distinct val hypotheses and the share of verbatim training sentences, both collapse diagnostics.
  - Writes `models/sweep/summary.{tsv,json}` and suggests seed replicates (`submit --only ... --seed 43/44`) for the top 3.
- **Commands:**
  - `python -m lsc_slt.s2t.sweep list | check` (`check` needs `env-slt`).
  - `python -m lsc_slt.s2t.sweep submit [--concurrency 1] [--only b01,q03] [--seed 43] [--print]`, which calls `sbatch --array=...%K slurm/s2t/sweep.sh`.
- **Verification** (local, fake manifests and tiny backbones):
  - Every grid entry parses with `s2t.args.parse_args`.
  - The Adafactor/constant path passes `s2t/train.py --dry_run`.
  - An end-to-end run → skip → seed replicate → summary was exercised.

## Stage 6: MedDialog 50k merging experiments (`slurm/s2t/meddialog50k_{joint,twostage}.sh`) [DONE]
- **Question:** does adding the 50,000 stitched MedDialog sentences (`data/meddialog_stitched_50k.json`, from `synthetic/generate.py`) to the 2,228 real LSC-UPF training sentences improve the selected baseline `q07_1.5b_conv_rel`? Two ways of merging are compared.
- **Fixed configuration:** every run uses the `q07_1.5b_conv_rel` flags from `s2t/sweep.py`: Qwen2.5-1.5B-Instruct + LoRA r16/α32, `conv1d_mlp`, `--features relative --standardize`, `--max_target_length 192`, batch 8×2, AdamW cosine, seed 42. Only the data flags change; Stage 2 also changes the epochs and learning rates.
- **Fair evaluation:** validation (early stopping, selection) is always the real `data/val_gt_poses.json` (279). The test split is always the real `data/test_gt_poses.json` (279), decoded with beam 5 by `s2t/evaluate.py`. Synthetic rows never enter val or test.
- **New `s2t/train.py` options** (composition in `s2t.data.compose_train_rows`):
  - `--extra_train_json M [M ...]`: synthetic manifests, relative to `base_dir`, asserted `split == "train"`.
    - Repeated pose files across manifests are dropped.
    - A synthetic row whose Catalan text equals a val/test sentence (case- and whitespace-insensitive) is dropped and counted.
    - `sentence_idx` sets of train, extra, val and test are asserted disjoint.
  - `--real_upsample K` (default 1): the `--train_data` manifest (`data/train_gt_poses.json`) is repeated K times. `0` means synthetic only (`--extra_train_json` required). Repeats are an index list, so a sentence is loaded once.
  - `--max_total_train N`: keeps all K × 2,228 real positions and cuts the synthetic rows to `N − K × 2,228`. The cut is a seeded subset with the fixed seed 42, so the same subset is used for every `--seed`. The training set then has exactly N rows, and the DataLoader reshuffles them every epoch.
  - `--init_from DIR` (relative to `base_dir` or absolute):
    - Copies `DIR/pose_encoder.pt` (incl. its standardization buffers) and the LoRA adapter (`DIR/lora_adapter`; ByT5: the full `DIR/backbone`) into the new model. Every tensor is checked against its source.
    - Reuses `DIR/norm_stats.pt` and copies it into the new run directory, instead of recomputing the stats on the Stage-2 data. Older checkpoints without it fall back to the `pose_encoder.pt` buffers.
    - The optimizer and LR schedule are always new.
    - Refuses a checkpoint with a different backbone, base model, LoRA r/α/targets, pose encoder, features or standardization.
  - `--run_name NAME` puts the run in `models/NAME/`. It is required with any of the options above, so the real-only default directory is never overwritten.
  - `--stats_max_sequences 20000`, `--preload_max_rows 100000`: training sets with more unique rows are read lazily from disk in `__getitem__`. 50k is still preloaded (~5 GB RAM).
  - `--no_final_eval`: the scripts decode with `s2t/evaluate.py` instead.
  - Each run writes `train_composition.json` (real/extra counts, real fraction, rows dropped). `s2t_config.json` records `init_from`, `train_composition`, `norm_stats` info and the merge flags.
- **`s2t/evaluate.py`:** `--checkpoint models/<run> --splits val test --num_beams 5 [--strict_norm_stats]`.
  - Uses the checkpoint's own `features` / `max_pose_frames`. For standardized checkpoints it loads `<ckpt>/norm_stats.pt`, checks that it equals the pose encoder buffers (a mismatch is an error), and applies it.
  - `--strict_norm_stats` makes a missing `norm_stats.pt` an error. Without it, older checkpoints such as the sweep runs fall back to the buffers with a warning.
  - Writes `<ckpt>/{val,test}_predictions_beam5.jsonl` and `<ckpt>/results.json`, in the same format as `final_eval`, so `s2t/sweep.py summary`-style tooling reads it.
- **Method 1: upsampled joint merge** (`sbatch slurm/s2t/meddialog50k_joint.sh`; log `logs/s2t_md50k_joint_<job>.out`):
  - `--run_name q07_1.5b_conv_rel_meddialog50k_joint` + q07 flags + `--real_upsample 5 --extra_train_json data/meddialog_stitched_50k.json --max_total_train 50000`.
  - Training set: 11,140 real positions (5 × 2,228) + 38,860 synthetic = 50,000 rows (22.3% real), then `s2t/evaluate.py` on val + test.
- **Method 2: two-stage** (`sbatch slurm/s2t/meddialog50k_twostage.sh`; log `logs/s2t_md50k_twostage_<job>.out`):
  - Stage 1: `--run_name q07_1.5b_conv_rel_meddialog50k_pretrain` + q07 flags (epochs 20 / patience 5 / min 8, lr 1e-4 / 2e-5) + `--real_upsample 0 --extra_train_json data/meddialog_stitched_50k.json`. This is 50,000 synthetic rows with stats computed on them, followed by `s2t/evaluate.py` on val + test.
  - Stage 2: `--run_name q07_1.5b_conv_rel_meddialog50k_ft --init_from models/q07_1.5b_conv_rel_meddialog50k_pretrain --real_upsample 1 --epochs 15 --patience 5 --min_epochs 5 --lr_pose 3e-5 --lr_backbone 5e-6`, plus the q07 model/feature flags. This is 2,228 real rows with Stage 1's weights and `norm_stats.pt`, followed by `s2t/evaluate.py` on val + test.
  - A resubmitted job skips Stage 1 if `models/<pretrain>/results.json` exists.
- **Report:** test BLEU/chrF of `models/baseline_qwen_st2` (= sweep run `q07_1.5b_conv_rel`, real only; val/test BLEU 4.51/4.37, chrF 18.93/19.53) vs. `..._meddialog50k_joint` vs. `..._meddialog50k_ft`, plus `..._pretrain` (synthetic only: how far stitched data alone transfers to real signing). All four are on the same 279 real test sentences.
- **Cost (extrapolated from the measured q07 run, not measured on 50k):** q07 took 1.06 h for 16 epochs + the final beam-5 decode, i.e. ~3.3 min per 2,228-row epoch (~0.07 s per training row incl. the greedy val decode). A 50k-row epoch is therefore ~1 h, and a 50k stage runs 8 (`--min_epochs`) to 20 epochs = ~8–20 GPU-hours (+ ~15–20 min preload / evaluation). Stage 2 (2,228 rows, 5–15 epochs) adds ~0.3–0.9 h. Both jobs set no `--time`; check the `mt` partition's limit (`sinfo -p mt -o %l`).
- **Full MedDialog (not planned yet):** the 50k run kept 50,000 of 111,594 T2G-processed rows (44.8%, mostly the 0.85 coverage gate) from a seeded shuffle, so all 1,861,046 text-filtered rows would give ~834k stitched sentences: ~15–16 h of `synthetic/generate.py` and ~88 GB of `.npy`. Training on them is ~16 h per epoch, so the epoch-based schedule (min 8 epochs) would need ~5–14 days; it would need step-based validation / early stopping and 1–2 passes instead.
- **Environment:** the `meddialog50k_*` scripts `conda activate env-slt` with `PYTHONNOUSERSITE=1` (no `~/.local` packages), and exit at once if `torch.cuda.is_available()` is false.
- **Verification:** `python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen` (or `python -m lsc_slt.s2t.evaluate --dry_run`; CPU, tiny backbone, fake manifests and `.npy`). The full `--dry_run` runs these checks after the existing ones. Passed locally on transformers 5.x and 4.46.3 / peft 0.13.2, for qwen and byt5.
  - Composition at the real sizes: upsample 1 = 2,228 unchanged; upsample 0 = 50,000 synthetic only; upsample 5 + max 50,000 = 11,140 real (each sentence exactly 5×) + 38,860 distinct synthetic, deterministic; invalid combinations rejected.
  - Streaming stats equal the concatenated mean/std (with upsampled repeats), and the sampling cap works.
  - Fake Stage 1 (`--real_upsample 0`, lazy loading, sampled stats; duplicate pose files and a verbatim test sentence dropped), then fake joint (`--real_upsample 5 --max_total_train 40` → 30 + 10).
  - Fake Stage 2 (`--init_from`): the initialised model gives the same loss as the reloaded Stage-1 checkpoint and a different loss from a fresh one. `norm_stats.pt` and the pose-encoder buffers equal Stage 1's, not the Stage-2 data's stats. An incompatible `--init_from` is rejected.
  - `s2t/evaluate.py`: val + test decoded; a `norm_stats.pt` that disagrees with the buffers is an error, and a missing one is an error with `--strict_norm_stats`, otherwise a fallback.

## Stage 6 results (2026-12-10) and the `--real_upsample` ablation
- **Results** (beam 5; real val / test BLEU, chrF):
  - baseline `baseline_qwen_st2`: 4.51 / 4.37 BLEU, 18.93 / 19.53 chrF
  - `_pretrain` (synthetic only): 2.75 / 2.46 BLEU, 19.50 / 20.27 chrF
  - `_ft` (two-stage): 6.70 / 6.65 BLEU, 25.38 / 26.85 chrF
  - **`_joint`: 9.34 / 9.60 BLEU, 26.38 / 26.63 chrF**
  - Joint val loss bottomed at epoch 2 and rose while BLEU peaked at epoch 7, so the upsampled real data is memorised. A 50k-row epoch took ~45 min.
- **Ablation** (`sbatch slurm/s2t/upsample_sweep.sh`; control `sbatch --array=5 ...`; table `python -m lsc_slt.s2t.summarize`):
  - Joint merge with all 50,000 synthetic rows fixed and K ∈ {1, 2, 5, 10, 20}, i.e. 4.3 / 8.2 / 18.2 / 30.8 / 47.1% real. This is the same setting as the final run, where all synthetic rows are used and K is the only knob.
  - Control: real only, K = 22 (49,016 rows, the same training amount as a 50k run).
  - Shared schedule: 12 epochs / patience 4 / min 6 with per-epoch beam-5 validation.
  - Estimated ~0.054 s per row-epoch: 6–17 h per task; tasks 0–4 run in parallel on 5 GPUs.
- **Transfer to the full set (~834k synthetic rows):** K does not carry over as such. Keeping K = 5 gives 1.3% real; keeping 18% real needs K ≈ 98, i.e. ~98 exposures of each real sentence per epoch. Read the ablation on the real fraction and on the real exposures at the best epoch (`realExp`), then pick the K that reproduces the better of the two at full scale.

## Decoding repetition controls (`slurm/s2t/decoding_grid.sh`) [DONE]
- **Why:** with plain beam 5, the two-stage model `_ft` produced 8/279 test outputs that were repetition loops ("sí, sí, sí, …", "vuit, vuit, vuit, …"; up to 144 words, 1.53× the reference length), and scored lower with beam 5 than with greedy (val 6.70 vs 8.60). up1 and up2 show the same in milder form (3 loops each).
- **Options** (`QwenS2T.generate` / `ByT5S2T.generate`; default off = the original decoding):
  - `no_repeat_ngram_size N`: no token N-gram occurs twice in an output.
  - `repetition_penalty r`: logits of already generated tokens divided by r. With `inputs_embeds` both see the generated tokens only.
- **`s2t/evaluate.py`:**
  - `--no_repeat_ngram_size N --repetition_penalty r --tag T` writes `results_T.json` + `{val,test}_predictions_beam5_T.jsonl`. `--tag` is required for non-default decoding, so `results.json` is never overwritten.
  - `--decoding_grid` loads the model once and decodes val + test with `DECODING_GRID`: `base` (= `results.json`), `nr3`, `nr4`, `rp1.1`, `rp1.2`, `nr3_rp1.1`. The setting is **selected on val** (BLEU, ties chrF); test is decoded for every setting but only reported.
  - Output: `decoding_grid.json` (per setting: BLEU, chrF, looped outputs, hypothesis/reference length ratio; plus the base-vs-`results.json` difference) and `{val,test}_predictions_beam5_dec-<name>.jsonl`.
- **Run:** `sbatch slurm/s2t/decoding_grid.sh`: array 0–8, 5 at a time, ~30–45 min each. Index 0 is `_ft`; the joint run, up1/2/5/10, the real-only control, the baseline and Stage 1 get the same treatment, so the comparison stays fair. Then `python -m lsc_slt.s2t.summarize --decoding` prints base vs selected per run -> `models/s2t_decoding_summary.tsv`.
- **Verified** with `s2t/train.py --dry_run` (qwen, byt5; transformers 5.x and 4.46.3):
  - The default options leave the output unchanged.
  - `no_repeat_ngram_size=2` leaves no repeated token bigram (plain greedy on the tiny model repeated 60).
  - A tagged eval and the grid leave `results.json` byte-identical, and the grid's `base` reproduces `results.json` exactly.

## Decoding results and Phase 0 (`slurm/s2t/phase0_stage2.sh`) [DONE]
- **Decoding grid results** (2026-12-13; repetition setting selected on val; val / test BLEU, test chrF):
  - **two-stage `_ft` (nr3): 10.40 / 10.28, 29.03.** Its 8 test loops are gone; plain beam gave 6.70 / 6.65.
  - up5 (nr4): 10.06 / 8.93, 28.05
  - up2: 9.68 / 8.17
  - joint: 9.58 / 9.01
  - up1: 9.46 / 8.64 (+2.5 test BLEU; it was loop-limited)
  - up10: 9.35 / 9.31
  - real-only control: 5.87 / 6.90
  - baseline: 4.55 / 4.20
  - synthetic only: 2.93 / 2.47

  With the fix, real shares from 4.3% to 31% perform alike. Two-stage leads on every metric, but one seed and val gaps < 1 BLEU are within noise. It is the main track for the full run because Stage 1 has no real data to memorise and no K to extrapolate.
- **Phase 0:** six Stage-2 variants on the existing 50k checkpoints, with the same protocol as `_ft` (q07 flags, 15 epochs / patience 5 / min 5, greedy per-epoch validation, then plain beam-5 `results.json` + `--decoding_grid`):

  | idx | run (`models/…`) | change vs `_ft` |
  |---|---|---|
  | 0 | `q07_1.5b_conv_rel_meddialog50k_ft_lr0.5x` | `--lr_pose 1.5e-5 --lr_backbone 2.5e-6` |
  | 1 | `…_ft_lr2x` | `--lr_pose 6e-5 --lr_backbone 1e-5` |
  | 2 / 3 | `…_ft_seed43` / `…_ft_seed44` | `--seed 43` / `44` (noise estimate) |
  | 4 | `…_ft_replay20` | `--extra_train_json data/meddialog_stitched_50k.json --max_total_train 2785`: 2,228 real + 557 synthetic (20%) |
  | 5 | `q07_1.5b_conv_rel_md50k_up5_ft` | `--init_from models/q07_1.5b_conv_rel_md50k_up5` (joint -> real fine-tune) |

  - `sbatch slurm/s2t/phase0_stage2.sh`: 5 at a time, ~1.5–2 h each, ~4 h wall clock.
  - A task is skipped once `decoding_grid.json` exists, and runs only the grid if just `results.json` exists.
  - Compare with `python -m lsc_slt.s2t.summarize --decoding` against `_ft` (10.40 / 10.28). The seed replicates give the noise to judge the other variants by.

## Phase 0 results (2026-12-14) and the full-MedDialog plan
- **Results** (beam 5, repetition setting selected on val; val / test BLEU, test chrF):

  | Run | val | test | test chrF | note |
  |---|---|---|---|---|
  | two-stage `_ft`, seeds 42 / 43 / 44 | 10.40 / 10.43 / 10.29 | 10.28 / 9.52 / 10.02 | 29.0 / 29.5 / 29.6 | **mean 10.38 ± 0.07 / 9.94 ± 0.38** |
  | lr ×0.5 | 10.46 | 8.73 | 28.2 | underfit (train loss 1.24); 13 loops with plain beam |
  | lr ×2 | 9.70 | 9.58 | 29.8 | overfits from epoch 3 (val loss 1.93 -> 2.51) |
  | 20% synthetic replay | 9.47 | 8.28 | 28.0 | worse on both |
  | joint up5 -> real FT | 9.89 | 9.36 | 28.1 | no change vs up5; real data already memorised |

- **Findings:**
  1. Two-stage is robust across seeds and beats every joint run: +0.3 val / +0.6–1.0 test BLEU over the best joint, and +4.5 / +3.0 over the real-only control.
  2. The reference Stage-2 learning rates (3e-5 / 5e-6) are best.
  3. Stage 2 should be real only.
  4. Real data must not appear in Stage 1: it loses its effect once memorised.
  5. Loops go with underfitting, so the repetition guard is required for every evaluation.
  6. Per-epoch selection with unguarded greedy decoding does not match the reported metric (lr ×0.5: 5.4 greedy vs 10.46 guarded).
- **Plan for the full set (~834k synthetic):** superseded by the implementation below (2026-12-13): Stage 1
  runs with early stopping instead of a fixed 2 passes, and data scaling uses separate runs on nested subsets
  rather than milestones of a single run.
  - The joint / curriculum strategies A–F are dropped as the main track. Two-stage is the step-function limit of a curriculum, and the soft endings tested (replay, joint -> FT) were worse.

## Full-MedDialog training (`slurm/s2t/full_stage1.sh` / `full_stage2.sh` / `final_seeds.sh`, `reporting/thesis_report.py`) [Stages 1 and 2 DONE; replicates and report not yet run]
- **Trainer additions** (`s2t/train.py`; old runs are unaffected because every new flag defaults to the old behaviour):
  - `--eval_every_samples N`: evaluate every N samples instead of once per epoch. `--patience` then counts evaluations, and `--min_train_samples` replaces `--min_epochs`.
  - `--max_train_samples`: replaces `--epochs` and sizes the lr schedule.
  - `--select_metric {bleu,chrf,loss}`.
  - `--val_no_repeat_ngram_size` / `--val_repetition_penalty`: guarded per-evaluation decoding (finding 6).
  - `--save_at_samples N ...` and `--save_epoch_ends`: milestone checkpoints in `<run>/milestones/{samples_N,epoch_k}/`. Each is a complete `--init_from` checkpoint with `norm_stats.pt` and its val metrics.
  - `--warmup_samples`: absolute warmup, for `--lr_schedule constant`.
  - `--extra_subset prefix`: the `--max_total_train` cut takes the first rows of the manifest. The MedDialog manifest is a seeded shuffle, so prefixes are random samples that nest (50k ⊂ 100k ⊂ …). Its first 50k rows are `meddialog_stitched_50k.json`: per-row stitching rng, same shuffle.
  - **Resume:** after every evaluation `<run>/last/` holds the weights, optimizer, scheduler, counters and RNG states. It is written atomically through `last.tmp` and `last.old`. Re-running the same command continues there, so SLURM time limits only cost the time since the last evaluation. Changed settings are refused (`--no_resume` retrains). A finished run writes `train_done.json` and is skipped. The training order is a per-(seed, epoch) permutation that does not use the global RNGs, and evaluations logged after the saved state are dropped from `train_log.jsonl`.
  - Synthetic manifest rows are reduced to the fields training uses, so DataLoader workers do not copy `en` / `lemmas` for 834k rows.
  - Dry run: an interrupted and resumed run ends **bit-identical** to the uninterrupted one (log, `last/`, milestone and best weights). It also checks the evaluation and milestone schedule, chrF selection, constant lr, prefix subsets, refused settings, the skip once done, and `--init_from` from a milestone. Run with `python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen`.
- **Stage 1** (`slurm/s2t/full_stage1.sh`, array 0-4, one GPU each):
  - Data sizes: 50k / 100k / 200k / 400k / all, via `--extra_subset prefix --max_total_train N`. Index 5 is an optional Stage-1 seed-43 replicate of the full run.
  - Training: q07 flags, lr 1e-4 / 2e-5, 50k-sample warmup, then a **constant** lr. The length is only an upper bound, and Stage 2 is the decay phase.
  - Evaluation every 50k samples on real val with nr3-guarded greedy decoding. The best checkpoint is chosen by **val chrF**: Stage-1 val BLEU is about 2 and too noisy (the 50k pretrain went 1.1–2.2).
  - Stopping: at least 1M samples, patience 10 evaluations (500k samples), at most 3.4M samples (about 4 passes over the full set).
  - The full run also saves milestones at 0.1/0.2/0.4/0.8/1.6/2.4/3.2M samples and at every epoch end.
  - Throughput is about 0.054 s per sample, so one pass over 834k takes about 12.5 h plus about 3% evaluation time. The full run takes ≤ about 52 h; the smaller runs stop earlier.
- **Stage 2** (`slurm/s2t/full_stage2.sh`, array 0-16):
  - The unchanged `_ft` recipe (real only, lr 3e-5 / 5e-6, 15 / 5 / 5), now with nr3-guarded per-epoch validation, from:
    - the 5 Stage-1 best checkpoints (data scaling);
    - the 11 full-run milestones (Stage-1 length curve);
    - the earlier 50k pretrain (`full_s2_legacy50k`: links Phase 0 to the new protocol).
  - Each task is followed by `s2t/evaluate.py` (results.json) and `--decoding_grid`. Unready sources are skipped.
  - **The final Stage-1 checkpoint is the candidate with the best Stage-2 val BLEU (val-selected decoding).**
- **Replicates** (`slurm/s2t/final_seeds.sh <selected run>`) [WRITTEN, not yet run]: Stage-2 seeds 43 and 44 (array 0-1). Optional index 2 runs Stage 2 from the same checkpoint of the Stage-1 seed-43 replicate.
- **Report** (`reporting/thesis_report.py`, login node; needs numpy, sacrebleu and matplotlib) [WRITTEN, not yet run]:
  - Selection: the val-based choice of the final model, with the command for the replicates.
  - Tables in `.tex` / `.md` / `.csv`:
    - main results with 95% paired-bootstrap CIs, and significance;
    - data scaling, Stage-1 length, K sweep and decoding effect;
    - chrF by length bucket and qualitative examples;
    - the synthetic-data funnel.
  - 8 figures (PDF + PNG, each with a CSV twin) → `reports/thesis/`. Missing runs are skipped. Check with `--dry_run`.
- **5 GPUs:** used as 5 parallel single-GPU jobs (data-scaling runs, Stage-2 candidates, seeds), not DDP. DDP would change the effective batch and the optimisation dynamics against every earlier result, and one run would still take about 12 h per pass.
