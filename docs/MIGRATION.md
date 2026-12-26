# Migration: numbered scripts → `lsc_slt` package

The code moved from numbered scripts in the repo root to the package `src/lsc_slt/`. Flags, defaults, file names, run
directories, seeds and training settings are unchanged, apart from [four bug fixes](#bugs-fixed-after-the-refactor).
Existing checkpoints and interrupted runs load without
conversion: no saved file refers to a module of this project.

The last version with the old scripts is the git tag `pre-refactor`.

## Move the cluster to the new layout

Do this once, while no job is queued or running. All commands run in `/home/usuaris.new/alex.bueno/stitching`.

**1. Set the old scripts aside** (delete `old_scripts/` when you no longer want it):

```bash
mkdir -p old_scripts
mv 1_raw_glosses.py 2_clean_gloss_mapping.py 3_prepare_dataset.py 4_m2m_training.py 4_byt5_training.py \
   5_check_predictions.py 6_extract_gloss_clips.py 7_extract_3d_poses.py 8_stitch_and_eval.py \
   8b_generate_stitched_train.py 9_train_s2t.py 9b_sweep_s2t.py 10_eval_s2t.py 10_prepare_meddialog_en.py \
   11_translate_meddialog_vllm.py 12_generate_meddialog_slt.py 13_summarize_s2t_runs.py 19_thesis_report.py \
   s2t_dataset.py s2t_models.py utils/visualize_3d_coords.py \
   4_run_m2m_training.sh 4_run_byt5_training.sh 5_run_check_predictions.sh 7_run_extract_3d.sh \
   8_run_stitch_eval.sh 8b_run_stitch_train.sh 9_run_train_s2t.sh 9b_run_sweep_s2t.sh \
   11_run_translate_meddialog.sh 12_run_generate_meddialog_slt.sh 13_run_s2t_meddialog_50k_joint.sh \
   13_run_s2t_meddialog_50k_twostage.sh 13_run_s2t_upsample_sweep.sh 14_run_decoding_grid.sh \
   15_run_phase0_stage2.sh 16_run_full_stage1.sh 17_run_full_stage2.sh 18_run_final_seeds.sh old_scripts/
```

`mv` reports any script that was never copied to the cluster; that is harmless.
If there is a `docs/` folder on the cluster, also remove its four old files (see [Documentation](#documentation)).

**2. Copy the new files** from your computer into the same folder:

| Copy | Needed for |
|---|---|
| `src/` | everything |
| `slurm/` | everything |
| `pyproject.toml`, `README.md` | `pip install -e .` and `pytest` |
| `tests/` | `pytest` |
| `docs/`, `envs/`, `LICENSE` | reference only |

Do **not** copy `data/`, `models/`, `logs/` or `reports/`: the local folders hold only samples and extracts, and
would overwrite cluster files with the same name.

**3. Check the environment.** The seven wrappers marked † below used `env-mt` and now use `env-slt`:

```bash
conda activate env-slt
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -c "import torch, transformers, accelerate, sentencepiece, evaluate, datasets, sklearn, peft, sacrebleu, scipy, matplotlib; print('ok')"
```

If a module is missing, install that one, for example `pip install evaluate datasets scikit-learn`. Afterwards check
that `python -c "import torch; print(torch.__version__)"` still prints `2.11.0+cu128`. `nltk` is also needed if you
run `synthetic.prepare_sentences` again.

**4. Run the GPU smoke test.** GPU code could not be tested during the refactor, so do this before any long job. It
reloads the reference two-stage model, decodes the validation set, and writes only new files (`*_smoke.*`):

```bash
srun -A mt -p mt --gres=gpu:1 --cpus-per-task=4 --mem=40G bash -c '
  python -m lsc_slt.s2t.train --dry_run --backbone qwen &&
  python -m lsc_slt.s2t.evaluate --checkpoint models/q07_1.5b_conv_rel_meddialog50k_ft \
      --splits val --no_repeat_ngram_size 3 --tag smoke --strict_norm_stats'
```

The dry run must end with `DRY RUN OK`. The evaluation should report the earlier validation BLEU for this model,
10.40 (a different GPU model may change the last digits). If it does not, stop and compare with `old_scripts/`.

The translation wrapper (`env-vllm`) was only tested with a stand-in for vLLM. Before translating again, run
`sbatch slurm/synthetic/translate.sh --max_samples 100 --output_dir data/translate_smoke`.

## Running commands

- From the repo root, set `export PYTHONPATH=src` once per shell. The SLURM wrappers set it themselves.
- Or install the package once per environment: `pip install -e . --no-deps`. Then `python -m lsc_slt...` works from
  any folder, and so do the short commands of `pyproject.toml` (`lsc-s2t-train`, `lsc-s2t-eval`, ...). Always use
  `--no-deps` on the cluster, or pip may replace the CUDA 12.8 build of torch.
- `sbatch` must still be called from the repo root, because the log paths are relative (`./logs/...`).

## Old → new names

### Scripts

`python <old>.py` becomes `python -m lsc_slt.<stage>.<module>`, with the same flags.

| Old | New command | Code moved to other modules |
|---|---|---|
| `1_raw_glosses.py` | `python -m lsc_slt.glosses.extract_raw` | |
| `2_clean_gloss_mapping.py` | `python -m lsc_slt.glosses.normalize` | |
| `3_prepare_dataset.py` | `python -m lsc_slt.t2g.prepare_dataset` | |
| `4_m2m_training.py` | `python -m lsc_slt.t2g.train_m2m` | `t2g/data.py` |
| `4_byt5_training.py` | `python -m lsc_slt.t2g.train_byt5` | `t2g/data.py` |
| `5_check_predictions.py` | `python -m lsc_slt.t2g.check_predictions` | |
| `6_extract_gloss_clips.py` | `python -m lsc_slt.poses.extract_clips` | |
| `7_extract_3d_poses.py` | `python -m lsc_slt.poses.extract_poses` | `poses/keypoints.py`, `utils/splits.py` |
| `utils/visualize_3d_coords.py` | `python -m lsc_slt.poses.visualize` | |
| `8_stitch_and_eval.py` | `python -m lsc_slt.stitching.evaluate` | `stitching/{config,canonical,clip_bank,selection,render,pipeline,metrics,visuals,self_tests}.py`, `t2g/inference.py` |
| `8b_generate_stitched_train.py` | `python -m lsc_slt.stitching.generate_train` | |
| `9_train_s2t.py` | `python -m lsc_slt.s2t.train` | `s2t/{args,loaders,normalization,optim,runtime,metrics,checkpoint,evaluate,dry_run}.py` |
| `9b_sweep_s2t.py` | `python -m lsc_slt.s2t.sweep` | |
| `10_eval_s2t.py` | `python -m lsc_slt.s2t.evaluate` | |
| `10_prepare_meddialog_en.py` | `python -m lsc_slt.synthetic.prepare_sentences` | |
| `11_translate_meddialog_vllm.py` | `python -m lsc_slt.synthetic.translate` | |
| `12_generate_meddialog_slt.py` | `python -m lsc_slt.synthetic.generate` | `synthetic/{t2g_cache,dry_run}.py` |
| `13_summarize_s2t_runs.py` | `python -m lsc_slt.s2t.summarize` | |
| `19_thesis_report.py` | `python -m lsc_slt.reporting.thesis_report` | `reporting/{runs,stats,output,sections,dry_run}.py` |
| `s2t_dataset.py`, `s2t_models.py` | (imported only) | `s2t/data.py`, `s2t/models.py` |

### SLURM wrappers

`#SBATCH` headers and training flags are unchanged. † = switched from `env-mt` to `env-slt`.

| Old | New |
|---|---|
| `4_run_m2m_training.sh` † | `slurm/t2g/train_m2m.sh` |
| `4_run_byt5_training.sh` † | `slurm/t2g/train_byt5.sh` |
| `5_run_check_predictions.sh` † | `slurm/t2g/check_predictions.sh` |
| `7_run_extract_3d.sh` | `slurm/poses/extract_poses.sh` |
| `8_run_stitch_eval.sh` † | `slurm/stitching/evaluate.sh` |
| `8b_run_stitch_train.sh` † | `slurm/stitching/generate_train.sh` |
| `9_run_train_s2t.sh` † | `slurm/s2t/train.sh` |
| `9b_run_sweep_s2t.sh` † | `slurm/s2t/sweep.sh` |
| `11_run_translate_meddialog.sh` | `slurm/synthetic/translate.sh` |
| `12_run_generate_meddialog_slt.sh` | `slurm/synthetic/generate.sh` |
| `13_run_s2t_meddialog_50k_joint.sh` | `slurm/s2t/meddialog50k_joint.sh` |
| `13_run_s2t_meddialog_50k_twostage.sh` | `slurm/s2t/meddialog50k_twostage.sh` |
| `13_run_s2t_upsample_sweep.sh` | `slurm/s2t/upsample_sweep.sh` |
| `14_run_decoding_grid.sh` | `slurm/s2t/decoding_grid.sh` |
| `15_run_phase0_stage2.sh` | `slurm/s2t/phase0_stage2.sh` |
| `16_run_full_stage1.sh` | `slurm/s2t/full_stage1.sh` |
| `17_run_full_stage2.sh` | `slurm/s2t/full_stage2.sh` |
| `18_run_final_seeds.sh` | `slurm/s2t/final_seeds.sh` |

### Documentation

| Old | New |
|---|---|
| `docs/1_t2g_pipeline.md` | `docs/t2g_pipeline.md` |
| `docs/2_stitching_and_eval.md` | `docs/stitching_and_eval.md` |
| `docs/3_openmed_synthetic_data.md` | `docs/synthetic_data.md` |
| `docs/4_s2t_qwen_training.md` | `docs/s2t_training.md` |

## Bugs fixed after the refactor

These four changes are in a commit of their own. They do not affect any existing result.

| Command | Before | Now |
|---|---|---|
| `s2t.sweep submit --only ...`, `s2t.sweep run --name ...` | crashed with a `TypeError` | select the named entries |
| `glosses.extract_raw` | wrote `raw_glosses.json` to the repo root | writes `data/raw_glosses.json`, where `glosses.normalize` reads it; stops without writing if it finds no glosses |
| `t2g.check_predictions` | loaded the fixed path `checkpoint-3640` | loads the best checkpoint of `models/m2m_t2g/`, like stitching and synthetic generation, and prints its path |
| `t2g.prepare_dataset` | counted ELAN time slots without a time as 0 ms | skips annotations that use them, like `poses.extract_clips` |

Running `glosses.extract_raw` and `glosses.normalize` now rebuilds the gloss maps from the corpus. Before, `normalize`
kept using the older list in `data/`. A leftover `raw_glosses.json` in the repo root is no longer used.

Keep the existing `data/t2g_dataset.jsonl`: the last fix does not require a new one, and a regenerated file can change
the train/validation/test split.

## What is not identical

- Help texts, some log lines and the "Replicates" command in the thesis report show the new names.
- Sign2Text no longer needs scipy and matplotlib just to start.
- The seven wrappers marked † run in `env-slt`. The three `slurm/t2g/` wrappers now also `cd` to the repo root.
- Every wrapper sets `PYTHONPATH`.
