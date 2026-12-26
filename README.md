# Sign2Text for Catalan Sign Language with stitched synthetic data

This project translates Catalan Sign Language (LSC) into Catalan text. The input is a sequence of 3D body, hand
and face keypoints; the output is a Catalan sentence written by an open-source language model (Qwen2.5 with LoRA,
or ByT5).

Parallel LSC data is scarce: the LSC-UPF corpus gives 2,232 training, 279 validation and 279 test sentences. The
project tests whether synthetic data helps. English medical dialogues (MedDialog) are translated to Catalan,
converted to LSC glosses, and turned into 3D pose sequences by stitching together sign clips cut from the corpus.

## Main result so far

Corpus BLEU on real LSC-UPF sentences (beam 5, repetition setting chosen on validation):

| Sign2Text model (Qwen2.5-1.5B + LoRA) | Val BLEU | Test BLEU |
|---|---|---|
| Real data only (baseline) | 4.55 | 4.20 |
| Real data only, repeated 22× (same training amount as a 50k run) | 5.87 | 6.90 |
| **50,000 synthetic sentences, then real data** (3 seeds) | **10.38 ± 0.07** | **9.94 ± 0.38** |

All experiments are described in [docs/s2t_training.md](docs/s2t_training.md).

## Pipeline

```
LSC-UPF .eaf + video ─┬─ glosses ── t2g (Catalan → gloss model) ─────────────┐
                      └─ poses (one 3D clip per gloss) ── stitching ─────────┤
MedDialog (English) ───── synthetic: translate → glosses → stitched poses ◄──┘
                                          │
real poses + Catalan text ─────────────── s2t: train, evaluate, compare ── reporting
```

## Repository layout

| Path | Contents |
|---|---|
| `src/lsc_slt/glosses` | Extraction and normalization of the LSC-UPF gloss annotations |
| `src/lsc_slt/t2g` | Text-to-gloss dataset, training (M2M100, ByT5) and inference |
| `src/lsc_slt/poses` | Gloss video clips, MediaPipe 3D poses, visual checks |
| `src/lsc_slt/stitching` | Clip selection, transitions and filtering, quality evaluation, stitched train set |
| `src/lsc_slt/synthetic` | MedDialog sentences, English → Catalan translation, synthetic pose generation |
| `src/lsc_slt/s2t` | Sign2Text data, models, training, evaluation, sweep and result tables |
| `src/lsc_slt/reporting` | Thesis tables, figures and significance tests |
| `slurm/` | One SLURM wrapper per job, grouped by stage; the record of every experiment that was run |
| `envs/` | Conda environments |
| `docs/` | Design and results of each stage; [docs/MIGRATION.md](docs/MIGRATION.md) maps the old script names |
| `tests/` | `pytest` suite: runs the pipeline's dry runs on CPU |

`data/`, `models/`, `logs/` and `reports/` are not in git. They hold the corpus, checkpoints and outputs, and live
in the repository root on the cluster. The LSC-UPF corpus itself is not distributed here.

## Setup

The three environments cannot be merged: MediaPipe needs numpy < 2, and vLLM pins its own torch.

```bash
conda env create -f envs/env-slt.yml     # text-to-gloss, stitching, Sign2Text, report
conda env create -f envs/env-pose.yml    # 3D pose extraction
conda env create -f envs/env-vllm.yml    # translation with vLLM
```

There is nothing to install for the package itself. Run commands from the repository root with

```bash
export PYTHONPATH=src
```

(the SLURM wrappers do this themselves), or install it once per environment with `pip install -e . --no-deps`.
Keep `--no-deps` on the cluster: it stops pip from replacing the CUDA 12.8 build of torch.

Paths and accounts are those of the original cluster. To run elsewhere, change `BASE_DIR` and `LSC_UPF_DIR` in
[src/lsc_slt/utils/paths.py](src/lsc_slt/utils/paths.py), and the `#SBATCH` and `cd` lines of the wrappers.

## Running the pipeline

Run from the repository root. The modules in `glosses` and `t2g` take no options and start at once, even with
`--help`. All others list their options with `--help`, and most have a `--dry_run` that needs no GPU.

| Stage | Command | Main output |
|---|---|---|
| 1. Glosses | `python -m lsc_slt.glosses.extract_raw`<br>`python -m lsc_slt.glosses.normalize` | `data/raw_to_clean_map.json`, `data/clean_to_raw_map.json` |
| 2. Text-to-gloss | `python -m lsc_slt.t2g.prepare_dataset` (see the warning below)<br>`sbatch slurm/t2g/train_m2m.sh` | `data/t2g_dataset.jsonl`, `models/m2m_t2g/` |
| 3. Clips and 3D poses | `python -m lsc_slt.poses.extract_clips`<br>`sbatch slurm/poses/extract_poses.sh` | `data/raw_gloss_to_poses.json`, `data/{train,val,test}_gt_poses.json` |
| 4. Stitching | `sbatch slurm/stitching/evaluate.sh` | `logs/stitching_eval_report.json` |
| 5. Translation | `python -m lsc_slt.synthetic.prepare_sentences`<br>`sbatch --array=0-1 slurm/synthetic/translate.sh --num_shards 2` | `data/meddialog_ca_shard_{0,1}_of_2.jsonl` |
| 6. Synthetic poses | `sbatch slurm/synthetic/generate.sh --max_kept 50000` | `data/meddialog_stitched_50k.json` |
| 7. Sign2Text | `python -m lsc_slt.s2t.sweep submit` (baseline selection)<br>`sbatch slurm/s2t/meddialog50k_twostage.sh` | `models/<run>/results.json` |
| 8. Report | `python -m lsc_slt.reporting.thesis_report` | `reports/thesis/` |

> **Do not regenerate `data/t2g_dataset.jsonl` if you have it.** The order of its lines defines the 80/10/10 split,
> and that order depends on how the file system lists the `.eaf` files. A regenerated file can move sentences
> between train, validation and test, which invalidates every existing result.

The runs on all MedDialog sentences use `slurm/s2t/full_stage1.sh`, `full_stage2.sh` and `final_seeds.sh`, in that
order. Interrupted runs continue when the same command is submitted again.

## Reproducing the 50k two-stage result

You need the real poses (stages 1–3), `models/m2m_t2g/` and the MedDialog translations (stage 5).

**If `models/` already holds the original runs, move these folders away first.** Stage 2 would otherwise retrain
into the same folder and overwrite the reference model:

```bash
mkdir -p models/original
mv models/q07_1.5b_conv_rel_meddialog50k_{pretrain,ft,ft_seed43,ft_seed44} models/original/
```

1. Generate the 50,000 synthetic pairs:
   ```bash
   sbatch slurm/synthetic/generate.sh --max_kept 50000
   ```
2. Train on the synthetic pairs, then fine-tune on the real sentences. This writes
   `models/q07_1.5b_conv_rel_meddialog50k_pretrain/` and `..._ft/`:
   ```bash
   sbatch slurm/s2t/meddialog50k_twostage.sh
   ```
3. When step 2 has finished, train the second stage with seeds 43 and 44, and decode the first model with the
   repetition settings (the best one is chosen on validation):
   ```bash
   sbatch --array=2-3 slurm/s2t/phase0_stage2.sh
   sbatch --array=0 slurm/s2t/decoding_grid.sh
   ```
4. Print the table:
   ```bash
   python -m lsc_slt.s2t.summarize --decoding
   ```

Expect values in the range of the three original seeds, 10.38 ± 0.07 validation and 9.94 ± 0.38 test BLEU, not the
exact numbers: the order in which the trainer visits the data changed after those runs. A later run of the second
stage from the original first-stage model (`full_s2_legacy50k`, with repetition-guarded validation) gave 10.58 on
validation and 9.48 on test.

## Tests

```bash
pip install -e ".[t2g,stitching,s2t,report,dev]"     # on a workstation, not on the cluster
pytest -q
```

The suite takes one to two minutes on CPU. It runs the dry runs with tiny random models and synthetic skeletons,
and checks the data split, the gloss maps, the command-line options and the SLURM wrappers. The first run downloads
the Qwen and ByT5 tokenizers. Tests that need the JSON manifests in `data/` are skipped if those are missing.

## Licence

The code is released under the [MIT licence](LICENSE). The licence does not cover the LSC-UPF corpus, the MedDialog
dataset or the pretrained models (Qwen, ByT5, M2M100, SalamandraTA), which have their own terms.
