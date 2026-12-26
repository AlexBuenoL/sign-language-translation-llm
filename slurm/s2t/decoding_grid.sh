#!/bin/bash
#SBATCH -A mt_max
#SBATCH -p mt
#SBATCH --qos=mt_max
#SBATCH --job-name=s2t_decgrid
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-8%5
#SBATCH --output=./logs/s2t_decgrid_%A_%a.out

# Re-decode existing checkpoints with repetition controls (no retraining). Each task loads one checkpoint once and
# decodes real val + test (beam 5) with every setting of s2t.evaluate.DECODING_GRID:
#   base (plain beam = results.json) | nr3 | nr4 (no_repeat_ngram_size) | rp1.1 | rp1.2 (repetition_penalty) | nr3_rp1.1
# The setting is selected on VAL only (BLEU, ties chrF) -> models/<run>/decoding_grid.json
# + {val,test}_predictions_beam5_dec-<name>.jsonl; results.json is not modified.
# Index 0 is the two-stage model (8/279 test outputs were repetition loops); the others get the same treatment so
# the comparison stays fair.
# Submit:  sbatch slurm/s2t/decoding_grid.sh                  (all 9, 5 at a time; ~30-45 min each)
#          sbatch --array=0 slurm/s2t/decoding_grid.sh        (two-stage only)
# Results: python -m lsc_slt.s2t.summarize --decoding
# Check:   python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

RUNS=(q07_1.5b_conv_rel_meddialog50k_ft q07_1.5b_conv_rel_meddialog50k_joint q07_1.5b_conv_rel_md50k_up5
      q07_1.5b_conv_rel_md50k_up10 q07_1.5b_conv_rel_md50k_up2 q07_1.5b_conv_rel_md50k_up1
      q07_1.5b_conv_rel_real_up22 baseline_qwen_st2 q07_1.5b_conv_rel_meddialog50k_pretrain)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
if [ -f "models/$RUN/decoding_grid.json" ]; then
    echo "$RUN: decoding_grid.json exists -> skipped (delete it to redo)"
    exit 0
fi
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --decoding_grid --num_beams 5 "$@"
