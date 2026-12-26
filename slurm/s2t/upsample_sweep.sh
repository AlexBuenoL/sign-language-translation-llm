#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_upsample
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-4%5
#SBATCH --output=./logs/s2t_upsample_%A_%a.out

# --real_upsample ablation for the joint merge (q07_1.5b_conv_rel configuration), to choose K for the full run.
# The synthetic part is FIXED (all 50,000 rows of data/meddialog_stitched_50k.json, no --max_total_train), as in the
# final run, where all MedDialog rows are used and K is the only knob. Only K changes between array tasks:
#
#   idx  K   real positions  total/epoch  real fraction
#    0   1        2,228         52,228        4.3%
#    1   2        4,456         54,456        8.2%
#    2   5       11,140         61,140       18.2%     (re-run of the joint setting with fixed synthetic)
#    3  10       22,280         72,280       30.8%
#    4  20       44,560         94,560       47.1%
#    5  22       49,016         49,016      100%       control: real only, as many rows / steps as the 50k runs
#                                                     (no synthetic): is the gain the data or the extra training?
#
# Shared schedule (differs from the first joint run, identical for every task): 12 epochs, patience 4, min 6, so the
# cosine lr decays around the epoch where the first joint run peaked (7); per-epoch validation with beam 5, so the
# selected epoch is chosen on the metric that is reported.
# Submit:  sbatch slurm/s2t/upsample_sweep.sh                 (tasks 0-4, 5 GPUs in parallel)
#          sbatch --array=5 slurm/s2t/upsample_sweep.sh       (real-only control)
# Results: python -m lsc_slt.s2t.summarize
# A task whose models/<run>/results.json exists is skipped (resubmission-safe).

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

UPSAMPLE=(1 2 5 10 20 22)
K=${UPSAMPLE[$SLURM_ARRAY_TASK_ID]}
if [ "$SLURM_ARRAY_TASK_ID" -eq 5 ]; then
    RUN=q07_1.5b_conv_rel_real_up${K}
    DATA=(--real_upsample "$K")
else
    RUN=q07_1.5b_conv_rel_md50k_up${K}
    DATA=(--real_upsample "$K" --extra_train_json data/meddialog_stitched_50k.json)
fi
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192 --lr_pose 1e-4 --lr_backbone 2e-5)
SCHEDULE=(--epochs 12 --patience 4 --min_epochs 6 --num_beams 5)

if [ -f "models/$RUN/results.json" ]; then
    echo "$RUN already finished (models/$RUN/results.json) -> skipped"
    exit 0
fi
echo "task $SLURM_ARRAY_TASK_ID: $RUN (K=$K)"
python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" "${SCHEDULE[@]}" "${DATA[@]}" --no_final_eval "$@"
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
