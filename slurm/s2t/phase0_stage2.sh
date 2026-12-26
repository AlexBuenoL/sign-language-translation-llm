#!/bin/bash
#SBATCH -A mt_max
#SBATCH -p mt
#SBATCH --qos=mt_max
#SBATCH --job-name=s2t_phase0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-5%5
#SBATCH --output=./logs/s2t_phase0_%A_%a.out

# Phase 0: Stage-2 variants on the existing 50k checkpoints, before the full-MedDialog run. Same protocol as the
# reference two-stage model q07_1.5b_conv_rel_meddialog50k_ft (val/test BLEU 10.40 / 10.28 with nr3 decoding):
# q07 model flags, 15 epochs / patience 5 / min 5, per-epoch greedy validation, then
#   s2t/evaluate.py (plain beam 5 -> results.json) + s2t/evaluate.py --decoding_grid (repetition controls, chosen on val)
#
#   idx  run (models/<RUN>)                                  init_from        change vs the reference _ft
#    0   q07_1.5b_conv_rel_meddialog50k_ft_lr0.5x             50k pretrain     lr_pose 1.5e-5, lr_backbone 2.5e-6
#    1   q07_1.5b_conv_rel_meddialog50k_ft_lr2x               50k pretrain     lr_pose 6e-5,   lr_backbone 1e-5
#    2   q07_1.5b_conv_rel_meddialog50k_ft_seed43             50k pretrain     --seed 43  (replicate)
#    3   q07_1.5b_conv_rel_meddialog50k_ft_seed44             50k pretrain     --seed 44  (replicate)
#    4   q07_1.5b_conv_rel_meddialog50k_ft_replay20           50k pretrain     + 557 synthetic rows (2,228 real + 557 = 2,785, 20%)
#    5   q07_1.5b_conv_rel_md50k_up5_ft                       joint up5        joint model -> real-only fine-tune
#
# Submit:  sbatch slurm/s2t/phase0_stage2.sh                (6 tasks, 5 at a time; ~1.5-2 h each)
#          sbatch --array=2,3 slurm/s2t/phase0_stage2.sh     (a subset)
# Results: python -m lsc_slt.s2t.summarize               (training curves, plain beam)
#          python -m lsc_slt.s2t.summarize --decoding    (with repetition controls: the numbers to compare)
# A finished task (models/<RUN>/decoding_grid.json) is skipped; one with results.json only re-runs the grid.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

PRE=models/q07_1.5b_conv_rel_meddialog50k_pretrain
UP5=models/q07_1.5b_conv_rel_md50k_up5
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)
STAGE2=(--epochs 15 --patience 5 --min_epochs 5)
LR_REF=(--lr_pose 3e-5 --lr_backbone 5e-6)

case "$SLURM_ARRAY_TASK_ID" in
    0) RUN=q07_1.5b_conv_rel_meddialog50k_ft_lr0.5x;  ARGS=(--init_from "$PRE" --real_upsample 1 --lr_pose 1.5e-5 --lr_backbone 2.5e-6) ;;
    1) RUN=q07_1.5b_conv_rel_meddialog50k_ft_lr2x;    ARGS=(--init_from "$PRE" --real_upsample 1 --lr_pose 6e-5 --lr_backbone 1e-5) ;;
    2) RUN=q07_1.5b_conv_rel_meddialog50k_ft_seed43;  ARGS=(--init_from "$PRE" --real_upsample 1 "${LR_REF[@]}" --seed 43) ;;
    3) RUN=q07_1.5b_conv_rel_meddialog50k_ft_seed44;  ARGS=(--init_from "$PRE" --real_upsample 1 "${LR_REF[@]}" --seed 44) ;;
    4) RUN=q07_1.5b_conv_rel_meddialog50k_ft_replay20; ARGS=(--init_from "$PRE" --real_upsample 1 "${LR_REF[@]}"
                                                            --extra_train_json data/meddialog_stitched_50k.json --max_total_train 2785) ;;
    5) RUN=q07_1.5b_conv_rel_md50k_up5_ft;            ARGS=(--init_from "$UP5" --real_upsample 1 "${LR_REF[@]}") ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
echo "task $SLURM_ARRAY_TASK_ID: $RUN  ${ARGS[*]}"

if [ -f "models/$RUN/decoding_grid.json" ]; then
    echo "$RUN finished (decoding_grid.json) -> skipped"
    exit 0
fi
if [ ! -f "models/$RUN/results.json" ]; then
    python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" "${STAGE2[@]}" "${ARGS[@]}" --no_final_eval "$@"
    python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
fi
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --decoding_grid --num_beams 5
