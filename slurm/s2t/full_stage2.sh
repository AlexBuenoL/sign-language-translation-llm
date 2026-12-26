#!/bin/bash
#SBATCH -A mt_max
#SBATCH -p mt
#SBATCH --qos=mt_max
#SBATCH --job-name=s2t_full_s2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-16%5
#SBATCH --output=./logs/s2t_full_s2_%A_%a.out

# Full-MedDialog Stage 2: the unchanged real-only fine-tune of the 50k two-stage model (Phase 0: val/test BLEU
# 10.38 / 9.94 over 3 seeds) applied to every Stage-1 candidate of slurm/s2t/full_stage1.sh. Recipe: q07 flags,
# --init_from <Stage 1>, real LSC-UPF train only, lr 3e-5 / 5e-6 cosine, 15 epochs / patience 5 / min 5; per-epoch
# val decode greedy WITH the nr3 repetition guard (selection on val BLEU); then s2t/evaluate.py (plain beam 5 ->
# results.json) and --decoding_grid (repetition setting chosen on val -> decoding_grid.json).
#
#   idx  run (models/<RUN>)                 Stage-1 checkpoint (models/...)                     used for
#    0   full_s2_md50k                      full_s1_md50k                       (best)         data scaling
#    1   full_s2_md100k                     full_s1_md100k                      (best)         data scaling
#    2   full_s2_md200k                     full_s1_md200k                      (best)         data scaling
#    3   full_s2_md400k                     full_s1_md400k                      (best)         data scaling
#    4   full_s2_mdall                      full_s1_mdall                       (best)         data scaling + final
#    5   full_s2_mdall_s100k                full_s1_mdall/milestones/samples_100000            Stage-1 length curve
#    6   full_s2_mdall_s200k                full_s1_mdall/milestones/samples_200000
#    7   full_s2_mdall_s400k                full_s1_mdall/milestones/samples_400000
#    8   full_s2_mdall_s800k                full_s1_mdall/milestones/samples_800000
#    9   full_s2_mdall_ep1                  full_s1_mdall/milestones/epoch_1    (1 pass)
#   10   full_s2_mdall_s1600k               full_s1_mdall/milestones/samples_1600000
#   11   full_s2_mdall_ep2                  full_s1_mdall/milestones/epoch_2
#   12   full_s2_mdall_s2400k               full_s1_mdall/milestones/samples_2400000
#   13   full_s2_mdall_ep3                  full_s1_mdall/milestones/epoch_3
#   14   full_s2_mdall_s3200k               full_s1_mdall/milestones/samples_3200000
#   15   full_s2_mdall_ep4                  full_s1_mdall/milestones/epoch_4
#   16   full_s2_legacy50k                  q07_1.5b_conv_rel_meddialog50k_pretrain            bridge to Phase 0
#                                           (the earlier 50k Stage 1: cosine, 20 epochs; only the Stage-2
#                                           val decoding differs from q07_1.5b_conv_rel_meddialog50k_ft)
# Milestones that the full run never reached (early stop) are skipped. The final Stage-1 checkpoint is the
# candidate with the best Stage-2 val BLEU (val-selected decoding): python -m lsc_slt.reporting.thesis_report prints it.
#
# Submit (after Stage 1):  sbatch slurm/s2t/full_stage2.sh             (17 tasks, 5 at a time, ~1.5-2 h each)
#                          sbatch --array=5-9 slurm/s2t/full_stage2.sh  (a subset, e.g. milestones while Stage 1 runs)
# A task whose Stage-1 checkpoint is not ready exits without error (resubmit it later); a finished task
# (decoding_grid.json) is skipped; an interrupted one resumes.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
export TOKENIZERS_PARALLELISM=false
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)
STAGE2=(--real_upsample 1 --epochs 15 --patience 5 --min_epochs 5 --lr_pose 3e-5 --lr_backbone 5e-6
        --val_no_repeat_ngram_size 3 --no_final_eval)
MS=full_s1_mdall/milestones

case "$SLURM_ARRAY_TASK_ID" in
    0)  RUN=full_s2_md50k;        SRC=full_s1_md50k ;;
    1)  RUN=full_s2_md100k;       SRC=full_s1_md100k ;;
    2)  RUN=full_s2_md200k;       SRC=full_s1_md200k ;;
    3)  RUN=full_s2_md400k;       SRC=full_s1_md400k ;;
    4)  RUN=full_s2_mdall;        SRC=full_s1_mdall ;;
    5)  RUN=full_s2_mdall_s100k;  SRC=$MS/samples_100000 ;;
    6)  RUN=full_s2_mdall_s200k;  SRC=$MS/samples_200000 ;;
    7)  RUN=full_s2_mdall_s400k;  SRC=$MS/samples_400000 ;;
    8)  RUN=full_s2_mdall_s800k;  SRC=$MS/samples_800000 ;;
    9)  RUN=full_s2_mdall_ep1;    SRC=$MS/epoch_1 ;;
    10) RUN=full_s2_mdall_s1600k; SRC=$MS/samples_1600000 ;;
    11) RUN=full_s2_mdall_ep2;    SRC=$MS/epoch_2 ;;
    12) RUN=full_s2_mdall_s2400k; SRC=$MS/samples_2400000 ;;
    13) RUN=full_s2_mdall_ep3;    SRC=$MS/epoch_3 ;;
    14) RUN=full_s2_mdall_s3200k; SRC=$MS/samples_3200000 ;;
    15) RUN=full_s2_mdall_ep4;    SRC=$MS/epoch_4 ;;
    16) RUN=full_s2_legacy50k;    SRC=q07_1.5b_conv_rel_meddialog50k_pretrain ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
echo "task $SLURM_ARRAY_TASK_ID: $RUN  <- models/$SRC"

if [ -f "models/$RUN/decoding_grid.json" ]; then
    echo "$RUN finished (decoding_grid.json) -> skipped"
    exit 0
fi
# a best checkpoint is final only once its Stage-1 run has finished; a milestone is final once it is complete
case "$SRC" in
    */milestones/*) READY="models/$SRC/norm_stats.pt" ;;
    q07_*)          READY="models/$SRC/norm_stats.pt" ;;
    *)              READY="models/$SRC/train_done.json" ;;
esac
if [ ! -f "$READY" ] || [ ! -f "models/$SRC/s2t_config.json" ]; then
    echo "Stage-1 checkpoint models/$SRC not ready ($READY missing: not reached / still training) -> skipped"
    exit 0
fi
if [ ! -f "models/$RUN/results.json" ]; then
    python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" --init_from "models/$SRC" "${STAGE2[@]}" "$@"
    python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
fi
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --decoding_grid --num_beams 5
