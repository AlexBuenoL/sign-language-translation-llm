#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_md50k_2stage
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/s2t_md50k_twostage_%j.out

# Stage 6, merging method 2: synthetic pre-training, then real fine-tuning, with the q07_1.5b_conv_rel configuration.
#   Stage 1  MedDialog stitched only (50,000 rows, --real_upsample 0), q07 schedule; early stopping on REAL val.
#            Standardization stats are computed on the synthetic data -> models/<PRE>/norm_stats.pt
#   Stage 2  real LSC-UPF train only (2,228), initialised from Stage 1 (pose encoder + LoRA adapter, same
#            norm_stats.pt), fresh optimizer / cosine schedule, lower learning rates.
#   After each stage s2t/evaluate.py decodes real val + test (279 + 279, beam 5) -> models/<run>/results.json
# A finished Stage 1 (models/<PRE>/results.json present) is not retrained when the job is resubmitted.
# Submit:  sbatch slurm/s2t/meddialog50k_twostage.sh
# Check:   python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

PRE=q07_1.5b_conv_rel_meddialog50k_pretrain
FT=q07_1.5b_conv_rel_meddialog50k_ft
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)

# ---- Stage 1: synthetic-only pre-training
if [ -f "models/$PRE/results.json" ] && [ -f "models/$PRE/pose_encoder.pt" ]; then
    echo "Stage 1 already finished (models/$PRE/results.json) -> skipped"
else
    python -u -m lsc_slt.s2t.train --run_name "$PRE" "${Q07[@]}" \
        --epochs 20 --patience 5 --min_epochs 8 --lr_pose 1e-4 --lr_backbone 2e-5 \
        --real_upsample 0 --extra_train_json data/meddialog_stitched_50k.json \
        --no_final_eval
    python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$PRE" --splits val test --num_beams 5 --strict_norm_stats
fi

# ---- Stage 2: real-only fine-tuning from the Stage-1 checkpoint
python -u -m lsc_slt.s2t.train --run_name "$FT" "${Q07[@]}" --init_from "models/$PRE" \
    --epochs 15 --patience 5 --min_epochs 5 --lr_pose 3e-5 --lr_backbone 5e-6 \
    --real_upsample 1 \
    --no_final_eval
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$FT" --splits val test --num_beams 5 --strict_norm_stats
