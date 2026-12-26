#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/s2t_train_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Same env as the T2G training (torch, transformers, sacrebleu) + peft for the Qwen LoRA
conda activate env-mt

# 3. Train the Sign2Text baseline; extra args are forwarded, e.g.
#      sbatch 9_run_train_s2t.sh --backbone qwen --pose_encoder conv1d_mlp --train_data real
#      sbatch 9_run_train_s2t.sh --backbone byt5 --pose_encoder linear --train_data stitched
#      sbatch 9_run_train_s2t.sh --backbone qwen --dry_run --dry_run_full_model   (GPU smoke test)
cd /home/usuaris.new/alex.bueno/stitching
python -u 9_train_s2t.py "$@"
