#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=byt5_train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/byt5_training_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Activate your specific conda environment
conda activate env-mt

# 3. Run your Python training script
python -u 4_byt5_training.py