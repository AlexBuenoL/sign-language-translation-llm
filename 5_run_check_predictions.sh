#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=m2m_preds
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/m2m_preds_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Activate your specific conda environment
conda activate env-mt

# 3. Run your Python training script
python -u 5_check_predictions.py