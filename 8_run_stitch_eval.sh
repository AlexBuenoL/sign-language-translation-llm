#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=stitch_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/stitch_eval_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Activate the T2G environment (torch + transformers; also needs scipy, and matplotlib for the GIFs)
conda activate env-mt

# 3. Stitch + evaluate the 279 validation sentences (extra args are forwarded, e.g. --max_samples 20)
cd /home/usuaris.new/alex.bueno/stitching
python -u 8_stitch_and_eval.py "$@"
