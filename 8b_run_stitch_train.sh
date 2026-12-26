#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=stitch_train
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/stitch_train_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Same env as 8_run_stitch_eval.sh (numpy, scipy, matplotlib, sklearn). CPU only: ground-truth glosses, no T2G.
conda activate env-mt

# 3. Stitch the 2,232 train sentences; own-sentence clips only for lemmas with no other clip
#    (extra args are forwarded, e.g. --max_items 20, --no-own_clip_fallback)
cd /home/usuaris.new/alex.bueno/stitching
python -u 8b_generate_stitched_train.py "$@"
