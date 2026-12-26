#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/s2t_sweep_%A_%a.out

# One task of the Stage 4 baseline sweep: the array index selects the GRID entry of 9b_sweep_s2t.py.
# Submit through the launcher (skips finished runs, sets the array range / concurrency):
#      python 9b_sweep_s2t.py submit --concurrency 1
#      python 9b_sweep_s2t.py submit --only b01,b06 --seed 43        (extra seed replicates)
# or directly:  sbatch --array=0-24%1 9b_run_sweep_s2t.sh

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Same env as 9_run_train_s2t.sh
conda activate env-mt

cd /home/usuaris.new/alex.bueno/stitching
python -u 9b_sweep_s2t.py run --index "$SLURM_ARRAY_TASK_ID" "$@"
