#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_sweep
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/s2t_sweep_%A_%a.out

# One task of the Stage 4 baseline sweep: the array index selects the GRID entry of s2t/sweep.py.
# Submit through the launcher (skips finished runs, sets the array range / concurrency):
#      python -m lsc_slt.s2t.sweep submit --concurrency 1
#      python -m lsc_slt.s2t.sweep submit --only b01,b06 --seed 43        (extra seed replicates)
# or directly:  sbatch --array=0-24%1 slurm/s2t/sweep.sh

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Same env as slurm/s2t/train.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -u -m lsc_slt.s2t.sweep run --index "$SLURM_ARRAY_TASK_ID" "$@"
