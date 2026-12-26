#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=extract_3d
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --output=./logs/extract_3d_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Activate your specific conda environment
conda activate env-pose
export PYTHONNOUSERSITE=1

# 3. Run the extraction (resumable: existing .npy files are skipped). Default: --only all
#    (vocab + train + val + test). Extra args are forwarded, e.g. --only train --max_items 20
cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
export OMP_NUM_THREADS=2 GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=2
python -u -m lsc_slt.poses.extract_poses --workers 8 "$@"
