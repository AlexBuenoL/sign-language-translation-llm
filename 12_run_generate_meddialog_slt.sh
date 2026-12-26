#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=meddialog_slt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/meddialog_slt_%j.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. T2G environment (torch + transformers + sentencepiece for M2M100; scipy + matplotlib for 8_stitch_and_eval.py);
#    ignore ~/.local packages so they cannot shadow the env
conda activate env-slt
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

# 3. MedDialog Catalan shards -> T2G (cached in data/meddialog_t2g_cache.jsonl) -> coverage gate -> stitched poses.
#    Extra args are forwarded, e.g.
#      sbatch 12_run_generate_meddialog_slt.sh --max_kept 2000      (smoke test: T2G sent/s in the log)
#      sbatch 12_run_generate_meddialog_slt.sh --max_kept 50000     (first iteration -> data/meddialog_stitched_50k.json)
#      sbatch 12_run_generate_meddialog_slt.sh                      (everything -> data/meddialog_stitched.json)
#    Resumable: rows already in the T2G cache are not decoded again; identical .npy files are not rewritten.
cd /home/usuaris.new/alex.bueno/stitching

# T2G would silently fall back to the CPU (e.g. torch built for a newer CUDA than the node driver): stop instead
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 'ERROR: torch cannot use the GPU')" || exit 1

python -u 12_generate_meddialog_slt.py "$@"
