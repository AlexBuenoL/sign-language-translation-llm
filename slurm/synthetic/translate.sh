#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=translate_meddialog
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=./logs/translate_meddialog_%A_%a.out

# 1. Initialize Conda for the subshell
source ~/miniconda3/etc/profile.d/conda.sh

# 2. Dedicated clean env with vllm (env-mt mixes in ~/.local packages and has an NCCL mismatch);
#    ignore ~/.local packages so they cannot shadow the env
conda activate env-vllm
unset LD_LIBRARY_PATH   # avoid a cluster-provided older libnccl/CUDA shadowing the pip-installed ones
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

# 3. Translate data/meddialog_en_sentences.jsonl (En->Ca). Extra args are forwarded, e.g.
#      sbatch slurm/synthetic/translate.sh --max_samples 2000                    (benchmark / smoke test)
#      sbatch --array=0-1 slurm/synthetic/translate.sh --num_shards 2            (2 parallel 2-GPU jobs)
#      sbatch slurm/synthetic/translate.sh --dtype float16                       (V100/T4)
#    Resumable: resubmitting the same command skips ids already in data/meddialog_ca_shard_<i>_of_<n>.jsonl.
#    In an array job --shard_id defaults to $SLURM_ARRAY_TASK_ID (unless passed explicitly).
cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed

EXTRA=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && " $* " != *" --shard_id "* ]]; then
    EXTRA+=(--shard_id "$SLURM_ARRAY_TASK_ID")
fi
python -u -m lsc_slt.synthetic.translate "${EXTRA[@]}" "$@"
