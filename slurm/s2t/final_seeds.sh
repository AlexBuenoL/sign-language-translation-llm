#!/bin/bash
#SBATCH -A mt_max
#SBATCH -p mt
#SBATCH --qos=mt_max
#SBATCH --job-name=s2t_final_seeds
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-1
#SBATCH --output=./logs/s2t_final_seeds_%A_%a.out

# Replicates of the selected full-MedDialog model, for mean +- sd in the thesis. Argument: the Stage-2 run that
# reporting/thesis_report.py selected (best Stage-2 val BLEU among the slurm/s2t/full_stage2.sh candidates), e.g.
#   sbatch slurm/s2t/final_seeds.sh full_s2_mdall_ep2
# Its own --init_from (s2t_config.json) is reused; everything except the seed is identical to slurm/s2t/full_stage2.sh.
#
#   idx  run                       what
#    0   <SEL>_seed43              Stage 2 again, --seed 43   (seed 42 = <SEL> itself)
#    1   <SEL>_seed44              Stage 2 again, --seed 44
#    2   <SEL>_s1seed43            optional: Stage 2 (seed 42) from the same checkpoint of the Stage-1 replicate
#                                  full_s1_mdall_seed43 (sbatch --array=5 slurm/s2t/full_stage1.sh first; only for a
#                                  candidate of the full run). Submit with --array=2.
# A finished task (decoding_grid.json) is skipped; an interrupted one resumes.

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
export TOKENIZERS_PARALLELISM=false
set -eo pipefail

SEL="$1"
if [ -z "$SEL" ]; then
    echo "usage: sbatch slurm/s2t/final_seeds.sh <selected Stage-2 run, e.g. full_s2_mdall_ep2>"
    exit 1
fi
shift
cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
if [ ! -f "models/$SEL/s2t_config.json" ]; then
    echo "models/$SEL is not a checkpoint"
    exit 1
fi
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

INIT=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['init_from'])" "models/$SEL/s2t_config.json")
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)
STAGE2=(--real_upsample 1 --epochs 15 --patience 5 --min_epochs 5 --lr_pose 3e-5 --lr_backbone 5e-6
        --val_no_repeat_ngram_size 3 --no_final_eval)

case "$SLURM_ARRAY_TASK_ID" in
    0) RUN=${SEL}_seed43;   SEED=43 ;;
    1) RUN=${SEL}_seed44;   SEED=44 ;;
    2) RUN=${SEL}_s1seed43; SEED=42
       case "$INIT" in
           */full_s1_mdall|*/full_s1_mdall/*) INIT=${INIT/full_s1_mdall/full_s1_mdall_seed43} ;;
           *) echo "$SEL does not come from full_s1_mdall: no Stage-1 replicate"; exit 1 ;;
       esac ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
echo "task $SLURM_ARRAY_TASK_ID: $RUN  <- $INIT  (seed $SEED)"

if [ -f "models/$RUN/decoding_grid.json" ]; then
    echo "$RUN finished (decoding_grid.json) -> skipped"
    exit 0
fi
if [ ! -f "$INIT/s2t_config.json" ] || [ ! -f "$INIT/norm_stats.pt" ]; then
    echo "$INIT not ready -> skipped"
    exit 0
fi
if [ ! -f "models/$RUN/results.json" ]; then
    python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" --init_from "$INIT" "${STAGE2[@]}" --seed "$SEED" "$@"
    python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
fi
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --decoding_grid --num_beams 5
