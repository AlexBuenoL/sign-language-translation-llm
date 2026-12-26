#!/bin/bash
#SBATCH -A mt_max
#SBATCH -p mt
#SBATCH --qos=mt_max
#SBATCH --job-name=s2t_full_s1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-4%5
#SBATCH --output=./logs/s2t_full_s1_%A_%a.out

# Full-MedDialog Stage 1 (synthetic-only pre-training), one GPU per task. Tasks 0-3 are the data-scaling runs on
# nested prefixes of data/meddialog_stitched.json (the manifest is a seeded shuffle, so a prefix is a random sample
# and 50k is inside 100k is inside 200k ...; its first 50k rows are the earlier data/meddialog_stitched_50k.json);
# task 4 is the full run (all ~834k rows) with milestone checkpoints.
#
#   idx  run (models/<RUN>)     synthetic rows   extra
#    0   full_s1_md50k          50,000
#    1   full_s1_md100k         100,000
#    2   full_s1_md200k         200,000
#    3   full_s1_md400k         400,000
#    4   full_s1_mdall          all (~834k)      milestones at 0.1/0.2/0.4/0.8/1.6/2.4/3.2M samples + every epoch end
#    5   full_s1_mdall_seed43   all              optional Stage-1 replicate (--seed 43), same milestones; submit
#                                                with --array=5 only if the full run is selected and time allows
#
# Same protocol for every size (q07 model flags, lr 1e-4 / 2e-5): warmup 50k samples, then a CONSTANT lr (the
# length is only an upper bound; Stage 2 is the decay phase); evaluation on the real val set every 50k samples with
# greedy nr3-guarded decoding, best checkpoint by val chrF (Stage-1 val BLEU is ~2 and too noisy to select on);
# at least 1M samples, then early stop after 10 evaluations (500k samples) without improvement; at most 3.4M
# samples (~4 passes over the full set). Stage-1 numbers are only a proxy: the checkpoint that is finally used is
# chosen by Stage-2 val BLEU (slurm/s2t/full_stage2.sh), which is why the full run also keeps milestones.
#
# Time limits: the resume state (<run>/last/) is written after every evaluation (~every 45 min); re-running the
# same task continues there, and a finished task (train_done.json) only runs the evaluation. Chain resubmissions:
#   J=$(sbatch --parsable slurm/s2t/full_stage1.sh)
#   for i in 1 2 3; do J=$(sbatch --parsable --dependency=afterany:$J slurm/s2t/full_stage1.sh); done
# Afterwards s2t/evaluate.py writes results.json (plain beam 5) + decoding_grid.json for the best checkpoint.
# Check: python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen   (long-run / resume checks included)

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
export TOKENIZERS_PARALLELISM=false
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

MANIFEST=data/meddialog_stitched.json
if [ ! -f "$MANIFEST" ]; then
    echo "$MANIFEST missing: run the full generation first (slurm/synthetic/generate.sh without --max_kept)"
    exit 1
fi
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)
STAGE1=(--real_upsample 0 --extra_train_json "$MANIFEST" --extra_subset prefix
        --lr_pose 1e-4 --lr_backbone 2e-5 --lr_schedule constant --warmup_samples 50000
        --eval_every_samples 50000 --patience 10 --min_train_samples 1000000 --max_train_samples 3400000
        --select_metric chrf --val_no_repeat_ngram_size 3
        --preload_max_rows 60000 --num_workers 3 --no_final_eval)
MILESTONES=(--save_epoch_ends --save_at_samples 100000 200000 400000 800000 1600000 2400000 3200000)

case "$SLURM_ARRAY_TASK_ID" in
    0) RUN=full_s1_md50k;        ARGS=(--max_total_train 50000) ;;
    1) RUN=full_s1_md100k;       ARGS=(--max_total_train 100000) ;;
    2) RUN=full_s1_md200k;       ARGS=(--max_total_train 200000) ;;
    3) RUN=full_s1_md400k;       ARGS=(--max_total_train 400000) ;;
    4) RUN=full_s1_mdall;        ARGS=("${MILESTONES[@]}") ;;
    5) RUN=full_s1_mdall_seed43; ARGS=("${MILESTONES[@]}" --seed 43) ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
echo "task $SLURM_ARRAY_TASK_ID: $RUN  ${ARGS[*]}"

if [ -f "models/$RUN/decoding_grid.json" ]; then
    echo "$RUN finished and evaluated (decoding_grid.json) -> skipped"
    exit 0
fi
python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" "${STAGE1[@]}" "${ARGS[@]}" "$@"
if [ ! -f "models/$RUN/train_done.json" ]; then
    echo "$RUN not finished (no train_done.json) -> resubmit this task to continue"
    exit 0
fi
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --decoding_grid --num_beams 5
