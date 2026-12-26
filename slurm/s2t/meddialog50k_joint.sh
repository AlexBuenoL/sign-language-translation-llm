#!/bin/bash
#SBATCH -A mt
#SBATCH -p mt
#SBATCH --job-name=s2t_md50k_joint
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=./logs/s2t_md50k_joint_%j.out

# Stage 6, merging method 1: upsampled joint merge of LSC-UPF real + MedDialog stitched, with the selected
# baseline configuration q07_1.5b_conv_rel (s2t/sweep.py GRID) unchanged.
#   training set = 5 x 2,228 real (11,140 positions) + 38,860 of the 50,000 MedDialog rows (seeded subset) = 50,000
#                  rows, reshuffled every epoch; early stopping / selection on the REAL val split (279)
#   then s2t/evaluate.py decodes real val + test (279 + 279, beam 5) -> models/<RUN>/results.json
# Submit:  sbatch slurm/s2t/meddialog50k_joint.sh            (extra args go to s2t/train.py, e.g. --seed 43)
# Check:   python -m lsc_slt.s2t.train --dry_run --dry_run_pipeline --backbone qwen

source ~/miniconda3/etc/profile.d/conda.sh
conda activate env-slt
export PYTHONNOUSERSITE=1                 # no ~/.local packages shadowing the env's torch / transformers
set -eo pipefail

cd /home/usuaris.new/alex.bueno/stitching
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"      # run from the checkout, no pip install needed
python -c "import sys, torch; ok = torch.cuda.is_available(); print(f'torch {torch.__version__} (CUDA {torch.version.cuda}), GPU available: {ok}'); sys.exit(0 if ok else 1)"

RUN=q07_1.5b_conv_rel_meddialog50k_joint
Q07=(--backbone qwen --model_name Qwen/Qwen2.5-1.5B-Instruct --pose_encoder conv1d_mlp
     --features relative --standardize --max_target_length 192)

python -u -m lsc_slt.s2t.train --run_name "$RUN" "${Q07[@]}" \
    --epochs 20 --patience 5 --min_epochs 8 --lr_pose 1e-4 --lr_backbone 2e-5 \
    --real_upsample 5 --extra_train_json data/meddialog_stitched_50k.json --max_total_train 50000 \
    --no_final_eval "$@"

python -u -m lsc_slt.s2t.evaluate --checkpoint "models/$RUN" --splits val test --num_beams 5 --strict_norm_stats
