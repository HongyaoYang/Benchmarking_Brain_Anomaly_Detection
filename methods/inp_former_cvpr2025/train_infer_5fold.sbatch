#!/bin/bash
#SBATCH --job-name=inp_5f_inf
#SBATCH --partition=gpua800
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/runs/formal_inp_former_v1/slurm_logs/inp_5f_inf_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/runs/formal_inp_former_v1/slurm_logs/inp_5f_inf_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
RUNNER=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/scripts/inp_former_mri_runner.py
RUN=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/runs/formal_inp_former_v1
MODELS="$RUN/models"
HANDOFF="$RUN/handoff_INP_Former_CVPR2025_5FoldEnsemble_seed_3141"

echo "=== INP-FORMER 5-FOLD TRAIN + INFER START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

for FOLD in 1 2 3 4 5; do
  echo ">>> Training Fold $FOLD at $(date -Iseconds)"
  $PY $RUNNER --mode train --fold $FOLD --output-dir "$MODELS" --batch-size 16 --max-steps 5000 --image-size 392 --inp-num 6 --seed 3141 --log-every 500
done

echo ">>> 5-Fold Ensemble Inference (527 patients) at $(date -Iseconds)"
$PY $RUNNER --mode infer --eval-folds 1 2 3 4 5 --output-dir "$MODELS" --handoff-dir "$HANDOFF" --method-name INP_Former_CVPR2025_5FoldEnsemble --max-steps 5000 --image-size 392 --inp-num 6 --infer-batch-size 50 --seed 3141

echo "=== INP-FORMER COMPLETE: $(date -Iseconds) ==="
