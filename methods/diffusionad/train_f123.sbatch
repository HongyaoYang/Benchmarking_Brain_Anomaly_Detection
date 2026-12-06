#!/bin/bash
#SBATCH --job-name=diffad_f123
#SBATCH --partition=gpua800
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/slurm_logs/train_f123_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/slurm_logs/train_f123_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
RUNNER=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/scripts/diffusionad_mri_runner.py
MODELS=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/models

echo "=== DIFFUSIONAD FOLDS 1-3 START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

for FOLD in 1 2 3; do
  echo ">>> Training Fold $FOLD at $(date -Iseconds)"
  $PY $RUNNER --mode train --fold $FOLD --output-dir "$MODELS" --batch-size 32 --max-steps 12000 --seed 3141 --log-every 500
done
echo "=== DIFFUSIONAD FOLDS 1-3 COMPLETE: $(date -Iseconds) ==="
