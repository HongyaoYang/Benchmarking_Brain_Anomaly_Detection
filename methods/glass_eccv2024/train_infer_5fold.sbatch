#!/bin/bash
#SBATCH --job-name=glass_5f_inf
#SBATCH --partition=gpua800
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/slurm_logs/glass_5f_inf_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/slurm_logs/glass_5f_inf_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
RUNNER=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/scripts/glass_mri_runner.py
RUN=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1
MODELS="$RUN/models"
HANDOFF="$RUN/handoff_GLASS_ECCV2024_5FoldEnsemble_seed_3141"

echo "=== GLASS 5-FOLD TRAIN + INFER START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

for FOLD in 1 2 3 4 5; do
  echo ">>> Training Fold $FOLD at $(date -Iseconds)"
  $PY $RUNNER --mode train --fold $FOLD --output-dir "$MODELS" --batch-size 8 --max-steps 3000 --image-size 288 --mining-steps 20 --seed 3141 --log-every 500
done

echo ">>> 5-Fold Ensemble Inference (527 patients) at $(date -Iseconds)"
$PY $RUNNER --mode infer --eval-folds 1 2 3 4 5 --output-dir "$MODELS" --handoff-dir "$HANDOFF" --method-name GLASS_ECCV2024_5FoldEnsemble --max-steps 3000 --image-size 288 --mining-steps 20 --infer-batch-size 50 --seed 3141

echo "=== GLASS COMPLETE: $(date -Iseconds) ==="
