#!/bin/bash
#SBATCH --job-name=dino_5f_ev
#SBATCH --partition=gpua800
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/runs/formal_dinomaly_v1/slurm_logs/dino_5f_ev_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/runs/formal_dinomaly_v1/slurm_logs/dino_5f_ev_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
EVAL_PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
RUNNER=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/scripts/dinomaly_mri_runner.py
RUN=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/runs/formal_dinomaly_v1
MODELS="$RUN/models"
HANDOFF="$RUN/handoff_Dinomaly_CVPR2025_5FoldEnsemble_seed_3141"
EVAL_DIR="$RUN/paired_evaluation_5way_A_B_GLAD_DiffAD_Dinomaly"

BASELINE_A=/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026
CANDIDATE_B=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141
HANDOFF_GLAD=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/handoff_GLAD_ECCV2024_5FoldEnsemble_seed_3141
HANDOFF_DIFFAD=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/handoff_DiffusionAD_PixelSpace_5FoldEnsemble_seed_3141

echo "=== DINOMALY 5-FOLD TRAIN + INFER + EVAL START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

for FOLD in 1 2 3 4 5; do
  echo ">>> Training Fold $FOLD at $(date -Iseconds)"
  $PY $RUNNER --mode train --fold $FOLD --output-dir "$MODELS" --batch-size 16 --max-steps 5000 --image-size 392 --seed 3141 --log-every 500
done

echo ">>> 5-Fold Ensemble Inference (527 patients) at $(date -Iseconds)"
$PY $RUNNER --mode infer --eval-folds 1 2 3 4 5 --output-dir "$MODELS" --handoff-dir "$HANDOFF" --method-name Dinomaly_CVPR2025_5FoldEnsemble --max-steps 5000 --image-size 392 --infer-batch-size 50 --seed 3141

SUB_ARGS=(--submission-root "$BASELINE_A" --submission-root "$CANDIDATE_B" --submission-root "$HANDOFF_GLAD")
if [ -f "$HANDOFF_DIFFAD/integrity/SHA256SUMS" ]; then
  SUB_ARGS+=(--submission-root "$HANDOFF_DIFFAD")
fi
SUB_ARGS+=(--submission-root "$HANDOFF")

echo ">>> Central Paired Evaluation at $(date -Iseconds)"
$EVAL_PY /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py \
  --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data \
  "${SUB_ARGS[@]}" \
  --output-dir "$EVAL_DIR" \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite

echo "=== DINOMALY EVALUATION COMPLETE: $(date -Iseconds) ==="
cat "$EVAL_DIR/method_summary_matrix.csv"
echo "--- PAIRED COMPARISONS ---"
cat "$EVAL_DIR/paired_primary_comparisons.csv"
