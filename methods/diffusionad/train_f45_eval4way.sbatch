#!/bin/bash
#SBATCH --job-name=diffad_f45_ev
#SBATCH --partition=gpua800
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/slurm_logs/train_f45_ev_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/slurm_logs/train_f45_ev_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
EVAL_PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
RUNNER=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/scripts/diffusionad_mri_runner.py
RUN=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1
MODELS="$RUN/models"
HANDOFF="$RUN/handoff_DiffusionAD_PixelSpace_5FoldEnsemble_seed_3141"
EVAL_4WAY="$RUN/paired_evaluation_4way_A_B_GLAD_DiffAD"

BASELINE_A=/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026
CANDIDATE_B=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141
HANDOFF_GLAD=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/handoff_GLAD_ECCV2024_5FoldEnsemble_seed_3141

echo "=== DIFFUSIONAD FOLDS 4-5 + INFER + 4-WAY EVAL START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

for FOLD in 4 5; do
  echo ">>> Training Fold $FOLD at $(date -Iseconds)"
  $PY $RUNNER --mode train --fold $FOLD --output-dir "$MODELS" --batch-size 32 --max-steps 12000 --seed 3141 --log-every 500
done

echo ">>> 5-Fold Ensemble Inference (527 patients) at $(date -Iseconds)"
$PY $RUNNER --mode infer --eval-folds 1 2 3 4 5 --output-dir "$MODELS" --handoff-dir "$HANDOFF" --method-name DiffusionAD_PixelSpace_5FoldEnsemble --max-steps 12000 --seed 3141

echo ">>> 4-Way Central Paired Evaluation (A vs B vs GLAD vs DiffusionAD) at $(date -Iseconds)"
$EVAL_PY /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py \
  --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data \
  --submission-root "$BASELINE_A" \
  --submission-root "$CANDIDATE_B" \
  --submission-root "$HANDOFF_GLAD" \
  --submission-root "$HANDOFF" \
  --output-dir "$EVAL_4WAY" \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite

echo "=== 4-WAY EVALUATION COMPLETE: $(date -Iseconds) ==="
cat "$EVAL_4WAY/method_summary_matrix.csv"
echo "--- PAIRED COMPARISONS ---"
cat "$EVAL_4WAY/paired_primary_comparisons.csv"
