#!/bin/bash
#SBATCH --job-name=eval_7way_cpu
#SBATCH --partition=cpudebug
#SBATCH --account=zhenwei01_bio214
#SBATCH --qos=cpudebug
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/slurm_logs/eval_7way_cpu_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/slurm_logs/eval_7way_cpu_%j.err

set -euo pipefail
EVAL_PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
EVAL_DIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/paired_evaluation_7way

echo "=== 7-WAY CENTRAL PAIRED EVALUATION START: $(date -Iseconds) on $(hostname) ==="
$EVAL_PY /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py \
  --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/handoff_GLAD_ECCV2024_5FoldEnsemble_seed_3141 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/handoff_DiffusionAD_PixelSpace_5FoldEnsemble_seed_3141 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/runs/formal_dinomaly_v1/handoff_Dinomaly_CVPR2025_5FoldEnsemble_seed_3141 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/runs/formal_inp_former_v1/handoff_INP_Former_CVPR2025_5FoldEnsemble_seed_3141 \
  --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/handoff_GLASS_ECCV2024_5FoldEnsemble_seed_3141 \
  --output-dir "$EVAL_DIR" \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite

echo "=== 7-WAY EVALUATION COMPLETE: $(date -Iseconds) ==="
cat "$EVAL_DIR/method_summary_matrix.csv"
echo "--- PAIRED COMPARISONS ---"
cat "$EVAL_DIR/paired_primary_comparisons.csv"
