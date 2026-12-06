#!/bin/bash
set -euo pipefail
export TMPDIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp
export HF_HUB_OFFLINE=1
HANDOFF_GLAD="/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/handoff_GLAD_ECCV2024_5FoldEnsemble_seed_3141"
BASELINE_A=/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026
CANDIDATE_B=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141
EVAL_3WAY="/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/paired_evaluation_3way_A_B_GLAD"

echo "=== GLAD 5-FOLD ENSEMBLE INFERENCE START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
"/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python" "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/scripts/glad_mri_runner.py"   --mode infer   --eval-folds 1 2 3 4 5   --output-dir "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/models"   --handoff-dir "$HANDOFF_GLAD"   --method-name GLAD_ECCV2024_5FoldEnsemble   --max-steps 4000   --resolution 256   --infer-batch-size 50   --seed 3141

echo "=== RUNNING 3-WAY CENTRAL PAIRED EVALUATOR (A vs B vs GLAD) ==="
"/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python" /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py   --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data   --submission-root "$BASELINE_A"   --submission-root "$CANDIDATE_B"   --submission-root "$HANDOFF_GLAD"   --output-dir "$EVAL_3WAY"   --bootstrap-repeats 1000   --bootstrap-seed 2026   --overwrite

echo "=== 3-WAY EVALUATION COMPLETE: $(date -Iseconds) ==="
cat "$EVAL_3WAY/method_summary_matrix.csv"
echo "--- PAIRED COMPARISONS ---"
cat "$EVAL_3WAY/paired_primary_comparisons.csv"
