#!/bin/bash
set -euo pipefail
RUNS=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
HANDOFF="$RUNS/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141"
BASELINE_A=/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026
EVAL_OUT="$RUNS/paired_evaluation_A_vs_B"

export TMPDIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp
mkdir -p "$TMPDIR"

"$PY" "$RUNS/scripts/predict_and_package_5fold.py" \
  --runs-root "$RUNS" \
  --handoff-dir "$HANDOFF" \
  --method-name Contrastive_cDDPM_OfficialCode_5FoldEnsemble \
  --seed 3141 \
  --ckpt-which best

"$PY" /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py \
  --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data \
  --submission-root "$BASELINE_A" \
  --submission-root "$HANDOFF" \
  --output-dir "$EVAL_OUT" \
  --bootstrap-repeats 1000 \
  --bootstrap-seed 2026 \
  --overwrite

echo "=== PAIRED EVALUATION COMPLETE ==="
cat "$EVAL_OUT/method_summary_matrix.csv"
cat "$EVAL_OUT/paired_primary_comparisons.csv"
