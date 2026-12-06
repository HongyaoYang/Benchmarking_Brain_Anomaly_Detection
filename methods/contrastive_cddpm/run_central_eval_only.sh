#!/bin/bash
set -euo pipefail
export TMPDIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp
"/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python" /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py   --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data   --submission-root "/gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026"   --submission-root "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141"   --output-dir "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/paired_evaluation_A_vs_B"   --bootstrap-repeats 1000   --bootstrap-seed 2026   --overwrite
echo "=== CENTRAL PAIRED EVALUATION COMPLETE ==="
cat "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/paired_evaluation_A_vs_B/method_summary_matrix.csv"
echo "--- PAIRED COMPARISONS ---"
cat "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/paired_evaluation_A_vs_B/paired_primary_comparisons.csv"
