#!/bin/bash
set -euo pipefail
RUNS=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1

echo "=== BATCH A START: $(date -Iseconds) on $(hostname) ==="
if [ ! -f "$RUNS/stage2_cddpm/fold_1/checkpoints/last_fold-1.ckpt" ]; then
  "$RUNS/scripts/run_stage2_fold.sh" 0
fi
if [ ! -f "$RUNS/stage1_encoder/fold_2/checkpoints/last_fold-2.ckpt" ]; then
  "$RUNS/scripts/run_stage1_fold.sh" 1
fi
if [ ! -f "$RUNS/stage2_cddpm/fold_2/checkpoints/last_fold-2.ckpt" ]; then
  "$RUNS/scripts/run_stage2_fold.sh" 1
fi
echo "=== BATCH A COMPLETE: $(date -Iseconds) ==="
