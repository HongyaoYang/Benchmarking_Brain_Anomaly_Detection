#!/bin/bash
set -euo pipefail
RUNS=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1

echo "=== BATCH B START: $(date -Iseconds) on $(hostname) ==="
for idx in 2 3 4; do
  fnum=$((idx + 1))
  if [ ! -f "$RUNS/stage1_encoder/fold_${fnum}/checkpoints/last_fold-${fnum}.ckpt" ]; then
    "$RUNS/scripts/run_stage1_fold.sh" "$idx"
  fi
  if [ ! -f "$RUNS/stage2_cddpm/fold_${fnum}/checkpoints/last_fold-${fnum}.ckpt" ]; then
    "$RUNS/scripts/run_stage2_fold.sh" "$idx"
  fi
done
"$RUNS/scripts/run_eval_5fold.sh"
echo "=== BATCH B + PAIRED EVAL COMPLETE: $(date -Iseconds) ==="
