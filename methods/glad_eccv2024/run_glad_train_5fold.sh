#!/bin/bash
set -euo pipefail
export TMPDIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp
export HF_HUB_OFFLINE=1
echo "=== GLAD FORMAL 5-FOLD TRAIN START: $(date -Iseconds) on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
for fold_idx in 0 1 2 3 4; do
  fnum=$((fold_idx + 1))
  CKPT="/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/models/fold_${fnum}/unet_step4000_fold-${fnum}.pt"
  if [ -f "$CKPT" ]; then
    echo "Fold ${fnum} already complete: $CKPT"
    continue
  fi
  "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python" "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/scripts/glad_mri_runner.py"     --mode train     --fold "${fold_idx}"     --output-dir "/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/models"     --max-steps 4000     --batch-size 16     --resolution 256     --lr 5e-6     --seed 3141
done
echo "=== GLAD FORMAL 5-FOLD TRAIN COMPLETE: $(date -Iseconds) ==="
