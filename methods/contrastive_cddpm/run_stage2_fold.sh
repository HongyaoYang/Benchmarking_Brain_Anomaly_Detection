#!/bin/bash
set -euo pipefail
FOLD_IDX="${1:?Usage: run_stage2_fold.sh <fold_idx_0_to_4>}"
FOLD_NUM=$((FOLD_IDX + 1))
ISO=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/contrastive-cond-diff-isolated
RUNS=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
ENC_DIR="$RUNS/stage1_encoder/fold_${FOLD_NUM}"
OUTDIR="$RUNS/stage2_cddpm/fold_${FOLD_NUM}"

export WANDB_MODE=offline
export WANDB_DIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp/wandb
export TMPDIR=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/tmp
export NUMEXPR_MAX_THREADS=4
mkdir -p "$OUTDIR" "$WANDB_DIR" "$TMPDIR"

echo "=== STAGE 2 CONDITIONAL DDPM FOLD ${FOLD_NUM} (idx=${FOLD_IDX}) ==="
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID:-local} | Start: $(date -Iseconds)"
echo "Encoder dir: ${ENC_DIR}"
ls -lh "$ENC_DIR/checkpoints/"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

cd "$ISO"
"$PY" run.py \
  experiment=conditional_DDPM \
  datamodule=IXINPZ \
  ++datamodule.cfg.num_workers=0 \
  ++start_fold="${FOLD_IDX}" \
  ++num_folds=1 \
  ++model.cfg.encoder_path="${ENC_DIR}" \
  ++model.cfg.ckpt_path=best \
  ++model.cfg.num_folds=5 \
  ++trainer.max_epochs=1200 \
  ++test_after_training=False \
  ++logger.wandb.offline=True \
  "hydra.run.dir=${OUTDIR}"

echo "=== STAGE 2 FOLD ${FOLD_NUM} DONE: $(date -Iseconds) ==="
ls -lh "$OUTDIR/checkpoints/"
