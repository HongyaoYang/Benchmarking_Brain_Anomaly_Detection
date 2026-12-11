#!/bin/bash
#SBATCH --job-name=eval_9way_cpu
#SBATCH --account=zhenwei01_bio214
#SBATCH --partition=cpudebug
#SBATCH --qos=cpudebug
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/central_eval_9way_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/central_eval_9way_%j.err

set -euo pipefail
EVAL_PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/contrastive-cddpm/bin/python
$EVAL_PY /gpfs/work/bio/hongyaoyang23/SURF/Code/evaluate_benchmark_predictions.py   --benchmark-root /gpfs/work/bio/hongyaoyang23/SURF/data/benchmark_data   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/output/handoff_cDDPM_Spark_5FoldEnsemble_seed_2026   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/runs/formal_contrastive_cddpm_v1/handoff_Contrastive_cDDPM_OfficialCode_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glad/runs/formal_glad_v1/handoff_GLAD_ECCV2024_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/diffusionad/runs/formal_diffusionad_v1/handoff_DiffusionAD_PixelSpace_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/dinomaly/runs/formal_dinomaly_v1/handoff_Dinomaly_CVPR2025_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/inp_former/runs/formal_inp_former_v1/handoff_INP_Former_CVPR2025_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/glass/runs/formal_glass_v1/handoff_GLASS_ECCV2024_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/runs/formal_rdpp_v1/handoff_RDpp_CVPR2023_5FoldEnsemble_seed_3141   --submission-root /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/runs/formal_thor_v1/handoff_THOR_MICCAI2024_5FoldEnsemble_seed_3141   --output-dir /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/central_eval_9way_v1   --overwrite
