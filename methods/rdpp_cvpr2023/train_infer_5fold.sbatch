#!/bin/bash
#SBATCH --job-name=rdpp_5f_inf
#SBATCH --account=zhenwei01_bio214
#SBATCH --partition=gpua800
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/runs/formal_rdpp_5f_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/runs/formal_rdpp_5f_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/scripts/rdpp_mri_runner.py   --run_dir /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/rdpp/runs/formal_rdpp_v1   --folds 1 2 3 4 5 --seed 3141 --batch_size 16 --accum_steps 2   --max_steps 5000 --val_every 500 --proj_lr 0.001 --distill_lr 0.005 --weight_proj 0.2 --num_workers 0
