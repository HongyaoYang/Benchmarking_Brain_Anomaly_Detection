#!/bin/bash
#SBATCH --job-name=thor_5f_inf
#SBATCH --account=zhenwei01_bio214
#SBATCH --partition=gpua800
#SBATCH --qos=1a800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/runs/formal_thor_5f_%j.out
#SBATCH --error=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/runs/formal_thor_5f_%j.err

set -euo pipefail
PY=/gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/mamba-root/envs/glad/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/scripts/thor_mri_runner.py   --run_dir /gpfs/work/bio/hongyaoyang23/SURF/cddpm-repro/thor/runs/formal_thor_v1   --folds 1 2 3 4 5 --seed 3141 --batch_size 32 --max_steps 15000 --val_every 1500   --lr 1e-4 --noise_level 350 --t_harmonization 300 150 50   --inference_scheduler ddim --inference_steps 100 --num_workers 4
