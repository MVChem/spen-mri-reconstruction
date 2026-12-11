#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob7-seed-e9
# TMT E9 per-frame-seed arm (seed = 73 + zero-based raw frame index), diffusion only.
# Pinned to one GPU backend so it matches the fixed E9 arm and its calibration.
# recon_jobs.py differs from archive/recon_jobs_9ca78c7e.py (the code that made every
# other arm) by the seed-mode run guard alone.
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
require_functional_gate
boundary=$(fixed_boundary)
recon seed TMT_E9 "$boundary"
