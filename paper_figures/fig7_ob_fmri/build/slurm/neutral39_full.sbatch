#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob7-neutral39_full
set -euo pipefail
echo "Estimate 0.6–2.3 GPU-h for 700 raw frames on one MIG slice"
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
recon fixed Neutral39 native
require_functional_gate
