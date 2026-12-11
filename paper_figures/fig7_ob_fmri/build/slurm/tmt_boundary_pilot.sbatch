#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob7-tmt_boundary_pilot
set -euo pipefail
echo "Estimate 0.1–0.6 GPU-h for 60 images and 24 signed perturbation reruns"
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
require_functional_gate
for boundary in reflect replicate zero; do
    recon pilot TMT_E9 "$boundary"
done
