#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob7-controls
set -euo pipefail
echo "Estimate 0.8–2.8 GPU-h for 700 seed frames and 60 signed perturbation reruns"
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
require_functional_gate
require_neutral_backend
boundary=$(fixed_boundary)
if [[ "$#" -gt 1 || "${1:-$boundary}" != "$boundary" ]]; then
    echo "Use the same boundary as the completed TMT E9 fixed arm ($boundary)." >&2
    exit 2
fi
recon injections Neutral39 native
recon injections TMT_E9 "$boundary"
recon seed Neutral39 native
