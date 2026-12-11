#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob7-tmt_full
set -euo pipefail
echo "Estimate 0.5–2.0 GPU-h for E9 or 0.3–1.2 GPU-h for the E8 documented span"
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
if [[ "$#" != 2 || ! "$1" =~ ^TMT_E[89]$ || ! "$2" =~ ^(reflect|replicate|zero)$ ]]; then
    echo "Usage: tmt_full.sbatch TMT_E9|TMT_E8 reflect|replicate|zero" >&2
    exit 2
fi
require_functional_gate
recon fixed "$1" "$2"
