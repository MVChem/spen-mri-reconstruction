#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --job-name=ob-full-inva
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/scout/scripts/recon/gpu_environment.sh
: "${1:?Pass one run, e.g. TMT_E8}"
"$PY" -B "$TOOLS/audit.py" --device cuda --frames 3,100,350,600,697 --require-baselines
"$PY" -B "$TOOLS/pilots.py" full-inva --run "$1"
