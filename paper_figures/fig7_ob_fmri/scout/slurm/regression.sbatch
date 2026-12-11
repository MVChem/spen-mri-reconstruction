#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --job-name=ob-regression
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/scout/scripts/recon/gpu_environment.sh
"$PY" -B "$TOOLS/runner.py" --device cuda:0 --threads 2 --prepare-only
"$PY" -B "$TOOLS/runner.py" --device cuda:0 --threads 2 --frames 3,350,697 &
worker=$!
status=0
"$PY" -B "$TOOLS/runner.py" --device cuda:0 --threads 2 --frames 100,600 || status=1
wait "$worker" || status=1
(( status == 0 )) || exit "$status"
"$PY" -B "$TOOLS/audit.py" --device cuda --frames 3,100,350,600,697 --require-baselines
