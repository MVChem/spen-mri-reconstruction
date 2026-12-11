#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --job-name=ob-pilots
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/scout/scripts/recon/gpu_environment.sh
"$PY" -B "$TOOLS/audit.py" --device cuda --frames 3,100,350,600,697 --require-baselines
runs=(female_E26 female_E28 TMT_E8 TMT_E9 PEA_E29 PEA_E30 SessionR_E14 SessionR_E16)
for ((i=0; i<${#runs[@]}; i+=2)); do
    "$PY" -B "$TOOLS/pilots.py" gpu --run "${runs[i]}" &
    worker=$!
    status=0
    "$PY" -B "$TOOLS/pilots.py" gpu --run "${runs[i+1]}" || status=1
    wait "$worker" || status=1
    (( status == 0 )) || exit "$status"
done
