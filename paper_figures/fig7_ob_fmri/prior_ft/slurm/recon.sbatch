#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob-prior-recon
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
if [[ $# != 3 ]]; then
    echo "Usage: recon.sbatch <rodent|s1|s2N|s2T> <Neutral39|TMT_E9|TMT_E8> <fixed|seed|injections>" >&2
    exit 2
fi
checkpoints="$BASE/ob_fmri/prior_ft/checkpoints"
if [[ "${CPU_SMOKE:-0}" == 1 ]]; then
    checkpoints="$BASE/ob_fmri/prior_ft/smoke/checkpoints"
fi
case "$1" in
    rodent) weight="$HF_HUB_CACHE/models--txz32102--spen-mri-diffusion-priors/snapshots/2c3540043675ee6221dda7e3847cb86dfe59efbd/checkpoints/rodent.safetensors" ;;
    s1|s2N|s2T) weight="$checkpoints/$1/ema.safetensors" ;;
    *) echo "Unknown prior tag: $1" >&2; exit 2 ;;
esac
"$PY" -B "$BUILD/../prior_ft/recon_prior.py" "$@" --prior "$weight" "${EXTRA[@]}"
