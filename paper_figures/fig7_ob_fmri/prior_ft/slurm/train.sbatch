#!/bin/bash
# Site-specific --account/--partition/--qos/--exclude options were removed. Add your own.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/%x_%j.log
#SBATCH --job-name=ob-prior-train
set -euo pipefail
source ${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build/slurm/environment.sh
tag=${1:?Usage: train.sbatch <s1|s2N|s2T> [training arguments]}
shift
root="$BASE/ob_fmri/prior_ft"
data="$root/data"
out="$root/checkpoints"
if [[ "${CPU_SMOKE:-0}" == 1 ]]; then
    out="$root/smoke/checkpoints"
fi
case "$tag" in
    s1)
        init="$HF_HUB_CACHE/models--txz32102--spen-mri-diffusion-priors/snapshots/2c3540043675ee6221dda7e3847cb86dfe59efbd/checkpoints/rodent.safetensors"
        stage=(--steps 15000 --lr 5e-5)
        ;;
    s2N|s2T)
        init="$out/s1/ema.safetensors"
        stage=(--stage2 "$data/stage2_${tag:2}" --mix 0.5 --steps 4000 --lr 2e-5)
        ;;
    *) echo "Unknown training tag: $tag" >&2; exit 2 ;;
esac
# The batch shell gets the time warning. Let the trainer publish a complete
# optimizer step before requeuing this same allocation request.
child=
warned=0
forward_warning() {
    warned=1
    if [[ -n "$child" ]]; then
        kill -USR1 "$child" 2>/dev/null || true
    fi
}
trap forward_warning USR1
"$PY" -B "$BUILD/../prior_ft/finetune.py" --init "$init" --stage1 "$data/stage1" \
    "${stage[@]}" --batch 32 --seed 73 --out "$out/$tag" "$@" "${EXTRA[@]}" &
child=$!
if (( warned )); then forward_warning; fi
while true; do
    status=0
    wait "$child" || status=$?
    if (( status > 128 )) && kill -0 "$child" 2>/dev/null; then continue; fi
    break
done
if (( status == 75 && warned )) && [[ -n "${SLURM_JOB_ID:-}" ]]; then
    exec scontrol requeue "$SLURM_JOB_ID"
fi
exit "$status"
