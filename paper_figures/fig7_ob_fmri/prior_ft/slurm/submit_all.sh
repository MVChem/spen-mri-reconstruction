set -euo pipefail
cd "${SPEN_CODE:?set SPEN_CODE to the repository root}"/paper_figures/fig7_ob_fmri
unset CPU_SMOKE
# Training is backend-independent: any normal-QOS partition, 4 h slices + exact-resume requeue.
# Reconstruction stays on one H100 MIG backend (frozen calibration backend).
TRAIN_OPTS=(${TRAIN_SBATCH_OPTS:-} --time=04:00:00)  # add -A/-p for your cluster
gpu_count() {
    squeue -r -h -u "$USER" -o '%b' | awk -F, '{
        for (i=1; i<=NF; i++) if ($i ~ /gpu:/) {
            n=split($i, a, ":"); total+=a[n]
        }
    } END {print total+0}'
}
squeue -u "$USER" -o "%.10i %.22P %.8T %.28b %j"
# Start the two submission chains when both slots are available.
used=$(gpu_count)
while (( used != 0 )); do sleep 30; used=$(gpu_count); done
submit() {
    local used
    used=$(gpu_count) || return 1
    while (( used >= 2 )); do
        sleep 30
        used=$(gpu_count) || return 1
    done
    sbatch --parsable --wait "$@" | cut -d';' -f1
}
s1=$(submit "${TRAIN_OPTS[@]}" prior_ft/slurm/train.sbatch s1)
lane() {
    local fold=$1 prev kind tag run arm id failed=0
    shift
    prev=$(submit "${TRAIN_OPTS[@]}" --dependency="afterok:$s1" prior_ft/slurm/train.sbatch "$fold") || return 1
    kind=afterok
    while (( $# )); do
        tag=$1; run=$2; arm=$3; shift 3
        id=$(submit --dependency="$kind:$prev" prior_ft/slurm/recon.sbatch "$tag" "$run" "$arm") || failed=1
        [[ $id =~ ^[0-9]+$ ]] || return 1
        prev=$id
        kind=afterany
    done
    return "$failed"
}
lane s2N s1 Neutral39 fixed s1 Neutral39 seed s1 Neutral39 injections \
         s1 TMT_E9 fixed s1 TMT_E9 seed s1 TMT_E9 injections \
         s1 TMT_E8 fixed s1 TMT_E8 seed \
         s2N Neutral39 fixed s2N Neutral39 seed s2N Neutral39 injections &
n_pid=$!
lane s2T s2T TMT_E9 fixed s2T TMT_E9 seed s2T TMT_E9 injections \
         s2T TMT_E8 fixed s2T TMT_E8 seed rodent TMT_E8 seed &
t_pid=$!
status=0
wait "$n_pid" || status=1
wait "$t_pid" || status=1
${SPEN_PYTHON:-python3} -B prior_ft/evaluate_priors.py
exit "$status"
