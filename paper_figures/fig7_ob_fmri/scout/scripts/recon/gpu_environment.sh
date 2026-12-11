# Sourced by the three scout jobs. Optional STAGE_ENV=1 uses node-local libraries.
SCOUT=${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/scout
BASE=${SPEN_DATA:?set SPEN_DATA to the data root}
TOOLS="$SCOUT/scripts/recon"
PY="${SPEN_PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE="$BASE/hf_cache" HF_HOME="$BASE/ob_fmri/cache/hf"
export PIP_CACHE_DIR="$BASE/ob_fmri/cache/pip" UV_CACHE_DIR="$BASE/ob_fmri/cache/uv"
export TRITON_CACHE_DIR="$BASE/ob_fmri/cache/triton" TORCH_HOME="$BASE/ob_fmri/cache/torch"
export XDG_CACHE_HOME="$BASE/ob_fmri/cache/xdg" MPLCONFIGDIR="$BASE/ob_fmri/cache/matplotlib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ "${STAGE_ENV:-0}" == 1 ]]; then
    local_env_dir=$(mktemp -d "/tmp/ob_scout_${SLURM_JOB_ID}.XXXXXXXX")
    trap 'rm -rf -- "$local_env_dir"' EXIT
    cp -a "$BASE/ob_fmri/venv" "$local_env_dir/venv"
    # The analysis venv references the main SPEN site-packages for torch and CUDA.
    site="$local_env_dir/venv/lib/python3.12/site-packages"
    source_site=$(cat "$site/_spen_base.pth")
    cp -a "$source_site" "$local_env_dir/base-site-packages"
    printf '%s\n' "$local_env_dir/base-site-packages" > "$site/_spen_base.pth"
    PY="$local_env_dir/venv/bin/python"
fi
echo "Products: $BASE/ob_fmri/recon/<run>/echo1_coils12/cuda"
echo "Job logs: $BASE/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=name,memory.total --format=csv
