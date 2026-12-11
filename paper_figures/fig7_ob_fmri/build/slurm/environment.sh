# Shared by the four reconstruction jobs. CPU_SMOKE=1 always uses isolated paths.
set -euo pipefail
BUILD=${SPEN_CODE:?set SPEN_CODE to the repository root}/paper_figures/fig7_ob_fmri/build
BASE=${SPEN_DATA:?set SPEN_DATA to the data root}
PY="${SPEN_PYTHON:-python3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="$BASE/ob_fmri/cache/xdg" MPLCONFIGDIR="$BASE/ob_fmri/cache/matplotlib"
export HF_HUB_CACHE="$BASE/hf_cache" HF_HOME="$BASE/ob_fmri/cache/hf"
export TORCH_HOME="$BASE/ob_fmri/cache/torch" TRITON_CACHE_DIR="$BASE/ob_fmri/cache/triton"
export UV_CACHE_DIR="$BASE/ob_fmri/cache/uv" PIP_CACHE_DIR="$BASE/ob_fmri/cache/pip"
export CUDA_CACHE_PATH="$BASE/ob_fmri/cache/cuda"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$CUDA_CACHE_PATH"
EXTRA=()
if [[ "${CPU_SMOKE:-0}" == 1 ]]; then
    if [[ -n "${SLURM_JOB_GPUS:-}${SLURM_STEP_GPUS:-}" ]]; then
        echo "CPU smoke mode was exported into a GPU allocation. Unset CPU_SMOKE for production." >&2
        exit 2
    fi
    EXTRA=(--smoke)
    export CUDA_VISIBLE_DEVICES=""
    PRODUCT_ROOT="$BASE/ob_fmri/build_cpu_smoke"
else
    PRODUCT_ROOT="$BASE/ob_fmri/build"
    if [[ "${STAGE_ENV:-0}" == 1 ]]; then
        # The validated scout staging helper also verifies the visible GPU.
        source "$BUILD/../scout/scripts/recon/gpu_environment.sh"
    fi
fi
echo "Product root $PRODUCT_ROOT"
function recon {
    "$PY" -B "$BUILD/recon_jobs.py" "$@" "${EXTRA[@]}"
}
function require_functional_gate {
    if [[ "${CPU_SMOKE:-0}" != 1 ]]; then
        OB_PRODUCT_ROOT="$PRODUCT_ROOT" OB_ANALYSIS_OUT="$BUILD" bash "$BUILD/analyze_all.sh" --gate-only
    fi
}
function fixed_boundary {
    "$PY" -B - "$PRODUCT_ROOT/TMT_E9/fixed/complete.json" <<'PYCODE'
import json,sys
from pathlib import Path
manifest=json.loads(Path(sys.argv[1]).read_text())
if manifest["run"]!="TMT_E9" or manifest["arm"]!="fixed" or manifest["boundary"] not in ("reflect","replicate","zero"):
    raise ValueError("Invalid TMT E9 fixed-series manifest")
print(manifest["boundary"])
PYCODE
}
function require_neutral_backend {
    if [[ "${CPU_SMOKE:-0}" == 1 ]]; then
        return
    fi
    "$PY" -B - "$BUILD" "$PRODUCT_ROOT" <<'PYCODE'
import json,sys
from pathlib import Path
build, root=map(Path,sys.argv[1:])
sys.path.insert(0,str(build.parent/"scout/scripts/recon"))
import runner
manifest=json.loads((root/"Neutral39/fixed/complete.json").read_text())
backend=str(runner.backend_directory("cuda:0",2))
if manifest["device_backend"]!=backend:
    raise SystemExit(f"J4 requires J1 backend {manifest['device_backend']}. Allocated {backend}.")
if runner.sha(build/"recon_jobs.py") != manifest["worker_code_sha256"]:
    raise SystemExit("J4 requires the same reconstruction code as J1.")
if runner.sha(Path(manifest["calibration_path"])/"calibration.npz")!=manifest["calibration_sha256"]:
    raise SystemExit("J1 run-wide calibration checksum changed.")
PYCODE
}
