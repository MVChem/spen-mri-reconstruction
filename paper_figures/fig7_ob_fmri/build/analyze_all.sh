#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/spen-fig7-mpl-${USER:-user}"
python=${SPEN_PYTHON:-python3}
if [[ ${1:-} == --gate-only ]]; then
    exec "$python" -B "$here/analyze_build.py" "$@"
fi
status=0
"$python" -B "$here/analyze_build.py" "$@" || status=$?
if [[ $status == 0 || $status == 2 ]]; then
    "$here/render_outputs.sh"
fi
exit "$status"
