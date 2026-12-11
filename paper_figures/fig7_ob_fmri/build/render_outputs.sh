#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${SPEN_PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR=${SPEN_DATA:?set SPEN_DATA to the data root}/ob_fmri/cache/matplotlib
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out_dir=${OB_ANALYSIS_OUT:-"$PWD"}
for draft in a b supp female; do
    "$PY" -B make_fig7.py --results "$out_dir/results.json" --out "$out_dir/fig7_${draft}_261210/"
done
"$PY" -B make_fig7.py --draft supp2 --results "$out_dir/results.json" --out "$out_dir/fig7_supp_261210/"
