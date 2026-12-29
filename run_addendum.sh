#!/usr/bin/env bash
# Additional analyses using matched predictions and observed values,
# audit of event definitions and risk sets by cohort, and SHARE country-by-wave adjustment.
# Run from the repository root after run_all.sh and run_evidence.sh.
#   STUDY_CONFIG  configuration used for run_all.sh
#   EVIDENCE_OUT  output directory of run_evidence.sh (contains Models/ with original_cells.csv and original_cov.npz)
#   OUT           new output directory
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
PY=${PYTHON:-python}
: "${STUDY_CONFIG:?}"; : "${EVIDENCE_OUT:?}"; : "${OUT:?}"
CACHE=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['cache_dir'])" "$STUDY_CONFIG")
T=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['results_dir'])" "$STUDY_CONFIG")/tables
HERE=$(cd "$(dirname "$0")" && pwd); E=$HERE/evidence; A=$HERE/addendum
if [ -e "$OUT" ]; then
    echo "Choose a new output directory. $OUT already exists." >&2
    exit 1
fi
mkdir -p "$OUT/S7" "$OUT/Events" "$OUT/Country"
step() {
    local name="$1" status
    shift
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf '%s,0\n' "$name"
    else
        status=$?
        printf 'Failed at %s with code %s. See %s/%s.log\n' "$name" "$status" "$OUT" "$name" >&2
        return "$status"
    fi
}
step s7_paired_all_rows "$PY" -B "$A/s7_paired_all_rows.py" "$CACHE" "$T" "$EVIDENCE_OUT/Models" "$OUT/S7"
step mhas_fields        "$PY" -B "$A/mhas_field_availability.py" "$STUDY_CONFIG" "$CACHE"
step event_audit        "$PY" -B "$A/event_definition_audit.py" "$STUDY_CONFIG" "$CACHE" "$OUT/Events"
step risk_sets          "$PY" -B "$A/risk_sets_by_condition.py" "$STUDY_CONFIG" "$CACHE" "$OUT/Events"
step composite_missing  "$PY" -B "$A/composite_missingness.py" "$STUDY_CONFIG" "$CACHE" "$OUT/Events"
step country_wave       "$PY" -B "$A/country_wave_pool.py" "$EVIDENCE_OUT/Models" "$OUT/Country"
echo DONE
