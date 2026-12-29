#!/usr/bin/env bash
# Re-runs the evidence modules (Supplementary Information checks) on the cache and tables produced by run_all.sh.
# Run from the repository root. Individual-level caches stay local; only aggregate outputs are written.
#   STUDY_CONFIG  configuration used for run_all.sh (raw_files + cache_dir + results_dir)
#   REFERENCE     directory with Timing/{flow,cells,coverage}.csv and Exit/Results/{estimates,linkage}.csv|json
#   AGG           directory with Paired/estimates.csv, Composition/*.csv and Calibration/calibration.csv
#   OUT           new output directory
#   EOL_FILE, EXIT_FILE   Harmonized HRS End of Life file and RAND HRS Exit/Post-Exit zip (Selection module only)
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
PY=${PYTHON:-python}
: "${STUDY_CONFIG:?}"; : "${REFERENCE:?}"; : "${AGG:?}"; : "${OUT:?}"
CACHE=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['cache_dir'])" "$STUDY_CONFIG")
T=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['results_dir'])" "$STUDY_CONFIG")/tables
HERE=$(cd "$(dirname "$0")" && pwd); E=$HERE/evidence
if [ -e "$OUT" ]; then
    echo "Choose a new output directory. $OUT already exists." >&2
    exit 1
fi
mkdir -p "$OUT/Models" "$OUT/Deficits" "$OUT/Calibration" "$OUT/Multipliers" "$OUT/Slope" "$OUT/Selection" "$OUT/Subgroups"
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
step verify_countries "$PY" -B "$E/Models/verify_countries.py" "$STUDY_CONFIG" "$OUT/Models"
step audit_models    "$PY" -B "$E/Models/audit_models.py" "$CACHE" "$T" "$OUT/Models"
step paired_qc       "$PY" -B "$E/Models/paired_qc.py" "$AGG/Paired/estimates.csv" "$OUT/Models"
step cross           "$PY" -B "$E/Models/cross.py" "$CACHE" "$OUT/Models"
step withheld        "$PY" -B "$E/Models/withheld.py" "$CACHE" "$OUT/Models" "$OUT/Models"
step deficits        "$PY" -B "$E/Deficits/recheck.py" "$STUDY_CONFIG" "$AGG/Composition" "$OUT/Deficits"
step calib_transfer  "$PY" -B "$E/Calibration/transfer.py" "$STUDY_CONFIG" "$AGG/Calibration/calibration.csv" "$OUT/Calibration"
step calib_recal     "$PY" -B "$E/Calibration/recal.py" "$STUDY_CONFIG" "$OUT/Calibration"
step multipliers     "$PY" -B "$E/Multipliers/paired_k.py" "$CACHE" "$T" "$OUT/Models" "$OUT/Multipliers"
cp "$E/Slope/slope.py" "$OUT/Slope/slope.py"
step slope           "$PY" -B "$OUT/Slope/slope.py" "$T/cohort_groups.csv" "$OUT/Slope/out"
if [ -n "${EOL_FILE:-}" ] && [ -n "${EXIT_FILE:-}" ]; then
  trap 'rm -f "$OUT/Selection/inputs.json" "$OUT/Subgroups/inputs.local.json"' EXIT
  "$PY" - "$STUDY_CONFIG" "$REFERENCE" "$EOL_FILE" "$EXIT_FILE" "$OUT/Selection/inputs.json" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1])); cfg['reference'] = sys.argv[2]
cfg['raw_files'] = dict(cfg['raw_files'], eol=sys.argv[3], exit=sys.argv[4])
json.dump(cfg, open(sys.argv[5], 'w'), indent=1)
PYEOF
  step selection "$PY" -B "$E/Selection/audit_selection.py" --config "$OUT/Selection/inputs.json" --out "$OUT/Selection/Results"
else
  if [ -n "${EOL_FILE:-}" ] || [ -n "${EXIT_FILE:-}" ]; then
      echo "Specify both HRS extensions or neither." >&2
      exit 1
  fi
  echo 'selection,skipped (EOL_FILE/EXIT_FILE not set)'
fi
# Sex and age subgroups: matched combinations with common weights (refit, comparisons, candidate rows)
"$PY" - "$E/Subgroups/inputs.example.json" "$CACHE" "$T" "$OUT/Subgroups/inputs.local.json" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1])); cfg['cache'] = sys.argv[2]; cfg['tables'] = sys.argv[3]
json.dump(cfg, open(sys.argv[4], 'w'), indent=1)
PYEOF
cp "$E/Subgroups/"*.py "$OUT/Subgroups/"
step subgroups_refit   "$PY" -B "$OUT/Subgroups/refit.py" "$OUT/Subgroups/Results"
step subgroups_compare "$PY" -B "$OUT/Subgroups/compare.py" "$OUT/Subgroups/Results" --write
step subgroups_table   "$PY" -B "$OUT/Subgroups/table.py" "$OUT/Subgroups/Results"
rm -f "$OUT/Subgroups/inputs.local.json"
echo DONE
