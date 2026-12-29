#!/usr/bin/env bash
# Runs the full pipeline from the harmonised source files to the aggregate results.
# Usage: bash run_all.sh        (run from the repository root; config.json must exist)
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
PY=${PYTHON:-python}
export STUDY_CONFIG="$("${PY}" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "${STUDY_CONFIG:-config.json}")"
export STUDY_CONFIG
unset STUDY_USE_CACHE
cd "$(dirname "$0")/src"
"$PY" s01_extract_hrs_charls.py
"$PY" s02_build_hrs_panel.py
"$PY" s03_build_other_cohorts.py SHARE KLoSA MHAS ELSA
"$PY" s04_main_interaction_models.py
"$PY" s04b_missing_data.py
"$PY" s05_robustness.py
"$PY" s06_frailty_index_checks.py
"$PY" s07_event_severity.py
"$PY" s08_grip_change.py
"$PY" s09_descriptives.py
"$PY" s10_shield_quantification.py
"$PY" s11_attrition_weights.py
"$PY" s12_prespecified_checks.py
"$PY" s13_export_tables.py
"$PY" s14_cell_dependence.py
# Secondary sensitivity analyses. Exits with status 1 if a result is not
# reproduced or fails, so a failure is not missed
"$PY" s15_review_checks.py
# cohort differences, two-level synthesis, and clinical risk stratification
"$PY" s16_competitive_analyses.py
# Aggregate calculations and independent count reconciliation
"$PY" s17_aggregate_checks.py
"$PY" countcheck.py
# Risk contrasts by grip and transfer of risk models between cohorts
"$PY" s18_risk_contrasts.py
"$PY" s19_transfer.py
# Observed and predicted additive interactions with joint intervals (fixed-seed paired bootstrap check),
# and results by group of cohorts on both scales
"$PY" s21_observed_expected.py --bootstrap 200
"$PY" s22_cohort_groups.py
# Prespecified change in gait speed by low grip strength and frailty
"$PY" s23_gait_change.py
