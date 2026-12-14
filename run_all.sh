#!/usr/bin/env bash
# Runs the full pipeline from the harmonised source files to the aggregate results.
# Usage: bash run_all.sh        (run from the repository root; config.json must exist)
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
cd "$(dirname "$0")/src"
python s01_extract_hrs_charls.py
python s02_build_hrs_panel.py
python s03_build_other_cohorts.py SHARE KLoSA MHAS ELSA
python s04_main_interaction_models.py
python s04b_missing_data.py
python s05_robustness.py
python s06_frailty_index_checks.py
python s07_event_severity.py
python s08_grip_change.py
python s09_descriptives.py
python s10_shield_quantification.py
python s11_attrition_weights.py
python s12_prespecified_checks.py
python s13_export_tables.py
python s14_cell_dependence.py
# review checks (sensitivity analyses added after the pre-submission review); exits with 1 if any check is not
# reproduced or fails, so a failure is not missed
python s15_review_checks.py
# cohort differences, two-level synthesis, and clinical risk stratification (appendix tables S13-S14)
python s16_competitive_analyses.py
# Aggregate calculations and independent count reconciliation (appendix S6, S8, S9, S12 and S13)
python s17_aggregate_checks.py
python countcheck.py
# Risk contrasts by grip and transfer of risk models between cohorts (appendix table S15)
python s18_risk_contrasts.py
python s19_transfer.py
# Observed and predicted additive interactions with joint intervals (fixed-seed paired bootstrap check),
# and results by group of cohorts on both scales (appendix table S16)
python s21_observed_expected.py --bootstrap 200
python s22_cohort_groups.py
# Prespecified change in gait speed by low grip strength and frailty (note to appendix table S10)
python s23_gait_change.py
