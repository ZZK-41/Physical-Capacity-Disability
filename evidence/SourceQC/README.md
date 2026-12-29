# Cohort and outcome checks

Use the two separate commands in `REPRODUCE.md` after the main pipeline. `timing_engine.py` fits the C, D and F analyses for all available combinations and exports their joint sampling covariance. `recheck.py` examines the harmonised indicators, death ascertainment, four-activity outcome and alternate eligibility rules.

SHARE wave 3 mortality is already included in the supplied pipeline. For the `published_code` comparator only, the check restores the earlier coding in a temporary in-memory copy. Comparisons against the included reference tables use the death-corrected scenario.

The files released under `evidence/SourceQC` are selected aggregate results. The four-activity analysis requires both visits to cover dressing, bathing, eating and getting into or out of bed, in five cohorts with a difficulty measure. KLoSA records the need for help.
