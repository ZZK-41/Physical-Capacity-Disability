# Analysis code: physical capacity × acute-event interaction models for incident ADL difficulty in six harmonised ageing cohorts

This repository contains code to clean and link the source files, construct analytic variables, fit statistical models and run robustness and validation analyses. It stores individual-level extracts in a local cache and exports only aggregate results. Main-figure and document-generation code are omitted.

## What the analysis does

For older adults (aged 60 years or older; 65 or older in HRS) without difficulty in activities of daily living (ADL) at a
baseline interview, the code links physical capacity measured at that interview to acute health events reported at the
next interview and to new ADL difficulty at the next interview. For each cohort × capacity measure × event ("cell") it fits

    logit P(new ADL difficulty) = capacity + event + capacity × event + covariates

with person-clustered standard errors, and reports:

* the ratio of event odds ratios in low versus high capacity (exp of the product term), with probit and complementary
  log-log links as alternatives;
* the standardised additive interaction (percentage points), observed and predicted by a model without the product term
  (same event effect at every level of capacity);
* predictions under amplified event effects (event coefficient multiplied by k in people with low capacity) and the k
  implied by the observed additive interaction;
* the relative latent impact (event coefficient in low capacity divided by that in high capacity).

Cells are pooled by DerSimonian–Laird random-effects meta-analysis, and the confidence intervals of the pooled estimates are also
recalculated allowing for correlation between cells of the same cohort, which share participants. Sensitivity analyses cover link functions, EWGSOP2 grip
cut-offs, continuous grip with a measurement-error correction, restriction to good self-rated health, a complete-case analysis, an extreme survivor-selection
scenario, inverse-probability weights for loss to follow-up, sex and age subgroups, a deficit-accumulation frailty index,
cumulative nights in hospital, and change in grip strength as a continuous outcome. Step 15 adds the review checks (temporal
order, non-completion of physical tests, missing gait speed, upper limits on amplification, cumulative hospital nights, change
in grip strength on relative scales, and the items of the frailty index).

## Further analyses (appendix tables S10, S15 and S16)

These steps follow the original pipeline and do not change the 68-cell primary synthesis. validation_specification.md
records the specification of the transfer analysis, written before its models were fitted.

* Step 18, src/s18_risk_contrasts.py, uses the analytic cache and results/competitive_analyses.json. It refits the three
  table S14 models to obtain their joint covariance, checks the archived probabilities, risk increments and standard
  errors, and writes tables/risk_contrasts.csv (table S15A).
* Step 19, src/s19_transfer.py, uses the analytic cache and results/tables/interaction_cells.csv. It fits two
  conditional-risk models in two source cohorts at a time and scores the third; tables/transfer_scores.csv supplies
  table S15B, and tables/transfer_scores_by_admission.csv gives the same scores within admitted and
  non-admitted person-waves (note to table S15). The script also writes group-level calibration tables (transfer_groups.csv, transfer_contrasts.csv) that
  are not reported in the article and are not part of the data release.
* Step 21, src/s21_observed_expected.py, uses the analytic cache and results/tables/interaction_cells.csv. For each main
  cell it refits the models with and without the product term, obtains the variance of the difference between the
  observed and predicted additive interactions from their joint influence functions, and pools by group of cohorts.
  `--bootstrap 200` adds the person-level paired bootstrap check reported in the note to table S16 (fixed seed).
  Outputs: results/observed_expected.json, tables/observed_expected_cells.csv and tables/observed_expected_pooled.csv.
* Step 22, src/s22_cohort_groups.py, uses aggregate inputs only (interaction_cells.csv, cell_dependence.json,
  summary_checks.csv and the step-21 pooled table). It pools the ratio of odds ratios by group of cohorts with
  within-cohort covariances, stops unless it reproduces the published correlation-adjusted intervals, and writes
  tables/cohort_groups.csv (table S16).
* Step 23, src/s23_gait_change.py, uses the analytic cache, the HRS panel and CHARLS caches and the harmonised
  ELSA, SHARE and MHAS files (next-wave gait speed). It fits the prespecified model of change in gait speed
  with low grip strength, and frailty as an additional modifier, adjusted for baseline gait speed and the main
  covariates, and pools the cells (note to table S10). Outputs: results/gait_change.json,
  tables/gait_change_cells.csv and tables/gait_change_pooled.csv.
* With authorised data, steps 18, 19, 21 and 23 can be run separately with python src/<script>.py from the repository root
  after steps 1-17. Use only trusted, locally generated caches and run with Python assertions enabled.
* With the companion aggregate release alone:

      python src/s22_cohort_groups.py --data ../Research_Data --out check_s16
      python src/check_revision.py ../Research_Data.zip

  The first reproduces table S16; the second checks the aggregate identities behind table S15. Neither refits
  individual-level models.

Restricted inputs and caches must remain in the authorised environment.

## Source data (not included)

The individual-level source files cannot be redistributed. Obtain them from the data providers under their conditions of
use and point the configuration file at your local copies.

| Key in `config.json` | File | Version | Official access point |
|---|---|---|---|
| `hrs_gateway` | `H_HRS_d.dta` | Harmonized HRS, version D (2023) | https://hrsdata.isr.umich.edu/data-products/contributed-projects (registration) |
| `hrs_rand` | `randhrs1992_2020v2.dta` | RAND HRS Longitudinal File 2020, version 2 | https://hrsdata.isr.umich.edu (registration) |
| `charls_gateway` | `H_CHARLS_D_Data.dta` | Harmonized CHARLS, version D (2021) | https://charls.pku.edu.cn and https://g2aging.org (registration) |
| `elsa_gateway` | `h_elsa_g3.dta` | Harmonized ELSA, version G.3 (2023) | UK Data Service, study number 5050 (End User Licence) |
| `share_gateway` | `H_SHARE_f2.dta` | Harmonized SHARE, version F (2022), from SHARE release 8.0.0 | http://www.share-project.org (registration); harmonised file generated with the Gateway to Global Aging Data program |
| `klosa_gateway` | `H_KLoSA_e2.dta` | Harmonized KLoSA, version E.2 (2023) | https://survey.keis.or.kr/eng/klosa/klosa01.jsp and https://g2aging.org |
| `mhas_gateway` | `H_MHAS_c2.dta` | Harmonized MHAS, version C.2 (2023) | https://www.mhasweb.org (registration) |

Download the Stata (`.dta`) versions. No other files are needed.

## Requirements

* Python 3.13 with the packages in `requirements.txt` (or `conda env create -f environment.yml`).
* About 8 GB of memory (reading the RAND HRS file needs about 3 GB) and 2 GB of free disk space for the local cache.
* Run time on a current laptop: about 24 minutes (historical estimates for steps 1–15 only, with additional time needed for steps 16–17).

## Checking the aggregate data without the source files

With the companion `Research_Data` directory next to this repository, run from
the repository root. These checks require only the Python 3.9+ standard library.
No configuration file or individual-level data are needed.

    python src/s17_aggregate_checks.py ../Research_Data --output check.csv
    python src/countcheck.py ../Research_Data --output counts.json

The first command also accepts `../Research_Data.zip`. Compare the outputs with
`tables/summary_checks.csv` and `json/appendix_counts.json`. The CSV distinguishes
new calculations from results extracted from earlier sensitivity analyses.
The severe-event subset (stroke, cancer, hip fracture) was planned. The additional
covariance calculations and HRS–CHARLS contrasts were exploratory. Within-cohort
correlations from step 14 are rounded to six decimals in the released matrices.
This can produce differences well below manuscript precision. Each sample is
pooled separately, preserving its DerSimonian–Laird weights when recalculating
the interval. Cohort contrasts subtract the CHARLS interaction coefficient from
the HRS coefficient, with a two-sided normal test of the difference.

The second command checks follow-up and frailty counts and cumulative hospital
nights. It requires a unique integer solution within the eligible denominator
bounds when inferring counts from full-precision aggregate rates. It cannot
recover individual observations. Neither command re-fits the source models.

## Configuration

1. Copy `config.example.json` to `config.json` in the repository root.
2. Set each entry of `raw_files` to the location of the corresponding source file. Relative paths are resolved against the
   repository root; absolute paths are allowed.
3. `cache_dir` (default `work/cache`) receives individual-level extracts. Keep it local and never share or commit it.
4. `results_dir` (default `results`) receives the aggregate outputs.

Alternatively, set the environment variable `STUDY_CONFIG` to the path of a configuration file.

## Running

From the repository root:

    bash run_all.sh

or run the steps in order from `src/`:

| Step | Script | Input | Output |
|---|---|---|---|
| 1 | `s01_extract_hrs_charls.py` | Harmonized HRS, RAND HRS, Harmonized CHARLS | `cache/hhrs_pm.pkl`, `cache/rand_core.pkl`, `cache/hcharls.pkl` |
| 2 | `s02_build_hrs_panel.py` | step 1 | `cache/hrs_panel.pkl` |
| 3 | `s03_build_other_cohorts.py` | Harmonized SHARE, KLoSA, MHAS, ELSA | `cache/{share,klosa,mhas,elsa}_A.pkl`; `results/sample_flow_other_cohorts.json` |
| 4 | `s04_main_interaction_models.py` | steps 1–3 | `results/main_interaction_cells.json`, `results/calibration_summary.json` |
| 4b | `s04b_missing_data.py` | steps 1–3 | `results/tables/missingness.csv` |
| 5 | `s05_robustness.py` | step 4 | `results/robustness_capacity.json` |
| 6 | `s06_frailty_index_checks.py` | step 4 | `results/frailty_index_checks.json` |
| 7 | `s07_event_severity.py` | steps 1–3 | `results/event_severity.json` |
| 8 | `s08_grip_change.py` | steps 1–3 | `results/grip_change.json` |
| 9 | `s09_descriptives.py` | steps 1–4 | `results/descriptives.json` |
| 10 | `s10_shield_quantification.py` | steps 4–5 | `results/shield_quantification.json` |
| 11 | `s11_attrition_weights.py` | steps 1–3 | `results/attrition_weights.json` |
| 12 | `s12_prespecified_checks.py` | steps 1–3 | `results/prespecified_checks.json` (complete-case analysis; grip change by baseline grip) |
| 13 | `s13_export_tables.py` | steps 3–12 | `results/tables/*.csv` |
| 14 | `s14_cell_dependence.py` | steps 1–4, 9, 10 | `results/cell_dependence.json`, `results/tables/cell_dependence.csv` |
| 15 | `s15_review_checks.py` | steps 1–14 | `results/review/*` (one `.txt`, `.json` and cell-level `.csv` set per check), `results/review_checks.json` |
| 16 | `s16_competitive_analyses.py` | steps 1–4, 13 and 15 | `results/competitive_analyses.json`, `results/tables/review_S22`–`review_S24` (appendix tables S13–S14) |
| 17 | `s17_aggregate_checks.py`, `countcheck.py` | preceding aggregate outputs | `results/tables/summary_checks.csv`, `results/appendix_counts.json` |
| 18 | `s18_risk_contrasts.py` | analytic cache; `results/competitive_analyses.json` | `results/tables/risk_contrasts.csv` (appendix table S15A) |
| 19 | `s19_transfer.py` | analytic cache; `results/tables/interaction_cells.csv` | `results/tables/transfer_scores.csv` (appendix table S15B), `results/tables/transfer_scores_by_admission.csv` |
| 21 | `s21_observed_expected.py` | analytic cache; `results/tables/interaction_cells.csv` | `results/observed_expected.json`, `results/tables/observed_expected_cells.csv`, `results/tables/observed_expected_pooled.csv` |
| 22 | `s22_cohort_groups.py` | aggregate outputs of steps 13, 14, 17 and 21 | `results/tables/cohort_groups.csv` (appendix table S16) |
| 23 | `s23_gait_change.py` | analytic cache; HRS panel and CHARLS caches; harmonised ELSA, SHARE and MHAS files | `results/gait_change.json`, `results/tables/gait_change_cells.csv`, `results/tables/gait_change_pooled.csv` (note to appendix table S10) |

Shared modules: `settings.py` (paths), `cohort_hrs.py` and `cohort_charls.py` (cohort-specific selection and coding),
`analysis_core.py` (analytic frames, models, standardisation, pooling), `review_checks/common.py` (helpers for step 15).
The first call of `analysis_core.load_all()` caches the six analytic frames in `cache/analytic_cohorts.pkl`.

## Cohort differences, two-level synthesis, and clinical risk (step 16)

Step 16 restricts the cells to the four capacity measures and the six event types in the manuscript (joint replacement is excluded). It refits or re-pools existing cells to answer three questions raised in review. It writes
`results/competitive_analyses.json` and, through `competitive_tables.py`, the long-format tables S22–S24 that supply appendix tables S13 and S14. The exporter reads exact reference estimates from the step-15 S16 table. S22 contains conventional contrasts. The additional dependence-adjusted contrasts appear in step 17.

| Question | Analysis | Table |
|---|---|---|
| Why do HRS and CHARLS differ? | Common events, low grip only, standardisation to the HRS age distribution, event weights, and probit interaction and baseline coefficients | S22 (appendix table S13) |
| Does the result transport to a new cohort? | Two-level random-effects model with cells nested in cohorts and event types (known sampling variances, MHAS excluded; likelihood profiled over the mean, so the reported estimate is the generalised least-squares mean at the optimised variance components); 95% DerSimonian–Laird prediction interval across cohort-level estimates | S23 (appendix table S13) |
| What information does grip add among those reporting admission? | Standardised absolute risk of new ADL difficulty by grip percentile, risk ratio, and 5-fold cross-validated AUC (HRS, CHARLS, SHARE) | S24 (appendix table S14) |

## Review checks (step 15)

Step 15 runs seven additional sensitivity analyses, in this order (r03 uses the output of
r02). Each one is in `src/review_checks/` and can also be run on its own from `src/`, e.g.
`python -m review_checks.r05_amplification_bound`.

| Check | Question |
|---|---|
| `r02_temporal_order` | HRS lagged design: free of ADL difficulty at t+1, new ADL difficulty at t+2, so the event precedes onset |
| `r03_test_noncompletion` | Selected non-completion codes in HRS and CHARLS for grip and balance, and in CHARLS for chair rise. CHARLS lagged design and two-cohort lagged estimate |
| `r04_gait_missing` | People without a gait-speed measurement, excluded from the HRS and CHARLS samples, added back |
| `r05_amplification_bound` | Upper limit of the relative latent impact under other pooling methods (HKSJ, two-stage, leave-one-cohort-out, dependence-allowing) and designs |
| `r06_event_severity` | Cumulative hospital nights, concurrent ADL difficulty and the frailty-index association |
| `r07_grip_change` | Change in grip strength on percentage and log scales, with weights for missing follow-up grip, an extreme imputation scenario, and a 4-year HRS event window |
| `r08_frailty_mechanism` | Frailty index rebuilt without mobility and IADL items; frailty and capacity product terms in one model |

Every check first refits the corresponding cells of the main analysis from the same run (steps 4–14) and is reported as
"not reproduced" if they differ by more than 1e-6. A check that fails is recorded and the others still run; the script
exits with 1 if any check failed, was skipped or was not reproduced. `results/review_checks.json` lists, for each check,
its status, the reproduction result, the main estimates and the run time, together with the software versions.

When all checks pass, step 15 writes appendix tables S6, S8, S9, S10 and S12 to
`results/tables/review_S14_temporal_order.csv` … `review_S21_survivor_bound.csv`. Each is in long format, one row per
value: position in the table (`section`, `row`, `column`), `estimate`, `ci_low`, `ci_high`, `k`, `I2`, the value as
printed (`display`) and the result it comes from (`source`). The tables use the check outputs, with within-cohort relative latent impact calculated for S16 and additional pooling by event, measure and cohort for S21. The
README of the data package lists which review table supplies which appendix table.

Options: `--only r02,r05` runs selected checks (the appendix tables are then built only with `--tables`);
`--reference DIR` compares every JSON and CSV output with the file of the same name in `DIR` (tolerance 1e-9) and marks
a check as failed if any value differs.

If only the cache is available (no source files configured), step 15 still runs. The few items that the loaders read
directly from the source files (HRS joint replacement, CHARLS frailty-index items) are then left missing; none of them
enters the capacity-measure cells, which the reproduction check confirms, and the files concerned are listed in
`results/review_checks.json`.

## Outputs

All outputs in `results/` are aggregate statistics (counts, means, regression coefficients, pooled estimates). The data dictionary in the companion release describes the CSV fields. Metadata such as elapsed times vary by run.

## Coding notes

* Low grip strength is the sex-specific lowest tertile within each cohort; EWGSOP2 cut-offs are <27 kg (men) and <16 kg (women).
* Slow gait is <0.8 m/s; failed semi-tandem stand is <10 s; slow chair rise is five rises taking >15 s.
* The frailty index uses up to 28 deficits (chronic conditions, mobility and instrumental activities, self-rated health,
  BMI, depressive symptoms and cognition in the extreme fifth of the cohort), requires at least 15 non-missing
  deficits, and defines frailty as ≥0.25.
* Injurious falls are coded as a fall with injury; people who did not fall are coded as not exposed. The KLoSA hip-fracture
  item and the MHAS fall-injury item are asked conditionally and are not analysed.
* Covariates: age (natural cubic spline, 4 df), sex, education, wave, BMI, chronic conditions, smoking, depressive
  symptoms and cognition where available. The cognition field is the HRS total score or word recall in CHARLS, ELSA and SHARE.
  BMI, condition count, smoking, depressive symptoms and cognition use cohort medians for missing values. The primary model
  includes missingness indicators for these variables except condition count. Education has a missing category except in CHARLS,
  where it was imputed before model fitting. The complete-case sensitivity analysis requires covariates available for more
  than half the cohort observations.
* Hospital nights are cumulative across admissions since the previous HRS interview or in the preceding 12 months in SHARE.
* Six event types enter the main pooled analysis. Auxiliary HRS joint-replacement cells are retained in step 4 and exported
  by step 13. They do not enter the six-event descriptive summaries, calibration, or primary analyses.
* The original plan preceded the event models for the four additional cohorts and followed preliminary HRS and CHARLS analyses.
  The historical names of files and internal fields are retained for compatibility. Death and the composite of ADL difficulty
  or death could not be modelled as planned because comparable event histories were unavailable for decedents. The survivor
  scenario assigns every decedent all events and disability. It is not a mathematical bound on the ratio of odds ratios.
  The baseline-grip interaction in the grip-change model was expressed per SD lower grip in place of the planned binary indicator. Gait-speed change is not reported.
  The additional compensation marker and deficit-accumulation analyses are exploratory.

## Licence

The code is released under the MIT licence (see `LICENSE`). The source data remain subject to the data providers' terms.
