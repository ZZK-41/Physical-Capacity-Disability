# Analysis code: physical capacity × acute-event interaction models for incident ADL difficulty in six harmonised ageing cohorts

This repository contains the complete code used to clean and link the source files, construct the analytic variables, fit
the statistical models, and run all robustness and validation analyses. It produces aggregate results only. Plotting and
document-generation code is not included.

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
cut-offs, continuous grip with a measurement-error correction, restriction to good self-rated health, a complete-case analysis, a survivor-selection
bound, inverse-probability weights for loss to follow-up, sex and age subgroups, a deficit-accumulation frailty index,
length of hospital stay, and change in grip strength as a continuous outcome. Step 15 adds the review checks (temporal
order, non-completion of physical tests, missing gait speed, the bound on amplification, length of hospital stay, change
in grip strength on relative scales, and the items of the frailty index).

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
* Run time on a current laptop: about 24 minutes (steps 1–14 about 17 minutes, step 15 about 7 minutes).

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
| 16 | `s16_competitive_analyses.py` | steps 1–4, 13 | `results/competitive_analyses.json`, `results/tables/review_S22`–`review_S24` (appendix tables S13–S14) |

Shared modules: `settings.py` (paths), `cohort_hrs.py` and `cohort_charls.py` (cohort-specific selection and coding),
`analysis_core.py` (analytic frames, models, standardisation, pooling), `review_checks/common.py` (helpers for step 15).
The first call of `analysis_core.load_all()` caches the six analytic frames in `cache/analytic_cohorts.pkl`.

## Cohort differences, two-level synthesis, and clinical risk (step 16)

Step 16 restricts the cells to the four capacity measures and the six prespecified events (joint replacement is not used). It refits or re-pools existing cells to answer three questions raised in review. It writes
`results/competitive_analyses.json` and, through `competitive_tables.py`, the long-format tables S22–S24 that supply appendix tables S13 and S14.

| Question | Analysis | Table |
|---|---|---|
| Why do HRS and CHARLS differ? | Common events, low grip only, standardisation to the HRS age distribution, event weights, and probit interaction and baseline coefficients | S22 (appendix table S13) |
| Does the result transport to a new cohort? | Two-level random-effects model with cells nested in cohorts and event types (known sampling variances, MHAS excluded; likelihood profiled over the mean, so the reported estimate is the generalised least-squares mean at the optimised variance components); 95% DerSimonian–Laird prediction interval across cohort-level estimates | S23 (appendix table S13) |
| What does grip add at hospital admission? | Standardised absolute risk of new ADL difficulty by grip percentile, risk ratio, and 5-fold cross-validated AUC (HRS, CHARLS, SHARE) | S24 (appendix table S14) |

## Review checks (step 15)

Step 15 runs seven sensitivity analyses added after the pre-submission review, in this order (r03 uses the output of
r02). Each one is in `src/review_checks/` and can also be run on its own from `src/`, e.g.
`python -m review_checks.r05_amplification_bound`.

| Check | Question |
|---|---|
| `r02_temporal_order` | HRS lagged design: free of ADL difficulty at t+1, new ADL difficulty at t+2, so the event precedes onset |
| `r03_test_noncompletion` | People unable to complete a physical test counted as low capacity; CHARLS lagged design; two-cohort lagged estimate |
| `r04_gait_missing` | People without a gait-speed measurement, excluded from the HRS and CHARLS samples, added back |
| `r05_amplification_bound` | Upper limit of the relative latent impact under other pooling methods (HKSJ, two-stage, leave-one-cohort-out, dependence-allowing) and designs |
| `r06_event_severity` | Long and short hospital stays, and whether new ADL difficulty at the same interview explains the frailty-index result |
| `r07_grip_change` | Change in grip strength on percentage and log scales, with weights for missing follow-up grip, a worst-case bound, and a 4-year HRS event window |
| `r08_frailty_mechanism` | Frailty index rebuilt without mobility and IADL items; frailty and capacity product terms in one model |

Every check first refits the corresponding cells of the main analysis from the same run (steps 4–14) and is reported as
"not reproduced" if they differ by more than 1e-6. A check that fails is recorded and the others still run; the script
exits with 1 if any check failed, was skipped or was not reproduced. `results/review_checks.json` lists, for each check,
its status, the reproduction result, the main estimates and the run time, together with the software versions.

When all checks pass, step 15 writes appendix tables S6, S8, S9, S10 and S12 to
`results/tables/review_S14_temporal_order.csv` … `review_S21_survivor_bound.csv`. Each is in long format, one row per
value: position in the table (`section`, `row`, `column`), `estimate`, `ci_low`, `ci_high`, `k`, `I2`, the value as
printed (`display`) and the result it comes from (`source`). The values are read from the outputs of the checks; the
only new computation is the within-cohort relative latent impact (S16, checked against r05 for HRS and CHARLS). The
README of the data package lists which review table supplies which appendix table.

Options: `--only r02,r05` runs selected checks (the appendix tables are then built only with `--tables`);
`--reference DIR` compares every JSON and CSV output with the file of the same name in `DIR` (tolerance 1e-9) and marks
a check as failed if any value differs.

If only the cache is available (no source files configured), step 15 still runs. The few items that the loaders read
directly from the source files (HRS joint replacement, CHARLS frailty-index items) are then left missing; none of them
enters the capacity-measure cells, which the reproduction check confirms, and the files concerned are listed in
`results/review_checks.json`.

## Outputs

All outputs in `results/` are aggregate statistics (counts, means, regression coefficients, pooled estimates). The CSV
files in `results/tables/` are flat versions of the JSON files; their columns are described in the data dictionary that
accompanies the research data. All estimates are deterministic; no random numbers are used.

## Coding notes

* Low grip strength is the sex-specific lowest tertile within each cohort; EWGSOP2 cut-offs are <27 kg (men) and <16 kg (women).
* Slow gait is <0.8 m/s; failed semi-tandem stand is <10 s; slow chair rise is five rises taking >15 s.
* The frailty index uses up to 28 deficits (chronic conditions, mobility and instrumental activities, self-rated health,
  BMI, depressive symptoms and word recall in the extreme fifth of the cohort), requires at least 15 non-missing
  deficits, and defines frailty as ≥0.25.
* Injurious falls are coded as a fall with injury; people who did not fall are coded as not exposed. The KLoSA hip-fracture
  item and the MHAS fall-injury item are asked conditionally and are not analysed.
* Covariates: age (natural cubic spline, 4 df), sex, education, wave, BMI, chronic conditions, smoking, depressive
  symptoms and word recall, with median imputation and missing-value indicators.

## Licence

The code is released under the MIT licence (see `LICENSE`). The source data remain subject to the data providers' terms.
