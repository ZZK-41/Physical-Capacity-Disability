# Physical capacity as distance from the disability threshold rather than sensitivity to acute health events

## Statistical analysis code

Use the three launchers from this directory. See `REPRODUCE.md` for the full commands, checks available without participant records and separate steps for the three-visit and common-activity analyses. The numerical values for Figures 1–6 are included in the data archive. The export scripts use these values directly, without graphics software. See the numerical export instructions in `REPRODUCE.md`.

For each cohort, measure and event combination, a logistic model estimates the event association at higher physical capacity and its change at lower capacity. The exponentiated product coefficient is the ratio of event odds ratios. The standardised event risk difference at higher capacity is subtracted from the corresponding difference at lower capacity. A model omitting the product term gives the common-odds-ratio prediction using the same covariate distribution. Paired residuals compare these two fits.

`run_all.sh` builds the local cohort cache and aggregate pipeline results. `run_evidence.sh` uses the cache to estimate cross-cell and cross-model covariance, fit the matched subgroups, check follow-up and estimate the additional results. `run_addendum.sh` uses those outputs to produce all paired scenarios in Supplementary Table 6, event definitions, risk sets and country-adjusted estimates. Both additional launchers require fresh output directories and stop at a failed step.

The code and the aggregate data are distributed separately. For verification, place the extracted `Research_Data/` folder beside this repository. Run the integrity checks in [REPRODUCE.md](REPRODUCE.md) before creating local configuration or output files.

For the current table numbers see `../Research_Data/README.md`. In particular, S7 is the multiplier analysis in Supplementary Table 6. S17 and S18 denote the three-visit analyses in Supplementary Table 13. The `review_S` files are numbered separately. Provider acknowledgements and release dates are in `../Research_Data/data_sources.md`.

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

These seven Stata files cover the main analysis. The proxy extension additionally requires the two HRS files listed in `../Research_Data/data_sources.md`.

## Requirements

* Python 3.13 with the packages in `requirements.txt` (or `conda env create -f environment.yml`).
* About 8 GB of memory (reading the RAND HRS file needs about 3 GB) and 2 GB of free disk space for the local cache.
* The software environment records the versions used to generate the original outputs.

## Checking the aggregate data without the source files

With the companion `Research_Data` directory next to this repository, run from
the repository root. These checks require only the Python 3.9+ standard library.
No configuration file or individual-level data are needed. `verify_aggregate.py`
and `verify_intervals.py` provide the longer verification described in
`REPRODUCE.md`; together they require NumPy, pandas and SciPy.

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
2. Set each entry of `raw_files` to the location of the corresponding source file. Resolve relative paths from the repository root.
3. `cache_dir` (default `work/cache`) receives individual-level extracts. Keep it local and never share or commit it.
4. `results_dir` (default `results`) receives the aggregate outputs.

Alternatively, set the environment variable `STUDY_CONFIG` to the path of a configuration file.

## Running the original analysis steps

From the repository root:

    bash run_all.sh

The launcher executes the following steps in sequence.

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
| 16 | `s16_competitive_analyses.py` | steps 1–4, 13 and 15 | `results/competitive_analyses.json`, `results/tables/review_S22`–`review_S24` (archived comparisons and Supplementary Tables 8 and 15) |
| 17 | `s17_aggregate_checks.py`, `countcheck.py` | preceding aggregate outputs | `results/tables/summary_checks.csv`, `results/appendix_counts.json` |
| 18 | `s18_risk_contrasts.py` | analytic cache; `results/competitive_analyses.json` | `results/tables/risk_contrasts.csv` (Supplementary Table 15) |
| 19 | `s19_transfer.py` | analytic cache; `results/tables/interaction_cells.csv` | `results/tables/transfer_scores.csv` (Supplementary Table 15), `results/tables/transfer_scores_by_admission.csv` |
| 21 | `s21_observed_expected.py` | analytic cache; `results/tables/interaction_cells.csv` | `results/observed_expected.json`, `results/tables/observed_expected_cells.csv`, `results/tables/observed_expected_pooled.csv` |
| 22 | `s22_cohort_groups.py` | aggregate outputs of steps 13, 14, 17 and 21 | `results/tables/cohort_groups.csv` (main Table 2 and Supplementary Table 9) |
| 23 | `s23_gait_change.py` | analytic cache; HRS panel and CHARLS caches; harmonised ELSA, SHARE and MHAS files | `results/gait_change.json`, `results/tables/gait_change_cells.csv`, `results/tables/gait_change_pooled.csv` (Supplementary Table 12) |

Shared modules: `settings.py` (paths), `cohort_hrs.py` and `cohort_charls.py` (cohort-specific selection and coding),
`analysis_core.py` (analytic frames, models, standardisation, pooling), `review_checks/common.py` (helpers for step 15).
The first call of `analysis_core.load_all()` caches the six analytic frames in `work/cache/analytic_cohorts.pkl` with the example configuration.

## Cohort differences, two-level synthesis, and clinical risk (step 16)

Step 16 restricts the cells to the four capacity measures and six event types. Its outputs include
`results/competitive_analyses.json` and, through `competitive_tables.py`, the long-format analysis files review_S22–review_S24. The exporter reads exact reference estimates from the step-15 S16 table. S22 contains conventional contrasts. The additional dependence-adjusted contrasts appear in step 17.

| Question | Analysis | Table |
|---|---|---|
| Why do HRS and CHARLS differ? | Common events, low grip only, standardisation to the HRS age distribution, event weights, and probit interaction and baseline coefficients | review_S22 (archived cohort comparisons) |
| Does the result transport to a new cohort? | Two-level random-effects model with cells nested in cohorts and event types (known sampling variances, MHAS excluded; likelihood profiled over the mean, so the reported estimate is the generalised least-squares mean at the optimised variance components); 95% DerSimonian–Laird prediction interval across cohort-level estimates | review_S23 (archived two-level fit and Supplementary Table 8 prediction intervals in the JSON file) |
| What information does grip add among those reporting admission? | Standardised absolute risk of new ADL difficulty by grip percentile, risk ratio, and 5-fold cross-validated AUC (HRS, CHARLS, SHARE and MHAS, with MHAS in the JSON file) | review_S24 (Supplementary Table 15) |

## Additional analyses

| Module | Function |
|---|---|
| `evidence/Models` | Refit the original and country-adjusted models, sum influence functions by participant and check prediction in withheld groups. Country-by-wave intercepts are fitted only for the SHARE grip and admission combination. |
| `evidence/Multipliers` and `addendum/s7_paired_all_rows.py` | Fit scenarios with the common event log odds ratio multiplied by k in the low-capacity group. Use the latter for all seven sets of estimates in Supplementary Table 6. |
| `evidence/Subgroups` | Compare matched combinations by sex and age. The same participant can contribute at different ages. |
| `evidence/Slope` | Recompute the slope allowing for error in both contrasts and their covariance. |
| `evidence/SourceQC` | Reconstruct cohort eligibility, death coding and the four-activity outcome. The timing engine separately produces the C, D and F analyses using all eligible cells in each design. |
| `evidence/Selection` | Rebuild linkage, examine observation weights in the matched D and F subset, and link HRS exit interviews. |
| `evidence/Calibration` and `evidence/Korea` | Evaluate transferred predictions. The Korean facility-use variable is ancillary and differs from admission in HRS, CHARLS and SHARE. |
| `evidence/Deficits` | Compare the full and reduced indices in the same eligible records. |
| `addendum/country_wave_pool.py` | Summarise the country-by-wave single cell and pool the separate country-adjusted models across cohorts. |
| `addendum/heterogeneity_sign.py` | Cochran's Q across the four capacity measures and the six events, the sign test of observed minus predicted absolute interaction across cells, and covariance-adjusted versions of both tests that allow for correlations between cells of the same cohort. Reads `tables/pooled_estimates.csv`, `tables/observed_expected_cells.csv`, `evidence/Models/original_cells.csv` and `evidence/Models/original_cov.npz`; compare with `addendum/Heterogeneity/` in the data archive. |

## Coding notes

* A missing event indicator in the analytic file can reflect exclusion of a source item. For instance, the MHAS fall-injury and KLoSA hip-fracture items were excluded because they were conditional on earlier responses.

* In the four-activity comparison, each eligible interval is retained. The two definitions are applied to the same records in each cell. In the held-out prediction analysis, a person contributes only the first eligible interval per combination. The low-capacity group with the event is withheld. The reported SHARE estimates from this check include country indicators. The support rule requires at least 100 held-out people and at least five cases and five non-cases in each of the other three groups.
* The main visual contrast for grip change uses the estimated event coefficient for the reference group and the sum of the event and product coefficients for the comparison group. Only the reference coefficient and the between-group contrast have archived intervals. Computing an interval for the sum would require their covariance.

* The interval beginning at SHARE wave 2 ends at wave 4 for events and activities of daily living (ADL). The audit scripts use the same interval as the main analysis.
* The MHAS fields used for the composite require the same disease measurement at both visits. Fields for heart attack and a broader respiratory condition including asthma were available. Neither was substituted for heart disease or chronic lung disease. Events in this composite therefore comprise stroke and cancer. MHAS contributed admission estimates to the main and three-visit analyses. In the extreme sensitivity analysis, the inclusion of deaths allowed additional event types.

* Baseline age thresholds are 65 years for HRS and 60 years elsewhere. Baseline gait was required in HRS and CHARLS and grip in the remaining cohorts. HRS required zero proxy and nursing-home codes. CHARLS did not apply these exclusions. In ELSA, SHARE, KLoSA and MHAS, the broad selection labels in `sample_flow.csv` denote exclusion of proxy code 1 and institutional residence code 1 where available. SHARE proxy code 2 was retained. Unknown values cannot establish self-response or community residence.
* SHARE wave 3 supplies death status for the interval from waves 2 to 4.
* Use observed-interaction weights to pool the standardised differences, predictions and paired residuals. For each interval estimate heterogeneity for that specific contrast. Models condition on the estimated weights and covariate distributions. The explanatory ratio of pooled event coefficients differs from the implied multiplier.
* In the extreme scenario, all deaths are assigned both a positive event and disability. This can add otherwise ineligible cells.
* The correspondence between historical table labels and Supplementary Tables is in `../Research_Data/README.md`.

## Licence

See `LICENSE` for code and `../Research_Data/LICENSE.txt` for data reuse conditions.
