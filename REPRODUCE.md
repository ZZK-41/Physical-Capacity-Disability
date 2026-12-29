# Physical capacity as distance from the disability threshold rather than sensitivity to acute health events

## Verify the statistical results

Extract the two archives side by side. Alternatively, clone this repository as `Research_Code/` and extract the matching local `Research_Data/` alongside it. Keep `Research_Data.zip` in their parent directory for the optional timing analysis. Verify a clean checkout before creating local files. The data are distributed separately and are not stored in this repository. From that directory run both commands with Python 3, NumPy, pandas and SciPy. Leave assertions enabled. The checks use only the extracted aggregate files and do not read participant data.

```sh
python -B Research_Code/verify_aggregate.py
python -B Research_Code/verify_intervals.py
```

The first verifier checks the SHA-256 manifest of each extracted archive, its file list and every internal checksum. It uses aggregate cell estimates and sampling covariance matrices to recalculate pooled estimates. A successful run ends with `RESULT: ALL PASS` followed by the number of numerical checks. The second verifier recalculates the two prediction intervals in Supplementary Table 8 and checks the displayed probit and index limits. A mismatch raises an error.

The first verifier also checks sample flow, event rates, subset analyses, country adjustment, the regression slope, matched sex and age contrasts, three-visit results, transfer calibration, holdout and proxy calculations, grip percentiles, event completeness and the four-activity sensitivity estimates. The underlying linkage, covariate construction and model fits require authorised participant records. For all rows of `tables/frailty_descriptive_counts.csv`, the first verifier checks the integer counts against `json/appendix_counts.json` and the fractions against unrounded aggregate rates. See `Research_Data/README.md` for the complete file map to Supplementary Tables 1–16. The scenario analysis labelled S7 corresponds to Supplementary Table 6. The three-visit analyses labelled S17 and S18 correspond to Supplementary Table 13.

## How the intervals are calculated

The DerSimonian–Laird moment estimator uses the sampling variances on the diagonal. Normalised random-effects weights w give variance wᵀVw + τ²wᵀw, with participant-clustered sampling covariance V and the between-cell variance τ² for the quantity being pooled. Observed, predicted and paired residual estimates use the same weights, estimated from the observed interaction. Each has its own τ². The paired sampling covariance includes the covariance of both fits. Inference conditions on the weights and the observed covariate distributions.

At low capacity, the scenario multiplier k changes the common event coefficient β to kβ on the logit scale. The event odds ratio is exp(kβ). The implied k solves the equation that the pooled observed minus predicted difference equals zero. Its standard error is the standard error of the paired difference at that root divided by the absolute local derivative of the pooled prediction. The verifier interpolates the five saved points near the root and compares the numerical derivative with the weighted analytic derivative. This local check does not fit the underlying response curve anew.

Computations use unrounded estimates. The absolute tolerance for agreement with the full-precision summaries is 10⁻⁸. The numerical derivative uses 10⁻⁷. The coefficient-screen check uses 0.005 percentage points because its reference is printed to two decimal places. The three-visit analysis uses 1.96, while the paired primary analysis uses the 97.5th standard normal percentile.

## Additional checks after extraction

With both archives extracted into the same folder, change to the `Research_Code` directory. The following commands use only aggregate inputs. Choose fresh output names.

```sh
python src/s17_aggregate_checks.py ../Research_Data --output check.csv
python src/countcheck.py ../Research_Data --output counts.json
python src/s22_cohort_groups.py --data ../Research_Data --out check_s16
python src/check_revision.py ../Research_Data
python evidence/Selection/validate.py ../Research_Data/evidence/Selection
python addendum/country_wave_pool.py ../Research_Data/evidence/Models country_check
python addendum/heterogeneity_sign.py ../Research_Data heterogeneity_check
```

Compare the regenerated tables with `Research_Data/tables/summary_checks.csv`, `json/appendix_counts.json`, `tables/cohort_groups.csv`, `addendum/Country/country_pools.csv` and `addendum/Heterogeneity/`. The last command checks heterogeneity across measures and events and the direction of the differences between observations and predictions.

The Wald comparisons use the full sampling covariance of the pooled log ratios, including covariance within and between groups. Each diagonal also includes the group-specific between-cell variance times the sum of squared normalised weights. The sign test includes all eligible combinations. Its covariance-adjusted version accounts for correlations within cohorts. Reference values for the numerical tests are in `Research_Data/verification_targets.json`.

## Numerical exports

Place the editable Supplementary Information document beside the two extracted directories. Run these commands from their parent directory with Python 3.10 or later. Use a fresh output name for each export. Set `--supplement` to the actual file name if it differs.

```sh
python3 -B Research_Code/build_supplementary_data.py regenerated.csv
python3 -B Research_Code/build_source_data.py regenerated --supplement Supplementary_Information.docx
```

The first command recreates the 107 rows of Supplementary Data 1. The second exports 25 CSV files and `sheets.json`. It reads the numerical values for Figures 1–6 from `Research_Data/figure_inputs/source_rows.json`, the primary tables from aggregate results and the 16 bookmarked supplementary tables from Word. Retain the Word bookmarks when editing. Both scripts also accept `--research Research_Data.zip` in place of the extracted data directory. No plotting code is needed.

The optional workbook renderer uses Node.js 22 or later with `@oai/artifact-tool` 2.8.268 installed in the Node.js project. The numerical exports are independent of this step.

```sh
node Research_Code/build_source_data.mjs regenerated/sheets.json regenerated/Source_Data.xlsx
```

## Refit from authorised sources

Obtain the seven source files in `Research_Data/data_sources.md` under each provider’s terms. The proxy extension in Supplementary Table 14 also requires the two specified HRS end-of-life files. Provider acknowledgements and release dates are in `Research_Data/data_sources.md`. In a fresh local environment use Python 3.13 and install `requirements.txt`. The reference environment was Python 3.13.12, NumPy 2.4.2, pandas 2.3.3, SciPy 1.17.0, statsmodels 0.14.6, patsy 1.0.2, pyreadstat 1.3.5 and scikit-learn 1.8.0. Use Python with assertions enabled.

From `Research_Code`, copy `config.example.json` to `config.json` and point `raw_files` to your authorised copies. Use separate, empty cache and results directories and run from the code directory. Keep raw inputs, local configurations and intermediate files private. Load only trusted caches produced from these sources.

```sh
export STUDY_CONFIG="$PWD/config.json"
export AGG="$PWD/../Research_Data/evidence_inputs"
export REFERENCE="$AGG/reference"
export EOL_FILE="$PWD/data/raw/H_HRS_EOL_a.dta"
export EXIT_FILE="$PWD/data/raw/randhrsexit1994_2020v1_STATA.zip"
bash run_all.sh
OUT=evidence_out bash run_evidence.sh
EVIDENCE_OUT=evidence_out OUT=addendum_out bash run_addendum.sh
```

Set `EOL_FILE` and `EXIT_FILE` to the actual paths. Unsetting both skips the Selection module, including its weighted and HRS proxy analyses. Each module logs to the new output directory. The shell launchers stop at errors. The supplied references in `evidence_inputs` serve as benchmarks for these reruns.

Two additional source-level analyses run separately from the same code directory.

```sh
python evidence/SourceQC/timing_engine.py --config "$STUDY_CONFIG" --data ../Research_Data.zip --out timing_out
python evidence/SourceQC/recheck.py "$STUDY_CONFIG" ../Research_Data sourceqc_out
```

The timing engine generates the full eligible-cell estimates for Supplementary Table 13. The separate selection analysis uses matched combinations to examine weighting and inclusion of deaths. The four-activity analysis is in `recheck.py`. See the archive READMEs for detailed file mappings.

## Provenance and reuse

For SHARE, the interval beginning at wave 2 uses wave 4 for ADL and new disease reports and includes wave 3 for deaths.

The scenario files distinguish predictions from residuals and include evaluations near the roots. The three-visit covariance arrays correspond to the cell, flow, coverage and pooled tables. The four-activity analysis includes estimates and sampling covariance matrices for both outcome definitions.

The original source data are excluded. See `Research_Code/LICENSE` and `Research_Data/LICENSE.txt`. The original aggregate licence does not extend automatically to the additional review materials. The figure-level numbers are part of the data archive. Plotting code is not included. Each archive has an internal SHA-256 manifest.
