# Matched subgroup analysis

`run_evidence.sh` fits the original subgroup cells, retains combinations represented in both groups and contrasts women with men and ages under 75 with ages 75 years or older. On the log scale the paired sampling covariance is VAA + VBB − VAB − VBA. The DL weights of the paired contrast also apply to the two group estimates. Cross-group covariance allows a participant to contribute in both age ranges.

`all_cells.csv` and `covariance.npz` use the same row order. `primary.csv` gives the four matched contrasts. `overlap.csv` counts each person within the union of the matched combinations. `comparisons.csv` includes sensitivity analyses with alternative weighting and covariance assumptions.
