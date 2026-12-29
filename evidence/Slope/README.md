# Regression of observed on predicted interactions

The regression uses the inverse sampling variances of the observed estimates and includes an intercept. The sensitivity interval uses the joint influence functions of both estimates. `run_evidence.sh` stages `slope.py` alongside the generated `Models` directory so it can read `original_cells.csv`, `original_cov.npz` and `cross.npz`. The accompanying aggregate verifier recomputes the six-cohort slope and joint interval without staging or refitting.
