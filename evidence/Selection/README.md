# Follow-up and HRS proxy interviews

The main three-visit results are in `Research_Data/evidence_inputs/reference/Timing`. This module repeats the linkage checks, compares shared physical-capacity combinations in D and F, and examines observation weights. `Death_fixed` is a sensitivity that gives recorded deaths unit weight. Each covariance file is indexed by the corresponding `cells.csv`. The four matrices are for the log ratio, observed and predicted interaction, and paired residual. The three absolute contrasts are in percentage points.

The proxy analysis requires both the RAND Exit archive and the harmonised End of Life file. `run_evidence.sh` creates the local configuration from the supplied paths and local study configuration. For an aggregate check from `Research_Code`, run `python evidence/Selection/validate.py ../Research_Data/evidence/Selection`.
