"""Step 4b. Missing data for the analysis variables in the analytic samples.

For each cohort, the denominator is the person-waves with new ADL difficulty known at the next interview
(the analytic sample). Values are the percentage of those person-waves with a missing value. An absent column is blank. A column with no observations is 100% missing.
any_event denotes the percentage missing every available event indicator simultaneously. Aggregate counts only.

Input : cache/analytic_cohorts.pkl (or the harmonised source files through analysis_core.load_all)
Output: results/tables/missingness.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_core as A  # noqa: E402

VARS = [('grip', 'Grip strength'), ('gait', 'Gait speed'), ('semi_fail', 'Semi-tandem stand'),
        ('chair_slow', 'Five chair rises'), ('bmi', 'BMI'), ('dep', 'Depressive symptoms'),
        ('recall', 'Cognition (HRS total score or word recall where available)'), ('educ', 'Education')]
EVENTS = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj']


def main():
    data = A.load_all(use_cache=True)
    rows = []
    for cohort, d in data.items():
        x = d[d.adl_next.notna()]
        n = len(x)
        row = {'cohort': cohort, 'n': n}
        for col, _ in VARS:
            row[col] = None if col not in x else round(100 * float(x[col].isna().mean()), 1)
        ev = x[[e for e in EVENTS if e in x]]
        row['any_event'] = round(100 * float(ev.isna().all(axis=1).mean()), 1) if ev.shape[1] else None
        rows.append(row)
    out = pd.DataFrame(rows)
    path = A.OUT / 'tables' / 'missingness.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    return out


if __name__ == '__main__':
    main()
