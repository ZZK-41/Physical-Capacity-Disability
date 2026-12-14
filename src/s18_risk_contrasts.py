"""Post-hoc contrasts for appendix table S14. Run after step 16.

Uses the authorised local analytic cache and results/competitive_analyses.json.
Recovers the joint covariance omitted from the step-16 archive for HRS, CHARLS
and SHARE only. No refitting of main models, pooling or AUC cross-validation.
The four marginal risks have one common empirical covariate distribution in
each cohort. The percentiles and that distribution are conditionally fixed.
"""
import json

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import expit

import analysis_core as A
from s16_competitive_analyses import COV_CLIN, qr_keep

COHORTS = ('HRS', 'CHARLS', 'SHARE')
# Row order for risks is P10 no admission, P10 admission, P90 no admission,
# P90 admission. The signed contrast is always P10 minus P90 for gaps
# and admission minus no admission within a grip percentile for increments.
CONTRASTS = {
    'risk_no_admission_P10': (1, 0, 0, 0),
    'risk_admission_P10': (0, 1, 0, 0),
    'risk_no_admission_P90': (0, 0, 1, 0),
    'risk_admission_P90': (0, 0, 0, 1),
    'increment_P10': (-1, 1, 0, 0),
    'increment_P90': (0, 0, -1, 1),
    'gap_no_admission': (1, 0, -1, 0),
    'gap_admission': (0, 1, 0, -1),
    'difference_in_increments': (-1, 1, 1, -1),
}


def contrasts(cohort, data, previous):
    # Exact eligibility, numeric wave and education terms, scale and design
    # selection from step 16 clinical(). Do not switch to primary tertiles.
    x = data.dropna(subset=['S_hosp', 'adl_next', 'grip', 'age', 'female',
                            'educ', 'wave', 'pid']).copy()
    x = x[x.educ >= 0].copy()
    n, persons = len(x), x.pid.nunique()
    if (n, persons, int(x.adl_next.sum())) != (
            previous['n'], previous['persons'], previous['events']):
        raise ValueError(f'{cohort}: different step-16 sample')
    x['g'] = (x.grip - x.grip.mean()) / x.grip.std()
    x['y'] = x.adl_next
    x['S'] = x.S_hosp.astype(int)
    y, full = patsy.dmatrices('y ~ S*g + ' + COV_CLIN, x,
                               return_type='dataframe', NA_action='raise')
    keep = qr_keep(full)
    model = sm.GLM(y, full[keep], family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': x.loc[full.index, 'pid']})
    if not model.converged:
        raise ValueError(f'{cohort}: model did not converge')
    beta, V = model.params.to_numpy(), model.cov_params().to_numpy()
    grid = np.percentile(x.g, [10, 90])
    np.testing.assert_allclose(grid, np.asarray(previous['grid'])[[0, 4]],
                               rtol=0, atol=1e-9)
    risks, gradients, check = [], [], []
    for g in grid:
        key = str(round(float(g), 3))
        for admission in (0, 1):
            design = patsy.build_design_matrices(
                [full.design_info], x.assign(S=admission, g=g),
                return_type='dataframe', NA_action='raise')[0][keep].to_numpy()
            p = expit(design @ beta)
            risks.append(p.mean())
            gradients.append((design * (p * (1 - p))[:, None]).mean(axis=0))
            check.append(previous[('risk_no_event', 'risk_event')[admission]][key])
    C = np.asarray(list(CONTRASTS.values()), dtype=float)
    theta = C @ np.asarray(risks)
    G = C @ np.asarray(gradients)
    se = np.sqrt(np.diag(G @ V @ G.T))
    if not np.isfinite(se).all():
        raise ValueError(f'{cohort}: invalid uncertainty')
    # Check every archived marginal risk plus both increments and their SEs.
    keys = [str(round(float(g), 3)) for g in grid]
    check += [previous['ard'][key] for key in keys]
    check += [previous['ard_se'][key] for key in keys]
    np.testing.assert_allclose(np.r_[theta[:6], se[4:6]], check, rtol=0, atol=1e-8)
    np.testing.assert_allclose([theta[4] - theta[5], theta[7] - theta[6]],
                               theta[8], rtol=0, atol=1e-12)
    return [dict(cohort=cohort, person_waves=n, persons=persons,
                 contrast=name, unit='percent' if name.startswith('risk_') else 'pp',
                 estimate=100*t, se=100*s, ci_low=100*(t-1.96*s), ci_high=100*(t+1.96*s))
            for name, t, s in zip(CONTRASTS, theta, se)]


def main():
    previous = json.loads((A.OUT / 'competitive_analyses.json').read_text(
        encoding='utf-8'))['clinical']
    data = A.load_all(names=COHORTS, use_cache=True)
    rows = [row for c in COHORTS for row in contrasts(c, data[c], previous[c])]
    out = A.OUT / 'tables' / 'risk_contrasts.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('S14: 3 cohorts, 24 archived values matched, 27 aggregate estimates saved.')


if __name__ == '__main__':
    main()
