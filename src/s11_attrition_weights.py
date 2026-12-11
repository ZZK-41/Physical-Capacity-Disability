"""Step 11. Loss to follow-up among survivors: inverse-probability-of-observation weights.

Among baseline person-waves not known to have died by the next interview, the probability that ADL status was
observed at the next interview is modelled within each cohort (logistic model with the common covariates, sex-specific
grip, and every capacity measure and the frailty index available, each with a missing-value indicator). Observed rows
are weighted by the inverse of this probability (truncated at the 1st and 99th percentiles), and the capacity x event
interaction models are refitted with the weights (person-clustered sandwich variance).

Output : results/attrition_weights.json
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import analysis_core as A

PREDICTORS = ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow', 'frail_fi']


def observation_weights(d):
    x = d[d.died_next != 1].copy()
    x['R'] = x.adl_next.notna().astype(float)
    terms = []
    for m in PREDICTORS:
        if m in x and x[m].notna().sum() > 500:
            x[m + '_w'] = x[m].fillna(0); x[m + '_wm'] = x[m].isna().astype(float); terms += [m + '_w', m + '_wm']
    y, X = A.design('R ~ ' + ' + '.join(terms + [A.COV]), x)
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    p = pd.Series(fit.predict(X), index=X.index)
    w = 1 / p
    lo, hi = np.percentile(w, [1, 99])
    w = w.clip(lo, hi)
    out = pd.Series(np.nan, index=d.index); out.loc[w.index] = w
    return out, {'n_at_risk': int(len(x)), 'observed_pct': float(100 * x.R.mean()), 'weight_mean': float(w[x.loc[w.index, 'R'] == 1].mean()),
                 'weight_max': float(w.max())}


def weighted_cell(d, cohort, marker, shock):
    x = d.copy(); x['y'] = x['adl_next']; x['M'] = x[marker]; x['S'] = x[shock]
    x = x.dropna(subset=['y', 'M', 'S', 'ipw'])
    n11 = int(((x.M == 1) & (x.S == 1)).sum())
    if x.S.sum() < 30 or x.M.sum() < 30 or x.y.sum() < 30 or n11 < 15:
        return None
    y, X = A.design('y ~ M*S + ' + A.COV, x)
    r = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=x.loc[X.index, 'ipw']).fit(
        cov_type='cluster', cov_kwds={'groups': x.loc[X.index, 'pid']})
    return {'cohort': cohort, 'marker': marker, 'shock': shock, 'n': int(len(X)), 'coef': float(r.params['M:S']), 'se': float(r.bse['M:S'])}


def main():
    data = A.load_all()
    rows, wsum = [], {}
    for c, d in data.items():
        d = d.copy()
        d['ipw'], wsum[c] = observation_weights(d)
        for m in A.CAPACITY + ['frail_fi']:
            if m not in d or d[m].notna().sum() < 500:
                continue
            for s in A.SHOCKS6:
                if s not in d or d[s].notna().sum() < 500:
                    continue
                r = weighted_cell(d, c, m, s)
                if r:
                    rows.append(r)
    res = {'weights': wsum, 'cells': rows}
    for nm, ms in [('capacity', A.CAPACITY), ('frailty_index', ['frail_fi'])]:
        rr = [r for r in rows if r['marker'] in ms]
        res[nm] = A.pool([r['coef'] for r in rr], [r['se'] for r in rr], [r['cohort'] for r in rr])
    (A.OUT / 'attrition_weights.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    print(json.dumps(r['weights'], indent=1))
    for nm in ['capacity', 'frailty_index']:
        v = r[nm]; print(nm, 'k=%d %.3f (%.3f-%.3f)' % (v['k'], v['RE_exp'], v['lo'], v['hi']))
