"""Step 12. Complete-case analysis and a modification of the planned grip-change analysis.

(a) Complete-case analysis: capacity x event interaction models restricted to person-waves with no missing covariate
    (covariates available in a cohort only; a covariate missing for most of a cohort is not required).
(b) Change in grip strength to the next measurement ~ event x grip (per SD lower, sex-specific) + spline of baseline grip
    + covariates, in SHARE and KLoSA, pooled across cells. The plan used a binary low-grip indicator.

Output : results/prespecified_checks.json
"""
import json
import numpy as np
import statsmodels.api as sm
import analysis_core as A

REQ = [('bmi_m', 'bmi'), ('conde_m', 'conde'), ('smoken_m', 'smoken'), ('dep_m', 'dep'), ('recall_m', 'recall')]


def complete_case(d):
    keep = np.ones(len(d), bool)
    used = []
    for flag, var in REQ:
        if flag in d and d[var].notna().mean() > 0.5:
            keep &= (d[flag] == 0).values; used.append(var)
    if (d['educ_c'] != -1).mean() > 0.5:
        keep &= (d['educ_c'] != -1).values; used.append('educ')
    return d[keep].copy(), used


def logit_cell(x, cohort, m, s):
    x = x.copy(); x['y'] = x['adl_next']; x['M'] = x[m]; x['S'] = x[s]
    x = x.dropna(subset=['y', 'M', 'S'])
    n11 = int(((x.M == 1) & (x.S == 1)).sum())
    if x.S.sum() < 30 or x.M.sum() < 30 or x.y.sum() < 30 or n11 < 15:
        return None
    r, X, fam = A.fit('y ~ M*S + ' + A.COV, x, 'logit')
    return {'cohort': cohort, 'marker': m, 'shock': s, 'n': int(len(X)), 'coef': float(r.params['M:S']), 'se': float(r.bse['M:S'])}


def grip_change(d, cohort, shock):
    if 'n_grip' not in d:
        return None
    x = d.dropna(subset=['grip', 'n_grip', shock]).copy()
    if len(x) < 500:
        return None
    x['dgrip'] = x.n_grip - x.grip; x['S'] = x[shock]
    x['gz'] = -(x.grip - x.groupby('female').grip.transform('mean')) / x.groupby('female').grip.transform('std')
    y, X = A.design('dgrip ~ S*gz + cr(grip, df=4) + ' + A.COV, x)
    r = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': x.loc[X.index, 'pid']})
    ci = r.conf_int()
    return {'cohort': cohort, 'shock': shock, 'n': int(len(X)), 'n_shock': int(x.loc[X.index, 'S'].sum()),
            'shock_effect_kg_at_mean': {'est': float(r.params['S']), 'lo': float(ci.loc['S', 0]), 'hi': float(ci.loc['S', 1])},
            'interaction_kg_per_SD_lower_grip': {'est': float(r.params['S:gz']), 'se': float(r.bse['S:gz']), 'lo': float(ci.loc['S:gz', 0]),
                                                 'hi': float(ci.loc['S:gz', 1]), 'p': float(r.pvalues['S:gz'])}}


def main():
    data = A.load_all()
    cc_rows, cc_used = [], {}
    for c, d in data.items():
        x, used = complete_case(d); cc_used[c] = {'covariates_required': used, 'person_waves_kept': int(len(x)), 'person_waves_all': int(len(d))}
        for m in A.CAPACITY:
            if m not in x or x[m].notna().sum() < 500:
                continue
            for s in A.SHOCKS6:
                if s in x and x[s].notna().sum() >= 500:
                    r = logit_cell(x, c, m, s)
                    if r:
                        cc_rows.append(r)
    gc = [g for c, d in data.items() for s in A.SHOCKS6 if s in d for g in [grip_change(d, c, s)] if g]
    p = A.pool([g['interaction_kg_per_SD_lower_grip']['est'] for g in gc], [g['interaction_kg_per_SD_lower_grip']['se'] for g in gc], [g['cohort'] for g in gc])
    res = {'complete_case': {'by_cohort': cc_used, 'cells': cc_rows,
                             'pooled': A.pool([r['coef'] for r in cc_rows], [r['se'] for r in cc_rows], [r['cohort'] for r in cc_rows])},
           'grip_change_per_SD_lower_grip': {'cells': gc, 'pooled_kg': {'k': p['k'], 'kg': p['RE_coef'], 'lo': p['RE_coef'] - 1.96 * p['RE_se'],
                                                                        'hi': p['RE_coef'] + 1.96 * p['RE_se'], 'I2_pct': p['I2_pct']}}}
    (A.OUT / 'prespecified_checks.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    v = r['complete_case']['pooled']; print('complete case k=%d %.3f (%.3f-%.3f)' % (v['k'], v['RE_exp'], v['lo'], v['hi']))
    print('grip change per SD lower grip', json.dumps(r['grip_change_per_SD_lower_grip']['pooled_kg']))
