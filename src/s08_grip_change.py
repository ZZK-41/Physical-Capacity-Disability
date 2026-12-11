"""Step 8. Continuous capacity outcome: change in grip strength (kg) to the next grip measurement after an event,
by frailty (FI >=0.25) and by slow gait (HRS). SHARE and KLoSA: next wave (about 2 years). HRS: next physical-measure
wave (4 years), with hospitalisation in either 2-year interval. Adjusted for baseline grip (spline) and covariates.
A constant event effect predicts no interaction.

Output : results/grip_change.json
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import analysis_core as A
import cohort_hrs
from settings import CACHE


def hrs_grip(d):
    pm = pd.read_pickle(CACHE / 'hhrs_pm.pkl').set_index('hhidpn')
    pm.index = pm.index.astype(str)
    hp = cohort_hrs.prepare().rename(columns={'hhidpn': 'pid'})
    hp = hp[hp.adl5a == 0][['pid', 'wave', 'f2_hosp', 'f2_iwstat']].assign(pid=lambda z: z.pid.astype(str))
    d = d.merge(hp, on=['pid', 'wave'], how='left')
    ng = np.full(len(d), np.nan)
    for w in range(8, 13):
        sel = np.where(d.wave.values == w)[0]; c = f'r{w + 2}gripsum'
        if c in pm.columns:
            ng[sel] = pd.to_numeric(pm[c], errors='coerce').reindex(d.pid.values[sel]).to_numpy()
    d['n_grip'] = np.where((ng > 0) & (ng <= 100), ng, np.nan)
    d['S_hosp4'] = np.where(d.S_hosp.notna() & d.f2_hosp.notna(), ((d.S_hosp == 1) | (d.f2_hosp == 1)).astype(float), np.nan)
    return d


def model(d, cohort, shock, mod):
    x = d.dropna(subset=['grip', 'n_grip', shock, mod]).copy()
    if len(x) < 500 or x[shock].sum() < 50 or x[mod].sum() < 50:
        return None
    x['dgrip'] = x.n_grip - x.grip; x['S'] = x[shock]; x['M'] = x[mod]
    y, X = A.design('dgrip ~ S*M + cr(grip, df=4) + ' + A.COV, x)
    r = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': x.loc[X.index, 'pid']})
    ci = r.conf_int()
    return {'cohort': cohort, 'shock': shock, 'modifier': mod, 'n': int(len(X)), 'n_shock': int(x.loc[X.index, 'S'].sum()),
            'n_mod_shock': int(((x.S == 1) & (x.M == 1)).sum()),
            'shock_kg_M0': {'est': float(r.params['S']), 'lo': float(ci.loc['S', 0]), 'hi': float(ci.loc['S', 1])},
            'interaction_kg': {'est': float(r.params['S:M']), 'lo': float(ci.loc['S:M', 0]), 'hi': float(ci.loc['S:M', 1]),
                               'p': float(r.pvalues['S:M']), 'se': float(r.bse['S:M'])}}


def main():
    D = A.load_all(['HRS', 'SHARE', 'KLoSA'])
    D['HRS'] = hrs_grip(D['HRS'])
    rows = []
    for c, d in D.items():
        for s in ['S_hosp4' if c == 'HRS' else 'S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx']:
            if s not in d:
                continue
            for m in ['frail_fi', 'slow_gait']:
                if m in d:
                    r = model(d, c, s, m)
                    if r: rows.append(r)
    pooled = {}
    for m in ['frail_fi', 'slow_gait']:
        rr = [r for r in rows if r['modifier'] == m]
        if len(rr) >= 2:
            p = A.pool([r['interaction_kg']['est'] for r in rr], [r['interaction_kg']['se'] for r in rr], [r['cohort'] for r in rr])
            pooled[m] = {'k': p['k'], 'kg': p['RE_coef'], 'lo': p['RE_coef'] - 1.96 * p['RE_se'], 'hi': p['RE_coef'] + 1.96 * p['RE_se'], 'I2_pct': p['I2_pct']}
    res = {'cells': rows, 'pooled_interaction_kg': pooled}
    (A.OUT / 'grip_change.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for k, v in r['pooled_interaction_kg'].items():
        print('POOL', k, 'k=%d %.3f kg (%.3f, %.3f)' % (v['k'], v['kg'], v['lo'], v['hi']))
