"""Report one country-by-wave cell and pool the separate country-adjusted models.
Aggregate inputs only. usage: country_wave_pool.py MODELS_DIR OUT_DIR
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
Z = 1.959963984540054
m, out = map(Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
v = pd.read_csv(m / 'country_cells.csv').reset_index(drop=True)
c = np.load(m / 'country_cov.npz')
def tau(y, se):
    w = se ** -2
    return max(0., (w @ ((y - np.average(y, weights=w)) ** 2) - (len(y) - 1)) / (w.sum() - w @ w / w.sum()))
def pool(ids):
    g = v.loc[ids]; y = g.log.to_numpy(); S = c['log'][np.ix_(ids, ids)]
    t2 = tau(y, np.sqrt(np.diag(S))); w = 1 / (np.diag(S) + t2); w /= w.sum()
    e = w @ y; h = Z * np.sqrt(w @ S @ w + t2 * (w @ w))
    return dict(cells=len(ids), cohorts=g.cohort.nunique(), ror=np.exp(e), lo=np.exp(e - h), hi=np.exp(e + h),
                indep_lo=np.exp(e - Z * np.sqrt((w * np.diag(S)) @ w + t2 * (w @ w))), indep_hi=np.exp(e + Z * np.sqrt((w * np.diag(S)) @ w + t2 * (w @ w))), tau2=t2)
phys = v[v.marker != 'frail_fi']
print('country-mode cells by cohort/event:'); print(pd.crosstab(v.cohort, v.event).to_string())
cw = pd.read_csv(m / 'share_country_wave.csv')
print('\nSHARE low grip x admission, country x wave: ROR %.3f (%.3f-%.3f); obs %.2f; exp %.2f; diff %.2f (%.2f to %.2f)' % (
    np.exp(cw.log[0]), np.exp(cw.log[0] - Z * cw.log_se[0]), np.exp(cw.log[0] + Z * cw.log_se[0]), 100 * cw.obs[0], 100 * cw.exp[0],
    100 * cw['diff'][0], 100 * (cw['diff'][0] - Z * cw.diff_se[0]), 100 * (cw['diff'][0] + Z * cw.diff_se[0])))
i = v.index[(v.cohort == 'SHARE') & (v.marker == 'low_grip') & (v.event == 'S_hosp')][0]
print('country-mode SHARE low grip x admission cell: ROR %.3f' % np.exp(v.loc[i, 'log']), '| physical cells', len(phys))
p = pool(phys.index.to_numpy()); p2 = pool(phys[phys.cohort != 'SHARE'].index.to_numpy())
print('country mode, six cohorts: %.3f (%.3f-%.3f)' % (p['ror'], p['lo'], p['hi']))
print('country mode, without SHARE: %.3f (%.3f-%.3f), %d cells' % (p2['ror'], p2['lo'], p2['hi'], p2['cells']))
pd.DataFrame([p, p2]).to_csv(out / 'country_pools.csv', index=False)
