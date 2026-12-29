"""Paired scenario estimates for all seven groups in Supplementary Table 8 (legacy S7).
Local restricted-data use only; writes aggregate estimates and covariance matrices.
usage: s7_paired_all_rows.py CACHE TABLES MODELS_DIR OUT_DIR
  weights = DL weights of the observed additive interaction (same weights for every prediction)
  variance = w'(V + tau^2 I)w, V from participant-level influence functions summed within cohort,
             tau^2 = DL moment estimate of the quantity being pooled (observed or paired gap)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evidence' / 'Models'))
from audit_models import design, fit, calc, sub
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
Z = 1.959963984540054
cache, tables, models, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
frames = pd.read_pickle(cache / 'analytic_cohorts.pkl')
v = pd.read_csv(tables / 'shield_cells.csv').reset_index(drop=True)
assert len(v) == 107

def one(x):
    X = design(x, 'original'); y = x.adl_next.to_numpy(float); n = len(x)
    codes, ppl = pd.factorize(x.pid); g = len(ppl)
    b, r, H, _, _ = fit(X, y); npar = X.shape[1]
    fac = np.sqrt(g / (g - 1) * (n - 1) / (n - npar - 1))
    Z0 = X.copy(); Z0[:, 1:3] = 0; eta = Z0 @ b
    def delta(k):
        p = expit(eta + b[1] + b[2] * k); w = p * (1 - p)
        grad = Z0.T @ w / n; grad[1:3] = [w.mean(), w.mean() * k]
        return p.mean(), grad, b[2] * w.mean()
    p0, g0, _ = delta(1); a, u = calc(x, 'original')
    def F(k, with_u):
        if not with_u:
            return a['diff'] + p0 - expit(eta + b[1] + b[2] * k).mean()
        p, grad, d = delta(k)
        # influence function of (obs - exp(k)): IF(obs-exp) minus the change in the prediction
        du = np.bincount(codes, r * (X @ (H @ (grad - g0))), minlength=g) * fac
        return a['diff'] + p0 - p, d, u['diff'] - du
    return F, a, u

def tau(y, se):
    w = se ** -2
    return max(0., (w @ ((y - np.average(y, weights=w)) ** 2) - len(w) + 1) / (w.sum() - w @ w / w.sum()))

funcs = []; obsif = []
for j, r in enumerate(v.itertuples()):
    x = sub(frames[r.cohort], r.capacity_measure, r.event)
    assert len(x) == r.n_person_waves
    F, a, u = one(x); funcs.append(F); obsif.append(u['obs'])
    if j % 10 == 0: print('fitted', j, flush=True)

def cov_from(parts, groups):
    S = np.zeros((len(parts), len(parts)))
    for _, ii in groups.items():
        U = pd.concat([parts[i] for i in ii], axis=1).fillna(0.).to_numpy(); S[np.ix_(ii, ii)] = U.T @ U
    return S

ov = pd.read_csv(models / 'original_cells.csv').reset_index(drop=True)
V0 = np.load(models / 'original_cov.npz')
pos = {k: i for i, k in enumerate(map(tuple, ov[['cohort', 'marker', 'event']].to_numpy()))}
groups = {'low_grip': v.capacity_measure == 'low_grip', 'slow_gait': v.capacity_measure == 'slow_gait',
          'semi_fail': v.capacity_measure == 'semi_fail', 'chair_slow': v.capacity_measure == 'chair_slow',
          'capacity': ~v.capacity_measure.isin(['frail_fi', 'FT_lt30', 'C10']),
          'masked_balance': v.capacity_measure.isin(['FT_lt30', 'C10']),
          'frailty_index': v.capacity_measure == 'frail_fi'}
rows = []; detail = []; cov = {}; curves = []; local_grid = []
for name, mask in groups.items():
    ids = np.where(mask)[0]; g = v.loc[ids].reset_index(drop=True)
    keys = list(map(tuple, g[['cohort', 'capacity_measure', 'event']].to_numpy()))
    y = g.AI_observed.to_numpy()
    if all(k in pos for k in keys):
        gi = [pos[k] for k in keys]; Sobs = V0['obs'][np.ix_(gi, gi)]
        # the archived table stores rounded values (max difference 4e-10); use the full-precision file
        y = ov.loc[gi, 'obs'].to_numpy()
        assert np.abs(y - g.AI_observed.to_numpy()).max() < 1e-9
    else:
        Sobs = cov_from([obsif[i] for i in ids], g.groupby('cohort').groups)
    cov[name + "__observed"] = Sobs
    t0 = tau(y, np.sqrt(np.diag(Sobs))); w = 1 / (np.diag(Sobs) + t0); w /= w.sum()
    obs = w @ y; ho = Z * np.sqrt(w @ Sobs @ w + t0 * (w @ w))
    def eq(k): return w @ np.array([funcs[i](k, False) for i in ids])
    root = brentq(eq, 0, 2.5)
    # Numerical check of the root and local derivative on a 0.005 grid.
    for probe in np.round(round(root*200)/200 + .005*np.arange(-2,3), 3):
        local_grid.append(dict(row=name, k=probe, pooled_gap_pp=100*eq(probe)))
    assert np.all(np.diff([eq(k) for k in np.arange(0, 2.51, .25)]) < 0)
    for k in (1., 1.25, 1.5, 2., root):
        vals = [funcs[i](k, True) for i in ids]
        q = np.array([z[0] for z in vals]); d = np.array([z[1] for z in vals])
        S = cov_from([z[2] for z in vals], g.groupby('cohort').groups)
        e = w @ q; tg = tau(q, np.sqrt(np.diag(S))); h = Z * np.sqrt(w @ S @ w + tg * (w @ w)); der = w @ d
        rows.append(dict(row=name, cells=len(ids), cohorts=g.cohort.nunique(),
                         type='implied' if k == root else 'fixed', k=k,
                         observed_pp=100 * obs, observed_lo=100 * (obs - ho), observed_hi=100 * (obs + ho),
                         expected_pp=100 * (obs - e), gap_pp=100 * e, gap_lo=100 * (e - h), gap_hi=100 * (e + h),
                         k_lo=k - h / der if k == root else None, k_hi=k + h / der if k == root else None))
        cov[f'{name}__{k}'] = S
        for j, r in enumerate(g.itertuples()):
            curves.append(dict(row=name, cohort=r.cohort, marker=r.capacity_measure,
                               event=r.event, type='implied' if k == root else 'fixed', k=k,
                               observed_pp=100*y[j], expected_pp=100*(y[j]-q[j]),
                               gap_pp=100*q[j], derivative_pp=100*d[j]))
        if k == 1.:
            for j, r in enumerate(g.itertuples()):
                detail.append([name, r.cohort, r.capacity_measure, r.event, 100 * y[j], 100 * (y[j] - q[j]), 100 * q[j], np.sqrt(S[j, j]) * 100])
    print('finished', name, flush=True)
res = pd.DataFrame(rows); res.to_csv(out / 's7_all_rows.csv', index=False)
pd.DataFrame(detail, columns=['row', 'cohort', 'marker', 'event', 'observed_pp', 'expected_pp', 'gap_pp', 'gap_se_pp']).to_csv(out / 's7_cells_k1.csv', index=False)
pd.DataFrame(local_grid).to_csv(out / 's7_local_grid.csv', index=False)
pd.DataFrame(curves).to_csv(out / 's7_curves.csv', index=False)
np.savez_compressed(out / 's7_gap_cov.npz', **cov)
pd.set_option('display.width', 250)
print(res.round(3).to_string(index=False))
