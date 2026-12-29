"""Step 21. Uncertainty in the difference between observed and expected additive interactions.

For each main cell (four capacity measures x six events, new ADL difficulty), the observed standardised additive
interaction comes from the logistic model with the product term, and the expected value from the main-effects model,
in which the event odds ratio is common to both capacity groups (analysis_core.cell). Both models are fitted to the
same person-waves, so the variance of their difference is obtained from the influence functions of the two models,
subtracted and summed within participant: the cross-model form of the person-clustered sandwich variance used in
step 14. Covariances between cells of the same cohort are obtained in the same way, so pooled differences allow for
the correlation between cells that share participants; cohorts are independent. The main variance treats the
covariate distribution over which risks are standardised as fixed, as analysis_core.ai_se does; a second variance
adds the sampling variability of that average.

Pooled differences keep the random-effects weights of the observed additive interaction, the weights used when the
pooled observed and expected values are compared, with a DerSimonian-Laird between-cell variance estimated for the
difference. Robust variance estimation with cohorts as clusters (CR2) is given for comparison, and the difference is
also pooled with its own weights. Cohort groups: all six, HRS and CHARLS, the four other cohorts, those four without
SHARE, the six without SHARE, and each cohort.

A person-level paired bootstrap within cohort (all waves of a resampled participant kept, both models refitted to the
same replicate) checks the influence-function standard errors in selected cells.

Inputs : analytic frames; tables/interaction_cells.csv (released or rerun) for the cell list and reproduction checks.
Outputs: observed_expected.json, tables/observed_expected_cells.csv, tables/observed_expected_pooled.csv in the
         results directory (aggregate statistics only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import analysis_core as A
from s10_shield_quantification import _subset

Z = 1.959963984540054
STEP = 1e-5                      # forward-difference step, as in analysis_core.ai_se
EVENTS = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj']
Q = ['obs', 'exp', 'diff', 'diff_full']
GROUPS = {'six cohorts': None,
          'HRS and CHARLS': {'HRS', 'CHARLS'},
          'four other cohorts': {'ELSA', 'SHARE', 'KLoSA', 'MHAS'},
          'four other cohorts without SHARE': {'ELSA', 'KLoSA', 'MHAS'},
          'six cohorts without SHARE': {'HRS', 'CHARLS', 'ELSA', 'KLoSA', 'MHAS'}}
BOOT_CELLS = [('HRS', 'low_grip', 'S_hosp'), ('CHARLS', 'low_grip', 'S_hosp'),
              ('ELSA', 'low_grip', 'S_newdx'), ('SHARE', 'low_grip', 'S_hosp')]
SEED = 20261214


# ---------------------------------------------------------------- influence functions (as in step 14)
def influence(res, X, pid):
    hinv = np.linalg.inv(res.model.hessian(res.params))
    inf = -np.dot(res.model.score_obs(res.params), hinv)
    g, n, k = len(np.unique(pid)), X.shape[0], X.shape[1]
    return inf, g / (g - 1) * (n - 1) / (n - k)


def by_person(v, pid):
    return pd.Series(v, index=pid).groupby(level=0, sort=True).sum()


def cr2(b, w, cohorts):
    """CR2 robust variance with cohorts as clusters for the weighted mean of b (as in step 14)."""
    b, w, cl = np.asarray(b, float), np.asarray(w, float), np.asarray(cohorts)
    ids = list(dict.fromkeys(cl.tolist()))
    if len(ids) < 2:
        return None, None, None
    S = w.sum(); est = np.dot(w, b) / S
    g = np.array([np.dot(w[cl == c], b[cl == c] - est) for c in ids]); W = np.array([w[cl == c].sum() for c in ids]); p = W / S
    V = np.sum(g ** 2 / (1 - p)) / S ** 2
    CO = np.dot(np.diag(1 / (S ** 2 * (1 - p))), np.diag(W) - np.outer(W, W) / S)
    df = float(np.trace(CO) ** 2 / np.trace(np.dot(CO, CO)))
    return float(np.sqrt(V)), df, float(stats.t.ppf(0.975, df))


# ---------------------------------------------------------------- standardised additive interaction
def designs(X):
    """Design matrices with capacity and event set to each combination (as in analysis_core.std_risks)."""
    out = {}
    for m in (0, 1):
        for s in (0, 1):
            Zm = X.copy(); Zm['M'] = m; Zm['S'] = s
            if 'M:S' in Zm.columns:
                Zm['M:S'] = m * s
            out[(m, s)] = Zm.values
    return out


def ai_rows(b, mats, fam):
    p = {k: fam.link.inverse(v @ b) for k, v in mats.items()}
    return p[(1, 1)] - p[(1, 0)] - p[(0, 1)] + p[(0, 0)]


def model_terms(res, X, fam, pid):
    mats = designs(X); b = res.params.values
    a = ai_rows(b, mats, fam); est = float(a.mean())
    grad = np.empty(len(b))
    for j in range(len(b)):
        bb = b.copy(); bb[j] += STEP
        grad[j] = (float(ai_rows(bb, mats, fam).mean()) - est) / STEP
    inf, c = influence(res, X, pid)
    return {'est': est, 'model': inf @ grad, 'avg': (a - est) / len(a), 'c': c,
            'se_reported_form': float(np.sqrt(grad @ res.cov_params().values @ grad))}


def cell_terms(x):
    r1, X1, f1 = A.fit('y ~ M*S + ' + A.COV, x, 'logit')
    r0, X0, f0 = A.fit('y ~ M + S + ' + A.COV, x, 'logit')
    if not X1.index.equals(X0.index):
        raise RuntimeError('the two models use different person-waves')
    pid = x.loc[X1.index, 'pid'].astype(str).values
    o = model_terms(r1, X1, f1, pid); e = model_terms(r0, X0, f0, pid)
    s = {'obs': by_person(o['model'], pid), 'exp': by_person(e['model'], pid),
         'diff': by_person(o['model'] - e['model'], pid),
         'diff_full': by_person(o['model'] - e['model'] + o['avg'] - e['avg'], pid)}
    c = o['c']
    se = {q: float(np.sqrt(c * np.sum(v.values ** 2))) for q, v in s.items()}
    so, se_ = s['obs'].values, s['exp'].values
    r_oe = float(np.sum(so * se_) / np.sqrt(np.sum(so ** 2) * np.sum(se_ ** 2)))
    return {'n': int(len(X1)), 'persons': int(len(s['obs'])), 'obs': o['est'], 'exp': e['est'], 'se': se,
            'se_obs_reported_form': o['se_reported_form'], 'r_obs_exp': r_oe, 'sums': s}


def correlations(sums):
    out = {}
    for q in Q:
        D = pd.concat([s[q] for s in sums], axis=1).fillna(0.0).values
        S = D.T @ D; dg = np.sqrt(np.diag(S))
        out[q] = S / np.outer(dg, dg)
    return out


# ---------------------------------------------------------------- bootstrap check
def bootstrap(x, B, rng):
    r1, X1, f1 = A.fit('y ~ M*S + ' + A.COV, x, 'logit')
    r0, X0, f0 = A.fit('y ~ M + S + ' + A.COV, x, 'logit')
    y = np.asarray(r1.model.endog)
    codes, uniq = pd.factorize(x.loc[X1.index, 'pid'].astype(str).values)
    order = np.argsort(codes, kind='stable')
    starts = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    rows_of = [order[starts[i]:starts[i + 1]] for i in range(len(uniq))]
    m1, m0, X1v, X0v = designs(X1), designs(X0), X1.values, X0.values
    draws, failed = [], 0
    for _ in range(B):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), len(uniq))])
        try:
            b1 = sm.GLM(y[idx], X1v[idx], family=f1).fit(start_params=r1.params.values).params
            b0 = sm.GLM(y[idx], X0v[idx], family=f0).fit(start_params=r0.params.values).params
        except Exception:  # noqa: BLE001
            failed += 1; continue
        o = float(ai_rows(b1, {k: v[idx] for k, v in m1.items()}, f1).mean())
        e = float(ai_rows(b0, {k: v[idx] for k, v in m0.items()}, f0).mean())
        draws.append((o, e))
    a = np.array(draws); d = a[:, 0] - a[:, 1]
    return {'B': len(draws), 'failed': failed, 'sd_obs': float(a[:, 0].std(ddof=1)), 'sd_exp': float(a[:, 1].std(ddof=1)),
            'sd_diff': float(d.std(ddof=1)), 'diff_pct_2.5': float(np.percentile(d, 2.5)), 'diff_pct_97.5': float(np.percentile(d, 97.5)),
            'corr_obs_exp': float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])}


# ---------------------------------------------------------------- pooling
def tau2(b, se):
    return A.pool(b, se, ['x'] * len(b))['tau2'] if len(b) > 1 else 0.0


def wvar(w, R, se, t2):
    om = R * np.outer(se, se) + t2 * np.eye(len(w))
    return float(w @ om @ w) / float(w.sum()) ** 2


def pool_group(ii, C, FULL):
    ii = np.asarray(ii)
    o, e, so = C['obs'][ii], C['exp'][ii], C['se_obs'][ii]
    d, sd, sf, coh = o - e, C['se_diff'][ii], C['se_diff_full'][ii], C['cohort'][ii]
    sub = lambda q: FULL[q][np.ix_(ii, ii)]
    k = len(ii)
    t_o = tau2(o, so); w = 1 / (so ** 2 + t_o); W = w.sum()
    est_o, est_e = float(w @ o / W), float(w @ e / W); est_d = est_o - est_e
    se_o_dep = np.sqrt(wvar(w, sub('obs'), so, t_o))
    t_d = tau2(d, sd)
    se_d_dep = np.sqrt(wvar(w, sub('diff'), sd, t_d)); se_d_ind = np.sqrt(wvar(w, np.eye(k), sd, t_d))
    t_f = tau2(d, sf); se_f_dep = np.sqrt(wvar(w, sub('diff_full'), sf, t_f))
    se_cr, df_cr, q_cr = cr2(d, w, coh)
    wd = 1 / (sd ** 2 + t_d); est_dd = float(wd @ d / wd.sum()); se_dd = np.sqrt(wvar(wd, sub('diff'), sd, t_d))
    out = {'k_cells': k, 'n_cohorts': len(set(coh)),
           'observed_pp': 100 * est_o, 'observed_ci_low': 100 * (est_o - Z * se_o_dep), 'observed_ci_high': 100 * (est_o + Z * se_o_dep),
           'expected_pp': 100 * est_e, 'difference_pp': 100 * est_d,
           'diff_ci_low': 100 * (est_d - Z * se_d_dep), 'diff_ci_high': 100 * (est_d + Z * se_d_dep),
           'diff_ci_low_independent': 100 * (est_d - Z * se_d_ind), 'diff_ci_high_independent': 100 * (est_d + Z * se_d_ind),
           'diff_ci_low_covariate_averaging': 100 * (est_d - Z * se_f_dep), 'diff_ci_high_covariate_averaging': 100 * (est_d + Z * se_f_dep),
           'diff_ci_low_cr2': None if se_cr is None else 100 * (est_d - q_cr * se_cr),
           'diff_ci_high_cr2': None if se_cr is None else 100 * (est_d + q_cr * se_cr), 'df_cr2': df_cr,
           'tau2_observed': t_o, 'tau2_difference': t_d,
           'difference_own_weights_pp': 100 * est_dd, 'own_weights_ci_low': 100 * (est_dd - Z * se_dd),
           'own_weights_ci_high': 100 * (est_dd + Z * se_dd)}
    share = pd.Series(w / W).groupby(coh).sum()
    out['observed_weight_by_cohort_pct'] = '; '.join(f'{c} {100 * v:.1f}' for c, v in share.items())
    if k >= 4:
        m = sm.WLS(o, sm.add_constant(e), weights=1 / so ** 2).fit(); ci = np.asarray(m.conf_int())
        out.update({'calibration_slope': float(m.params[1]), 'calibration_slope_ci_low': float(ci[1][0]),
                    'calibration_slope_ci_high': float(ci[1][1])})
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', default=str(A.OUT / 'tables' / 'interaction_cells.csv'))
    ap.add_argument('--bootstrap', type=int, default=0)
    args = ap.parse_args()
    ref = pd.read_csv(args.cells)
    ref = ref[(ref.outcome == 'adl_next') & ref.capacity_measure.isin(A.CAPACITY) & ref.event.isin(EVENTS)].reset_index(drop=True)
    data = A.load_all()
    rows, R, xs = [], {}, {}
    for c in A.COHORTS:
        rc = ref[ref.cohort == c]
        if rc.empty:
            continue
        sums = []
        for _, r in rc.iterrows():
            x = _subset(data[c], r.capacity_measure, r.event)
            t = cell_terms(x)
            if (c, r.capacity_measure, r.event) in BOOT_CELLS:
                xs[(c, r.capacity_measure, r.event)] = x
            sums.append(t['sums'])
            rows.append({'cohort': c, 'capacity_measure': r.capacity_measure, 'event': r.event,
                         'n_person_waves': t['n'], 'n_persons': t['persons'],
                         'AI_observed': t['obs'], 'AI_expected': t['exp'], 'difference': t['obs'] - t['exp'],
                         'se_observed': t['se']['obs'], 'se_expected': t['se']['exp'], 'se_difference': t['se']['diff'],
                         'se_difference_covariate_averaging': t['se']['diff_full'], 'corr_observed_expected': t['r_obs_exp'],
                         'diff_ci_low': t['obs'] - t['exp'] - Z * t['se']['diff'], 'diff_ci_high': t['obs'] - t['exp'] + Z * t['se']['diff'],
                         'check_obs': t['obs'] - r.AI_observed, 'check_exp': t['exp'] - r.AI_predicted_distance,
                         'check_se_ratio': t['se']['obs'] / r.AI_observed_se, 'check_n': t['n'] - r.n_person_waves})
            print(f"{c} {r.capacity_measure} {r.event} diff {100 * (t['obs'] - t['exp']):.2f} "
                  f"se {100 * t['se']['diff']:.2f} se_ratio {t['se']['obs'] / r.AI_observed_se:.4f}", flush=True)
        R[c] = correlations(sums)
    cells = pd.DataFrame(rows)
    n = len(cells); FULL = {q: np.zeros((n, n)) for q in Q}; pos = 0
    for c in cells.cohort.unique():
        m = len(R[c]['obs'])
        for q in Q:
            FULL[q][pos:pos + m, pos:pos + m] = R[c][q]
        pos += m
    C = {'obs': cells.AI_observed.values, 'exp': cells.AI_expected.values, 'se_obs': cells.se_observed.values,
         'se_diff': cells.se_difference.values, 'se_diff_full': cells.se_difference_covariate_averaging.values,
         'cohort': cells.cohort.values}
    groups = dict(GROUPS); groups.update({c: {c} for c in cells.cohort.unique()})
    pooled = []
    for g, sel in groups.items():
        ii = [i for i, c in enumerate(C['cohort']) if sel is None or c in sel]
        if len(ii) >= 2:
            pooled.append({'group': g, **pool_group(ii, C, FULL)})
    pooled = pd.DataFrame(pooled)
    checks = {'max_abs_obs': float(cells.check_obs.abs().max()), 'max_abs_exp': float(cells.check_exp.abs().max()),
              'se_ratio_min': float(cells.check_se_ratio.min()), 'se_ratio_max': float(cells.check_se_ratio.max()),
              'max_abs_n': int(cells.check_n.abs().max())}
    boot = {}
    if args.bootstrap:
        rng = np.random.default_rng(SEED)
        for key, x in xs.items():
            b = bootstrap(x, args.bootstrap, rng)
            row = cells[(cells.cohort == key[0]) & (cells.capacity_measure == key[1]) & (cells.event == key[2])].iloc[0]
            b.update({'if_se_obs': float(row.se_observed), 'if_se_exp': float(row.se_expected), 'if_se_diff': float(row.se_difference),
                      'if_se_diff_covariate_averaging': float(row.se_difference_covariate_averaging)})
            boot['|'.join(key)] = b
            print('bootstrap', key, json.dumps({k: round(v, 5) for k, v in b.items()}), flush=True)
    T = A.OUT / 'tables'; T.mkdir(parents=True, exist_ok=True)
    cells.to_csv(T / 'observed_expected_cells.csv', index=False)
    pooled.to_csv(T / 'observed_expected_pooled.csv', index=False)
    res = {'method': __doc__.split('Inputs')[0].strip(), 'checks': checks, 'bootstrap_seed': SEED, 'bootstrap': boot,
           'pooled': pooled.to_dict(orient='records'),
           'correlation_matrices': {c: {'cells': [f'{a}|{b}' for a, b in cells.loc[cells.cohort == c, ['capacity_measure', 'event']].values],
                                        **{q: np.round(R[c][q], 6).tolist() for q in Q}} for c in R}}
    # Non-estimable small-cluster limits are missing, encoded as JSON null.
    clean = json.loads(json.dumps(res,default=float),parse_constant=lambda _: None)
    (A.OUT / 'observed_expected.json').write_text(json.dumps(clean, indent=1, allow_nan=False))
    print('CHECKS', json.dumps(checks))
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(pooled[['group', 'k_cells', 'observed_pp', 'observed_ci_low', 'observed_ci_high', 'expected_pp', 'difference_pp',
                      'diff_ci_low', 'diff_ci_high', 'diff_ci_low_cr2', 'diff_ci_high_cr2', 'calibration_slope',
                      'calibration_slope_ci_low', 'calibration_slope_ci_high']].round(3).to_string(index=False))
    print('done')


if __name__ == '__main__':
    main()
