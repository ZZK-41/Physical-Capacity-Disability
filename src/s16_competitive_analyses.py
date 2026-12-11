"""Step 16. Analyses added to test cohort differences, multilevel synthesis, and clinical risk stratification.

Inputs : cache/analytic_cohorts.pkl (s04); results/tables/interaction_cells.csv (s13)
Outputs: results/competitive_analyses.json; results/tables/review_S22_cohort_decomposition.csv,
         review_S23_multilevel.csv, review_S24_clinical_value.csv (appendix tables S13-S14). Aggregate estimates only.

Usage  : python s16_competitive_analyses.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, t as tdist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_core as A  # noqa: E402

CAP = ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow']
COMMON = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer']
EV6 = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj']
COV_CLIN = ('cr(age, df=4) + female + educ + wave + bmi_i + bmi_m + conde_i + smoken_i + smoken_m + dep_z + dep_m'
            ' + recall_z + recall_m')
TDIR = A.OUT / 'tables'


def dec(x, n=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'not estimable'
    return f'{x:.{n}f}'.replace('-', '−').replace('.', '·')


def ratio_txt(e, lo, hi):
    return f'{dec(e)} ({dec(lo)}–{dec(hi)})' if lo is not None else dec(e)


def pool(df):
    if len(df) < 2:
        return None
    p = A.pool(df.logR.values, df.se.values, df.cohort.tolist())
    return {'k': p['k'], 'R': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'I2': p['I2_pct'],
            'logR': p['RE_coef'], 'se': p['RE_se']}


def zdiff(a, b):
    if not a or not b:
        return None
    z = (a['logR'] - b['logR']) / np.sqrt(a['se'] ** 2 + b['se'] ** 2)
    return {'diff': float(a['logR'] - b['logR']), 'z': float(z), 'p': float(2 * norm.sf(abs(z)))}


def fit_two_level(df):
    y, se = df.logR.values, df.se.values
    ci, ei = pd.factorize(df.cohort)[0], pd.factorize(df.event)[0]
    n = len(y)

    def negll(par):
        mu, lu, lv = par
        tu2, tv2 = np.exp(lu), np.exp(lv)
        V = np.diag(se ** 2) + tu2 * (ci[:, None] == ci[None, :]) + tv2 * (ei[:, None] == ei[None, :])
        sign, logdet = np.linalg.slogdet(V)
        if sign <= 0:
            return 1e10
        Vi = np.linalg.inv(V)
        one = np.ones(n)
        mh = (one @ Vi @ y) / (one @ Vi @ one)
        r = y - mh
        return 0.5 * (logdet + r @ Vi @ r)

    best = None
    for x0 in [(0., np.log(.01), np.log(.01)), (0., np.log(.1), np.log(.01)), (0., np.log(.01), np.log(.1))]:
        r = minimize(negll, x0, method='Nelder-Mead', options={'maxiter': 10000, 'xatol': 1e-9, 'fatol': 1e-11})
        if best is None or r.fun < best.fun:
            best = r
    _, lu, lv = best.x
    tu2, tv2 = np.exp(lu), np.exp(lv)
    V = np.diag(se ** 2) + tu2 * (ci[:, None] == ci[None, :]) + tv2 * (ei[:, None] == ei[None, :])
    Vi = np.linalg.inv(V)
    one = np.ones(n)
    # The likelihood is profiled over the mean (see negll); the estimate of mu is therefore the
    # generalised least-squares mean at the optimised variance components, not the unconstrained
    # first element of the optimiser's parameter vector.
    mu = float((one @ Vi @ y) / (one @ Vi @ one))
    mse = float(np.sqrt(1 / (one @ Vi @ one)))
    return {'mu': mu, 'R': float(np.exp(mu)), 'lo': float(np.exp(mu - 1.96 * mse)),
            'hi': float(np.exp(mu + 1.96 * mse)), 'se': mse, 'tau2_cohort': float(tu2),
            'tau2_event': float(tv2), 'k': int(n), 'converged': bool(best.success)}


def prediction_interval(coh, drop=()):
    """DerSimonian-Laird random-effects mean and prediction interval across cohort-level estimates.

    The prediction interval is mu +/- t(k-1) * sqrt(tau2 + se(mu)^2), where tau2 is the DL moment
    estimate and se(mu) is the DL random-effects standard error. It describes the range expected for
    the true effect in a new cohort drawn from the same distribution of cohorts.
    """
    xs = [v for c, v in coh.items() if c not in drop]
    k = len(xs)
    b = np.array([v['logR'] for v in xs], dtype=float)
    se = np.array([v['se'] for v in xs], dtype=float)
    w = 1 / se ** 2
    fe = float((w * b).sum() / w.sum())
    Q = float((w * (b - fe) ** 2).sum())
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (se ** 2 + tau2)
    mu = float((wr * b).sum() / wr.sum())
    se_m = float(np.sqrt(1 / wr.sum()))
    crit = tdist.ppf(0.975, k - 1)
    return {'k': k, 'R': float(np.exp(mu)), 'lo': float(np.exp(mu - crit * np.sqrt(tau2 + se_m ** 2))),
            'hi': float(np.exp(mu + crit * np.sqrt(tau2 + se_m ** 2))), 'tau2': float(tau2), 'Q': Q}


def dse(f, b, V, h=1e-5):
    base = f(b)
    g = np.zeros(len(b))
    for j in range(len(b)):
        bb = b.copy()
        bb[j] += h
        g[j] = (f(bb) - base) / h
    return float(np.sqrt(max(g @ V @ g, 0.0)))


def qr_keep(X):
    _, r = np.linalg.qr(X.values)
    dg = np.abs(np.diag(r))
    return [c for c, dd in zip(X.columns, dg) if dd > 1e-8 * dg.max()]


def clinical(data, out_rows):
    out = {}
    for coh in ['HRS', 'CHARLS', 'SHARE', 'MHAS']:
        d = data.get(coh)
        if d is None or 'S_hosp' not in d:
            continue
        x = d.dropna(subset=['S_hosp', 'adl_next', 'grip', 'age', 'female', 'educ', 'wave', 'pid']).copy()
        x = x[x.educ >= 0]
        if len(x) < 500:
            continue
        mu, sd = float(x.grip.mean()), float(x.grip.std())
        x['g'] = (x.grip - mu) / sd
        x['y'] = x['adl_next']
        x['S'] = x['S_hosp'].astype(int)
        y, Xf = patsy.dmatrices('y ~ S*g + ' + COV_CLIN, x, return_type='dataframe', NA_action='drop')
        keep = qr_keep(Xf)
        X = Xf[keep]
        di = Xf.design_info
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type='cluster', cov_kwds={'groups': x.loc[X.index, 'pid']})
        b, V = res.params.values, res.cov_params().values
        pers = np.percentile(x.g, [10, 25, 50, 75, 90])
        qlo = float(x.loc[x.g <= np.percentile(x.g, 20), 'g'].mean())
        qhi = float(x.loc[x.g >= np.percentile(x.g, 80), 'g'].mean())
        grid = list(pers) + [float(x.g.mean()), qlo, qhi]
        Xg = {}
        for s in (0, 1):
            for g in grid:
                nd = x.copy()
                nd['S'] = s
                nd['g'] = g
                Xg[(s, g)] = patsy.build_design_matrices([di], nd, return_type='dataframe')[0][keep].values

        def risk(s, g, bb):
            Xm = Xg[(s, g)]
            p = expit(Xm @ bb)
            return float(p.mean()), (Xm * (p * (1 - p))[:, None]).mean(axis=0)

        def ard(g):
            r1, g1 = risk(1, g, b)
            r0, g0 = risk(0, g, b)
            dv = float((g1 - g0) @ V @ (g1 - g0))
            return r1 - r0, float(np.sqrt(max(dv, 0.0)))

        def rr(g):
            r1, g1 = risk(1, g, b)
            r0, g0 = risk(0, g, b)
            lg = g1 / r1 - g0 / r0
            dv = float(lg @ V @ lg)
            return r1 / r0, float(np.sqrt(max(dv, 0.0)))

        tab = {(s, g): risk(s, g, b)[0] for s in (0, 1) for g in grid}
        ard_t = {g: ard(g) for g in grid}
        rr_t = {g: rr(g) for g in grid}
        rr_lo, rr_lo_se = rr(qlo)
        # AUC
        ev = x[x.S == 1].copy()
        base = ['cr(age, df=4)', 'female', 'educ', 'wave', 'bmi_i', 'bmi_m', 'conde_i', 'smoken_i', 'smoken_m',
                'dep_z', 'dep_m', 'recall_z', 'recall_m']

        def cv_auc(feats):
            aucs = []
            for tr, te in GroupKFold(n_splits=5).split(ev, groups=ev.pid):
                f = 'y ~ ' + ' + '.join(feats)
                ytr, Xtr_full = patsy.dmatrices(f, ev.iloc[tr], return_type='dataframe', NA_action='drop')
                keep_tr = qr_keep(Xtr_full)
                Xtr = Xtr_full[keep_tr]
                r = sm.GLM(ytr, Xtr, family=sm.families.Binomial()).fit()
                Xte = patsy.build_design_matrices([Xtr_full.design_info], ev.iloc[te], return_type='dataframe')[0][keep_tr]
                aucs.append(roc_auc_score(ev.iloc[te].y, expit(Xte.values @ r.params.values)))
            return float(np.mean(aucs))

        auc0 = cv_auc(base)
        auc1 = cv_auc(base + ['g'])
        out[coh] = {'n': int(len(x)), 'persons': int(x.pid.nunique()), 'events': int(x.y.sum()),
                    'grip_mean': mu, 'grip_sd': sd, 'grid': [float(g) for g in grid],
                    'risk_no_event': {str(round(g, 3)): tab[(0, g)] for g in grid},
                    'risk_event': {str(round(g, 3)): tab[(1, g)] for g in grid},
                    'ard': {str(round(g, 3)): ard_t[g][0] for g in grid},
                    'ard_se': {str(round(g, 3)): ard_t[g][1] for g in grid},
                    'rr': {str(round(g, 3)): rr_t[g][0] for g in grid},
                    'rr_se': {str(round(g, 3)): rr_t[g][1] for g in grid},
                    'q20_g': qlo, 'q80_g': qhi, 'rr_low_vs_high': rr_lo,
                    'auc_base': auc0, 'auc_grip': auc1}
        print('clinical', coh, out[coh]['n'], out[coh]['events'], flush=True)
    return out


def main():
    cells = pd.read_csv(TDIR / 'interaction_cells.csv')
    cells = cells[cells.capacity_measure.isin(CAP) & cells.event.isin(EV6)].copy()
    cells['logR'] = np.log(cells.ratio_of_odds_ratios)
    cells['se'] = (np.log(cells.ratio_ci_high) - np.log(cells.ratio_ci_low)) / (2 * 1.96)
    data = A.load_all(use_cache=True)
    res = {'cohort_decomposition': {}, 'multilevel': {}, 'clinical': {}}

    # ---- cohort decomposition ----
    for coh in ['HRS', 'CHARLS']:
        d = cells[cells.cohort == coh]
        res['cohort_decomposition'][coh] = {
            'all': pool(d), 'common_events': pool(d[d.event.isin(COMMON)]),
            'low_grip': pool(d[d.capacity_measure == 'low_grip']),
            'low_grip_common': pool(d[(d.capacity_measure == 'low_grip') & d.event.isin(COMMON)])}
    res['cohort_decomposition']['diff'] = {
        k: zdiff(res['cohort_decomposition']['HRS'][k], res['cohort_decomposition']['CHARLS'][k])
        for k in ['all', 'common_events', 'low_grip', 'low_grip_common']}
    # independent validation: the four cohorts not used to generate the hypothesis
    four = cells[cells.cohort.isin(['ELSA', 'SHARE', 'KLoSA', 'MHAS'])]
    res['independent_validation'] = pool(four)
    # age standardised
    w = {'age_lt75': float((data['HRS'].age < 75).mean()), 'age_ge75': float((data['HRS'].age >= 75).mean())}
    res['cohort_decomposition']['age_weights'] = w
    for coh in ['HRS', 'CHARLS']:
        d = data[coh]
        st = {}
        for lab, sub in [('age_lt75', d[d.age < 75]), ('age_ge75', d[d.age >= 75])]:
            rows = []
            for m in CAP:
                if m not in sub or sub[m].notna().sum() < 300:
                    continue
                for s in COMMON:
                    r = A.cell(sub, coh, 'adl_next', m, s)
                    if r and 'ratio' in r.get('logit', {}):
                        rows.append(r)
            p = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [coh] * len(rows))
            st[lab] = {'logR': p['RE_coef'], 'se': p['RE_se'], 'R': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'k': p['k']}
        mu = sum(w[k] * st[k]['logR'] for k in w)
        se = np.sqrt(sum(w[k] ** 2 * st[k]['se'] ** 2 for k in w))
        res['cohort_decomposition'][coh]['age_std'] = {'logR': float(mu), 'se': float(se), 'R': float(np.exp(mu)),
                                                       'lo': float(np.exp(mu - 1.96 * se)), 'hi': float(np.exp(mu + 1.96 * se)),
                                                       'strata': st}
    res['cohort_decomposition']['diff']['age_std'] = zdiff(
        res['cohort_decomposition']['HRS']['age_std'], res['cohort_decomposition']['CHARLS']['age_std'])
    # event standardised
    for coh in ['HRS', 'CHARLS']:
        es = {e: pool(cells[(cells.cohort == coh) & (cells.event == e)]) for e in COMMON}
        mu = np.mean([es[e]['logR'] for e in COMMON])
        se = np.sqrt(np.mean([es[e]['se'] ** 2 for e in COMMON]) / len(COMMON))
        res['cohort_decomposition'][coh]['event_std'] = {'logR': float(mu), 'se': float(se), 'R': float(np.exp(mu)),
                                                         'lo': float(np.exp(mu - 1.96 * se)), 'hi': float(np.exp(mu + 1.96 * se)),
                                                         'by_event': es}
    res['cohort_decomposition']['diff']['event_std'] = zdiff(
        res['cohort_decomposition']['HRS']['event_std'], res['cohort_decomposition']['CHARLS']['event_std'])
    # probit interaction coefficients
    for coh in ['HRS', 'CHARLS']:
        d = cells[cells.cohort == coh]
        p = A.pool(d.probit_interaction_coef.values, d.probit_interaction_se.values, d.cohort.tolist())
        res['cohort_decomposition'][coh]['probit_int'] = {'b': p['RE_coef'], 'se': p['RE_se'], 'lo': p['RE_coef'] - 1.96 * p['RE_se'],
                                                          'hi': p['RE_coef'] + 1.96 * p['RE_se'], 'k': p['k']}
    a, b = res['cohort_decomposition']['HRS']['probit_int'], res['cohort_decomposition']['CHARLS']['probit_int']
    res['cohort_decomposition']['diff']['probit_int'] = {'diff': a['b'] - b['b'], 'p': float(2 * norm.sf(abs((a['b'] - b['b']) / np.sqrt(a['se'] ** 2 + b['se'] ** 2))))}

    # ---- multilevel ----
    coh_level = {c: pool(cells[cells.cohort == c]) for c in cells.cohort.unique()}
    res['multilevel']['cohort_estimates'] = coh_level
    res['multilevel']['two_level_all'] = fit_two_level(cells)
    res['multilevel']['two_level_noMHAS'] = fit_two_level(cells[cells.cohort != 'MHAS'])
    res['multilevel']['PI_noMHAS'] = prediction_interval(coh_level, ('MHAS',))
    res['multilevel']['PI_all'] = prediction_interval(coh_level)

    # ---- clinical ----
    res['clinical'] = clinical(data, res['cohort_decomposition'])
    fin = []
    for c, v in res['clinical'].items():
        if c == 'MHAS':
            continue
        k = list(v['ard'])[0]
        fin.append({'cohort': c, 'ard': v['ard'][k], 'ard_se': v['ard_se'][k], 'rr': v['rr'][k], 'rr_se': v['rr_se'][k]})
    w = np.array([1 / f['ard_se'] ** 2 for f in fin])
    a = np.array([f['ard'] for f in fin])
    res['clinical_pooled'] = {'ard': float((w * a).sum() / w.sum()), 'ard_se': float(np.sqrt(1 / w.sum()))}
    lr = np.log([f['rr'] for f in fin])
    # rr_se is already the standard error of log(RR) (delta method on the log scale); dividing by
    # the RR again would shrink it by the point estimate.
    lse = np.array([f['rr_se'] for f in fin])
    wr = 1 / lse ** 2
    res['clinical_pooled']['rr'] = float(np.exp((wr * lr).sum() / wr.sum()))
    res['clinical_pooled']['rr_lo'] = float(np.exp((wr * lr).sum() / wr.sum() - 1.96 * np.sqrt(1 / wr.sum())))
    res['clinical_pooled']['rr_hi'] = float(np.exp((wr * lr).sum() / wr.sum() + 1.96 * np.sqrt(1 / wr.sum())))

    (A.OUT / 'competitive_analyses.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    import competitive_tables as T
    print('tables', T.build(res))
    print(json.dumps({'two_level_noMHAS': res['multilevel']['two_level_noMHAS'], 'PI': res['multilevel']['PI_noMHAS'],
                      'clinical_pooled': res['clinical_pooled']}, indent=1, default=float))
    return res


if __name__ == '__main__':
    main()
