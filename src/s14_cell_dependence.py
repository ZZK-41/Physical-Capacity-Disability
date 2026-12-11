"""Step 14. Correlation between the estimates of cells from the same cohort.

Cells from the same cohort share participants: one person contributes to several capacity measures and events. Their
estimates are therefore correlated, whereas the random-effects pooling of steps 4, 9 and 10 treats cells as independent.
For the cells of the four capacity measures and of the frailty index, this step obtains the covariance between the
estimates of two cells of the same cohort from the influence functions of the two cell models, summed within
participant: the cross-model form of the person-clustered sandwich variance, as in seemingly unrelated estimation.
Cohorts are independent samples, so the covariance matrix is block diagonal by cohort.

The pooled estimates keep their random-effects weights w. Their variance is recalculated as w'(V + tau2 I)w / (sum w)^2,
where V is the full covariance matrix of the cell estimates and tau2 the DerSimonian-Laird between-cell variance of the
original pooling. A generalised least-squares pooled estimate with the same matrix V + tau2 I is also given.

Quantities: product-term coefficient of the logistic model (ratio of odds ratios, and the relative latent impact from
pooled coefficients), product-term coefficient of the probit model (relative latent impact), and the standardised
additive interaction (with the implied amplification factor k). Groups: all four capacity measures, each measure, each
event, each cohort, and the frailty index. For comparison, robust variance estimation with cohorts as clusters (CR2
small-sample correction and Satterthwaite degrees of freedom) is also reported.

Inputs : results/main_interaction_cells.json, results/shield_quantification.json, results/descriptives.json, analytic frames.
Outputs: results/cell_dependence.json, results/tables/cell_dependence.csv (aggregate statistics only).
"""
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
import analysis_core as A
from s10_shield_quantification import KGRID, _subset, shield_ai

Z = 1.96
STEP = 1e-5                     # step of the numerical gradient of the additive interaction, as in analysis_core.ai_se
MARKERS = A.CAPACITY + ['frail_fi']
QUANT = ['logit', 'probit', 'AI']


def influence(res, X, pid):
    """Influence function of every parameter for every row, and the small-sample factor of the person-clustered
    covariance (the same matrices statsmodels uses for cov_type='cluster')."""
    hinv = np.linalg.inv(res.model.hessian(res.params))
    inf = -np.dot(res.model.score_obs(res.params), hinv)
    g, n, k = len(np.unique(pid)), X.shape[0], X.shape[1]
    return inf, g / (g - 1) * (n - 1) / (n - k)


def by_person(v, pid):
    return pd.Series(v, index=pid).groupby(level=0, sort=True).sum()


def cell_terms(x):
    """Per-participant sums of the influence functions of the logistic and probit product-term coefficients and of the
    standardised additive interaction; ratio of reproduced to reported standard errors; shield-prediction grid."""
    sums, check = {}, {}
    ri, Xi, fam = A.fit('y ~ M*S + ' + A.COV, x, 'logit')
    pid = x.loc[Xi.index, 'pid'].astype(str).values
    inf, c = influence(ri, Xi, pid)
    j = list(Xi.columns).index('M:S')
    b = ri.params.values
    base = A.std_risks(b, Xi, fam)[1]
    grad = np.zeros(len(b))
    for i in range(len(b)):
        bb = b.copy(); bb[i] += STEP
        grad[i] = (A.std_risks(bb, Xi, fam)[1] - base) / STEP
    sums['logit'] = by_person(inf[:, j], pid)
    sums['AI'] = by_person(np.dot(inf, grad), pid)
    check['logit'] = float(np.sqrt(c * np.sum(sums['logit'].values ** 2)) / ri.bse['M:S'])
    check['AI'] = float(np.sqrt(c * np.sum(sums['AI'].values ** 2)) / np.sqrt(np.dot(grad, np.dot(ri.cov_params().values, grad))))
    rp, Xp, _ = A.fit('y ~ M*S + ' + A.COV, x, 'probit')
    pidp = x.loc[Xp.index, 'pid'].astype(str).values
    infp, cp = influence(rp, Xp, pidp)
    sums['probit'] = by_person(infp[:, list(Xp.columns).index('M:S')], pidp)
    check['probit'] = float(np.sqrt(cp * np.sum(sums['probit'].values ** 2)) / rp.bse['M:S'])
    r0, X0, fam0 = A.fit('y ~ M + S + ' + A.COV, x, 'logit')
    return sums, check, shield_ai(r0, X0, fam0, KGRID)


def correlations(sums):
    """Correlation matrices (cells x cells) of one cohort for each quantity."""
    out = {}
    for q in QUANT:
        D = pd.concat([s[q] for s in sums], axis=1).fillna(0.0).values
        S = np.dot(D.T, D); dg = np.sqrt(np.diag(S))
        out[q] = S / np.outer(dg, dg)
    return out


def cr2(b, w, cohorts):
    """Robust variance estimation with cohorts as clusters for the weighted mean of b with weights w: CR2 small-sample
    correction and Satterthwaite degrees of freedom (intercept-only model). Returns SE, degrees of freedom, t quantile."""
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


def pool_dep(b, se, cohorts, R):
    """DerSimonian-Laird pooled estimate as in analysis_core.pool, with its standard error assuming independent cells and
    allowing for the correlation matrix R; generalised least-squares estimate with the same covariance matrix."""
    b, se = np.asarray(b, float), np.asarray(se, float)
    p = A.pool(b, se, cohorts)
    w = 1 / (se ** 2 + p['tau2'])
    om = R * np.outer(se, se) + p['tau2'] * np.eye(len(b))
    se_dep = float(np.sqrt(np.dot(w, np.dot(om, w))) / w.sum())
    oi = np.linalg.inv(om); one = np.ones(len(b))
    prec = float(np.dot(one, np.dot(oi, one)))
    se_r, df_r, q_r = cr2(b, w, cohorts)
    return {'k_cells': p['k'], 'n_cohorts': len(set(cohorts)), 'est': p['RE_coef'], 'se': p['RE_se'], 'se_dependence': se_dep,
            'tau2': p['tau2'], 'I2_pct': p['I2_pct'], 'gls_est': float(np.dot(one, np.dot(oi, b)) / prec), 'gls_se': float(np.sqrt(1 / prec)),
            'se_cr2': se_r, 'df_cr2': df_r, 'q_cr2': q_r, 'weights': (w / w.sum()).tolist()}


def cr2_ci(p, f):
    """CR2 confidence limits on the reported scale (f transforms the coefficient scale); None if fewer than two cohorts."""
    if p['se_cr2'] is None:
        return {'ci_low_cr2': None, 'ci_high_cr2': None, 'df_cr2': None}
    return {'ci_low_cr2': f(p['est'] - p['q_cr2'] * p['se_cr2']), 'ci_high_cr2': f(p['est'] + p['q_cr2'] * p['se_cr2']), 'df_cr2': p['df_cr2']}


def pair_summary(R, keys, kind):
    """Distribution of the correlations between cells of the same cohort, overall and by what the two cells share."""
    vals = {'all': [], 'same_measure': [], 'same_event': [], 'neither': []}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if keys[i][0] != keys[j][0]:
                continue
            r = float(R[i, j]); vals['all'].append(r)
            t = 'same_measure' if keys[i][1] == keys[j][1] else ('same_event' if keys[i][2] == keys[j][2] else 'neither')
            vals[t].append(r)
    q = lambda v: ({'n_pairs': len(v), 'median': float(np.median(v)), 'q1': float(np.percentile(v, 25)), 'q3': float(np.percentile(v, 75)),
                    'min': float(np.min(v)), 'max': float(np.max(v))} if v else {'n_pairs': 0})
    return {t: q(v) for t, v in vals.items()}


def main():
    main_res = json.loads((A.OUT / 'main_interaction_cells.json').read_text())
    sq = json.loads((A.OUT / 'shield_quantification.json').read_text())
    data = A.load_all()
    cells = [r for r in sq['cells'] if r['marker'] in MARKERS]
    mc = {(r['cohort'], r['marker'], r['shock']): r for r in main_res['cells'] if r['outcome'] == 'adl_next'}
    keys, grids, checks, R = [], {}, {}, {}
    t0 = time.time()
    for c in A.COHORTS:
        cc = [r for r in cells if r['cohort'] == c]
        if not cc:
            continue
        sums = []
        for r in cc:
            key = (c, r['marker'], r['shock'])
            x = _subset(data[c], r['marker'], r['shock'])
            s, chk, grid = cell_terms(x)
            sums.append(s); grids[key] = grid; checks[key] = chk; keys.append(key)
            print(f'{time.time() - t0:6.0f}s', c, r['marker'], r['shock'], 'se reproduced/reported', ' '.join(f'{q} {v:.6f}' for q, v in chk.items()), flush=True)
        R[c] = correlations(sums)
    n = len(keys)
    full = {q: np.zeros((n, n)) for q in QUANT}
    pos = 0
    for c in A.COHORTS:
        if c not in R:
            continue
        m = len(R[c]['logit'])
        for q in QUANT:
            full[q][pos:pos + m, pos:pos + m] = R[c][q]
        pos += m
    idx = {k: i for i, k in enumerate(keys)}
    sqc = {(r['cohort'], r['marker'], r['shock']): r for r in cells}
    est = {'logit': np.array([mc[k]['logit']['int_coef'] for k in keys]), 'logit_se': np.array([mc[k]['logit']['int_se'] for k in keys]),
           'probit': np.array([sqc[k]['probit']['bMS'] for k in keys]), 'probit_se': np.array([sqc[k]['probit']['bMS_se'] for k in keys]),
           'AI': np.array([sqc[k]['AI_obs'] for k in keys]), 'AI_se': np.array([sqc[k]['AI_obs_se'] for k in keys])}
    coh = [k[0] for k in keys]

    def sub(sel, q):
        ii = [idx[k] for k in keys if sel(k)]
        if len(ii) < 2:
            return None, ii
        return pool_dep(est[q][ii], est[q + '_se'][ii], [coh[i] for i in ii], full[q][np.ix_(ii, ii)]), ii

    pooled, corr = {}, {}
    sets = {'capacity': lambda k: k[1] in A.CAPACITY, 'frailty_index': lambda k: k[1] == 'frail_fi'}
    sets.update({m: (lambda k, m=m: k[1] == m) for m in A.CAPACITY})
    sets.update({s: (lambda k, s=s: k[1] in A.CAPACITY and k[2] == s) for s in A.SHOCKS6})
    sets.update({f'cohort_{c}': (lambda k, c=c: k[1] in A.CAPACITY and k[0] == c) for c in A.COHORTS})
    for g, sel in sets.items():
        out = {}
        p, ii = sub(sel, 'logit')
        if p is None:
            continue
        out['ratio_of_odds_ratios'] = {**{a: p[a] for a in ('k_cells', 'n_cohorts', 'I2_pct', 'tau2')}, 'est_scale': 'ratio',
                                       'est': float(np.exp(p['est'])), 'ci_low': float(np.exp(p['est'] - Z * p['se'])), 'ci_high': float(np.exp(p['est'] + Z * p['se'])),
                                       'ci_low_dependence': float(np.exp(p['est'] - Z * p['se_dependence'])), 'ci_high_dependence': float(np.exp(p['est'] + Z * p['se_dependence'])),
                                       'gls_estimate': float(np.exp(p['gls_est'])), 'gls_ci_low': float(np.exp(p['gls_est'] - Z * p['gls_se'])),
                                       'gls_ci_high': float(np.exp(p['gls_est'] + Z * p['gls_se'])), 'coef': p['est'], 'se': p['se'], 'se_dependence': p['se_dependence'],
                                       'median_within_cohort_correlation': pair_summary(full['logit'][np.ix_(ii, ii)], [keys[i] for i in ii], 'logit')['all'].get('median'),
                                       **cr2_ci(p, lambda v: float(np.exp(v)))}
        if g in ('capacity', 'frailty_index'):
            for q, link in [('logit', 'logit'), ('probit', 'probit')]:
                p, ii = sub(sel, q)
                ev = sq[g][f'relative_latent_impact_{link}_from_pooled_coefficients']['event_coef_pooled']
                f = lambda v: float(1 + v / ev)
                out[f'relative_latent_impact_{link}'] = {'k_cells': p['k_cells'], 'n_cohorts': p['n_cohorts'], 'est_scale': 'relative latent impact',
                                                         'est': f(p['est']), 'ci_low': f(p['est'] - Z * p['se']), 'ci_high': f(p['est'] + Z * p['se']),
                                                         'ci_low_dependence': f(p['est'] - Z * p['se_dependence']), 'ci_high_dependence': f(p['est'] + Z * p['se_dependence']),
                                                         'gls_estimate': f(p['gls_est']), 'gls_ci_low': f(p['gls_est'] - Z * p['gls_se']), 'gls_ci_high': f(p['gls_est'] + Z * p['gls_se']),
                                                         'event_coef_pooled': ev, 'coef': p['est'], 'se': p['se'], 'se_dependence': p['se_dependence'],
                                                         'median_within_cohort_correlation': pair_summary(full[q][np.ix_(ii, ii)], [keys[i] for i in ii], q)['all'].get('median'),
                                                         **cr2_ci(p, f)}
            p, ii = sub(sel, 'AI')
            pred = np.dot(np.array(p['weights']), np.array([grids[keys[i]] for i in ii]))
            implied = lambda v: float(np.interp(v, pred, KGRID)) if pred[0] <= v <= pred[-1] else None
            lo, hi = p['est'] - Z * p['se_dependence'], p['est'] + Z * p['se_dependence']
            out['additive_interaction_pp'] = {'k_cells': p['k_cells'], 'n_cohorts': p['n_cohorts'], 'est_scale': 'percentage points',
                                              'est': 100 * p['est'], 'ci_low': 100 * (p['est'] - Z * p['se']), 'ci_high': 100 * (p['est'] + Z * p['se']),
                                              'ci_low_dependence': 100 * lo, 'ci_high_dependence': 100 * hi, 'gls_estimate': 100 * p['gls_est'],
                                              'gls_ci_low': 100 * (p['gls_est'] - Z * p['gls_se']), 'gls_ci_high': 100 * (p['gls_est'] + Z * p['gls_se']),
                                              'predicted_distance_k1': 100 * float(pred[int(np.where(KGRID == 1.0)[0][0])]),
                                              'median_within_cohort_correlation': pair_summary(full['AI'][np.ix_(ii, ii)], [keys[i] for i in ii], 'AI')['all'].get('median'),
                                              **cr2_ci(p, lambda v: float(100 * v))}
            out['implied_k'] = {'k_cells': p['k_cells'], 'n_cohorts': p['n_cohorts'], 'est_scale': 'amplification factor k',
                                'est': implied(p['est']), 'ci_low': implied(p['est'] - Z * p['se']), 'ci_high': implied(p['est'] + Z * p['se']),
                                'ci_low_dependence': implied(lo), 'ci_high_dependence': implied(hi)}
            corr[g] = {q: pair_summary(full[q][np.ix_(ii, ii)], [keys[i] for i in ii], q) for q in QUANT}
        pooled[g] = out
    de = json.loads((A.OUT / 'descriptives.json').read_text())
    pub = {('capacity', 'ratio_of_odds_ratios'): de['pooled_capacity_all']['RE_exp'], ('frailty_index', 'ratio_of_odds_ratios'): de['pooled_by_marker']['frail_fi']['RE_exp']}
    pub.update({(m, 'ratio_of_odds_ratios'): de['pooled_by_marker'][m]['RE_exp'] for m in A.CAPACITY})
    pub.update({(s, 'ratio_of_odds_ratios'): de['pooled_capacity_by_shock'][s]['RE_exp'] for s in A.SHOCKS6})
    pub.update({(f'cohort_{c}', 'ratio_of_odds_ratios'): v['RE_exp'] for c, v in de['pooled_capacity_by_cohort'].items()})
    for g in ('capacity', 'frailty_index'):
        for link in ('logit', 'probit'):
            pub[(g, f'relative_latent_impact_{link}')] = sq[g][f'relative_latent_impact_{link}_from_pooled_coefficients']['R']
        pub[(g, 'additive_interaction_pp')] = sq[g]['additive_interaction_pp']['observed']
        pub[(g, 'implied_k')] = sq[g]['additive_interaction_pp']['implied_k']
        pub[(g, 'predicted_distance_k1')] = sq[g]['additive_interaction_pp']['predicted_distance_k1']
    got = lambda g, a: pooled[g]['additive_interaction_pp']['predicted_distance_k1'] if a == 'predicted_distance_k1' else pooled[g][a]['est']
    dev = {f'{g}|{a}': abs(got(g, a) - v) for (g, a), v in pub.items() if g in pooled and v is not None and got(g, a) is not None}
    res = {'method': 'Covariance of cell estimates within cohort from participant-level sums of influence functions; pooled variance '
                     'w\'(V + tau2 I)w/(sum w)^2 with the original random-effects weights; GLS estimate with V + tau2 I.',
           'cells': [{'cohort': k[0], 'marker': k[1], 'shock': k[2]} for k in keys],
           'se_check_max_abs_deviation': {q: float(max(abs(v[q] - 1) for v in checks.values())) for q in QUANT},
           'published_estimates_check': {'n_compared': len(dev), 'max_abs_difference': float(max(dev.values())), 'largest': max(dev, key=dev.get)},
           'within_cohort_correlation': corr, 'pooled': pooled,
           'correlation_matrices': {c: {'cells': [f'{k[1]}|{k[2]}' for k in keys if k[0] == c], **{q: np.round(R[c][q], 6).tolist() for q in QUANT}} for c in R}}
    (A.OUT / 'cell_dependence.json').write_text(json.dumps(res, indent=1))
    rows = []
    for g, v in pooled.items():
        for an, p in v.items():
            rows.append({'analysis': an, 'group': g, **{c: p.get(c) for c in ['k_cells', 'n_cohorts', 'est', 'ci_low', 'ci_high', 'ci_low_dependence',
                                                                                'ci_high_dependence', 'gls_estimate', 'gls_ci_low', 'gls_ci_high',
                                                                                'ci_low_cr2', 'ci_high_cr2', 'df_cr2', 'median_within_cohort_correlation', 'est_scale']}})
    (A.OUT / 'tables').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(A.OUT / 'tables' / 'cell_dependence.csv', index=False)
    return res


if __name__ == '__main__':
    r = main()
    print('SE check (max |reproduced/reported - 1|):', r['se_check_max_abs_deviation'])
    print('published estimates reproduced:', r['published_estimates_check'])
    for g in ['capacity', 'frailty_index']:
        print(g, json.dumps(r['within_cohort_correlation'][g]['logit']))
        for an, p in r['pooled'][g].items():
            print(f'  {an}: ' + ', '.join(f'{a} {b:.4f}' if isinstance(b, float) else f'{a} {b}' for a, b in p.items()))
    for g in A.CAPACITY + A.SHOCKS6 + [f'cohort_{c}' for c in A.COHORTS]:
        if g not in r['pooled']:
            continue
        p = r['pooled'][g]['ratio_of_odds_ratios']
        print(f"  {g}: {p['est']:.3f} ({p['ci_low']:.3f}-{p['ci_high']:.3f}) dependence ({p['ci_low_dependence']:.3f}-{p['ci_high_dependence']:.3f}) "
              f"GLS {p['gls_estimate']:.3f} ({p['gls_ci_low']:.3f}-{p['gls_ci_high']:.3f}) k {p['k_cells']}")
