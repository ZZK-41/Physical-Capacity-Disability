"""Shared data assembly and estimation functions.

Estimands (per cohort x capacity measure x event):
  E1  ratio of odds ratios: exp(coefficient of the capacity x event product term) in a logistic model of next-wave
      ADL difficulty. A value of 1 means the event shifts the latent liability equally in people with low and high
      capacity (distance model); a value above 1 means a larger shift when capacity is low (shield model).
  E2  standardised additive interaction (percentage points), observed (model with the product term) and predicted by
      the distance model (main-effects model without the product term), both standardised over the covariates.
  E3  the product-term coefficient under probit and complementary log-log links.
Inference is clustered by person. Aggregate outputs only.
"""
import warnings
import numpy as np
import pandas as pd
import patsy
import pyreadstat
import statsmodels.api as sm
import cohort_charls
import cohort_hrs
from s03_build_other_cohorts import CONDS, FI_ITEMS
from settings import CACHE, RESULTS, raw

warnings.filterwarnings('ignore')
OUT = RESULTS
COV = ('cr(age, df=4) + female + C(educ_c) + C(wave) + bmi_i + bmi_m + conde_i + smoken_i + smoken_m + dep_z + dep_m'
       ' + recall_z + recall_m')
LINKS = {'logit': sm.families.links.Logit(), 'probit': sm.families.links.Probit(), 'cloglog': sm.families.links.CLogLog()}
CAPACITY = ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow']
MASKED = ['FT_lt30', 'C10']
MARKERS = CAPACITY + ['frail_fi'] + MASKED
SHOCKS6 = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj']
SHOCKS = SHOCKS6 + ['S_fx', 'S_jointr']
COHORTS = ['HRS', 'CHARLS', 'ELSA', 'SHARE', 'KLoSA', 'MHAS']


def fi_from(df, idcol, ids, waves):
    """Deficit count and number of non-missing deficits for person-wave rows (ids, waves) from a wide harmonised frame."""
    s = np.zeros(len(ids)); n = np.zeros(len(ids))
    ids = pd.Series(ids).astype(str).values
    df = df.copy(); df.index = df[idcol].astype(str)
    for w in np.unique(waves):
        sel = np.where(waves == w)[0]
        for c in CONDS + FI_ITEMS + ['shlt']:
            col = f'r{w}{c}'
            if col not in df.columns:
                continue
            x = pd.to_numeric(df[col], errors='coerce').reindex(ids[sel]).to_numpy()
            dfc = np.where(np.isnan(x), np.nan, (x >= (4 if c == 'shlt' else 1)).astype(float))
            s[sel] += np.nan_to_num(dfc); n[sel] += ~np.isnan(dfc)
    return s, n


def hrs():
    p = cohort_hrs.prepare().rename(columns={'hhidpn': 'pid'})
    p = p[(p.adl5a == 0)].copy()
    d = pd.DataFrame({'pid': p.pid.astype(str), 'cohort': 'HRS', 'wave': p.wave, 'age': p.age, 'female': p.female,
                      'educ': pd.cut(p.educ, [-1, 11.5, 12.5, 99], labels=False), 'bmi': p.bmi, 'conde': p.conde,
                      'smoken': p.smoken, 'dep': p.cesd, 'recall': p.cogtot, 'grip': p.grip, 'gait': p.gait,
                      'semi_fail': np.where(p.semi_done.isin([0, 1]), (p.semi_done == 0).astype(float), np.nan),
                      'FT_lt30': p.FT_lt30, 'C10': p.C10, 'adl_next': p.adl2, 'died_next': p.died2,
                      'S_hosp': p.S_hosp, 'S_newdx': p.S_newdx, 'S_fallinj': p.S_fallinj,
                      'S_hipfx': np.where((p.f1_iwstat == 1) & (p.hipe == 0) & p.f1_hipe.notna(), (p.f1_hipe == 1).astype(float), np.nan),
                      'S_stroke': np.where((p.f1_iwstat == 1) & (p.stroke == 0) & p.f1_stroke.notna(), (p.f1_stroke == 1).astype(float), np.nan),
                      'S_cancer': np.where((p.f1_iwstat == 1) & (p.cancre == 0) & p.f1_cancre.notna(), (p.f1_cancre == 1).astype(float), np.nan)})
    rd = pd.read_pickle(CACHE / 'rand_core.pkl')
    d['fi_sum'], d['fi_n'] = fi_from(rd, 'hhidpn', p.pid.values, p.wave.values)
    d['fi_sum'] += ((d.bmi < 18.5) | (d.bmi >= 35)).astype(float).where(d.bmi.notna(), 0); d['fi_n'] += d.bmi.notna().astype(int)
    jr, _ = pyreadstat.read_dta(str(raw('hrs_gateway')), usecols=['hhidpn'] + [f'r{w}jointr' for w in range(9, 16)], apply_value_formats=False)
    jr = jr.set_index('hhidpn')
    sj = np.full(len(p), np.nan)
    for w in range(8, 15):
        sel = np.where(p.wave.values == w)[0]; col = f'r{w + 1}jointr'
        if col in jr.columns:
            x = pd.to_numeric(jr[col], errors='coerce').reindex(p.pid.values[sel]).to_numpy()
            sj[sel] = np.where((p.f1_iwstat.values[sel] == 1) & ~np.isnan(x), (x == 1).astype(float), np.nan)
    d['S_jointr'] = sj
    return d


def charls():
    p = cohort_charls.prepare()
    p = p[(p.adl5a == 0)].copy()
    d = pd.DataFrame({'pid': p.pid.astype(str), 'cohort': 'CHARLS', 'wave': p.wave, 'age': p.age, 'female': p.female,
                      'educ': p.educ_i, 'bmi': p.bmi, 'conde': p.conde, 'smoken': p.smoken, 'dep': p.cesd,
                      'recall': p.cogtot, 'grip': p.grip, 'gait': p.gait,
                      'semi_fail': np.where(p.semi_done.isin([0, 1]), (p.semi_done == 0).astype(float), np.nan),
                      'chair_slow': np.where(p.chair5.notna(), (p.chair5 > 15).astype(float), np.nan),
                      'FT_lt30': p.FT_lt30, 'C10': p.C10, 'adl_next': p.adl2,
                      'died_next': np.where(p.f1_iwstat.isin([1, 4, 5, 6, 7]), (p.f1_iwstat == 5).astype(float), np.nan),
                      'S_hosp': p.S_hosp, 'S_newdx': p.S_newdx,
                      'S_stroke': np.where((p.f1_iwstat == 1) & (p.stroke == 0) & p.f1_stroke.notna(), (p.f1_stroke == 1).astype(float), np.nan),
                      'S_cancer': np.where((p.f1_iwstat == 1) & (p.cancre == 0) & p.f1_cancre.notna(), (p.f1_cancre == 1).astype(float), np.nan)})
    src = raw('charls_gateway')
    _, mt = pyreadstat.read_dta(str(src), metadataonly=True)
    use = ['ID'] + [f'r{w}{c}' for w in (1, 2, 3) for c in CONDS + FI_ITEMS + ['shlt'] if f'r{w}{c}' in mt.column_names]
    rw, _ = pyreadstat.read_dta(str(src), usecols=use, apply_value_formats=False)
    d['fi_sum'], d['fi_n'] = fi_from(rw, 'ID', p.pid.values, p.wave.values)
    d['fi_sum'] += ((d.bmi < 18.5) | (d.bmi >= 35)).astype(float).where(d.bmi.notna(), 0); d['fi_n'] += d.bmi.notna().astype(int)
    return d


def others(name):
    p = pd.read_pickle(CACHE / f'{name.lower()}_A.pkl')
    if name == 'MHAS':
        p = p.drop(columns=['S_fallinj'], errors='ignore')       # fall-injury item asked conditionally; coding unclear
    if name == 'KLoSA':
        p = p.drop(columns=['S_hipfx'], errors='ignore')         # hip-fracture item asked only of injured fallers
    return p


def prep(d):
    d = d[(d.age >= 60)].copy()
    for c in ['bmi', 'conde', 'smoken', 'dep', 'recall']:
        d[c + '_m'] = d[c].isna().astype(int)
        d[c + '_i'] = d[c].fillna(d[c].median() if d[c].notna().any() else 0)
    for c in ['dep', 'recall']:
        s = d[c + '_i']; d[c + '_z'] = (s - s.mean()) / (s.std() if s.std() > 0 else 1)
    d['educ_c'] = d['educ'].fillna(-1).astype(int)
    q = d.groupby('female')['grip'].transform(lambda x: x.quantile(1 / 3))
    d['low_grip'] = np.where(d.grip.notna(), (d.grip <= q).astype(float), np.nan)
    d['low_grip_ew'] = np.where(d.grip.notna(), np.where(d.female == 1, d.grip < 16, d.grip < 27).astype(float), np.nan)
    if 'gait' in d:
        d['slow_gait'] = np.where(d.gait.notna(), (d.gait < 0.8).astype(float), np.nan)
    d['adl_or_death'] = np.where(d.died_next == 1, 1.0, d.adl_next)
    if 'fi_sum' in d:
        dq = d.dep.quantile(0.8) if d.dep.notna().any() else np.inf
        rq = d.recall.quantile(0.2) if d.recall.notna().any() else -np.inf
        dep_def = np.where(d.dep.notna(), (d.dep >= dq).astype(float), np.nan)
        rec_def = np.where(d.recall.notna(), (d.recall <= rq).astype(float), np.nan)
        s_ = d.fi_sum + np.nan_to_num(dep_def) + np.nan_to_num(rec_def)
        n_ = d.fi_n + (~np.isnan(dep_def)).astype(int) + (~np.isnan(rec_def)).astype(int)
        d['fi'] = np.where(n_ >= 15, s_ / n_.where(n_ > 0, 1), np.nan)
        d['frail_fi'] = np.where(~np.isnan(d.fi), (d.fi >= 0.25).astype(float), np.nan)
    return d


def load_all(names=COHORTS, use_cache=True):
    """Prepared analytic frames for the six cohorts (cached locally after the first call)."""
    f = CACHE / 'analytic_cohorts.pkl'
    if use_cache and f.exists():
        data = pd.read_pickle(f)
    else:
        data = {'HRS': prep(hrs()), 'CHARLS': prep(charls())}
        for nm in ['ELSA', 'SHARE', 'KLoSA', 'MHAS']:
            data[nm] = prep(others(nm))
        pd.to_pickle(data, f)
    return {k: data[k] for k in names}


def design(formula, d):
    y, X = patsy.dmatrices(formula, d, return_type='dataframe', NA_action='drop')
    keep = [c for c in X.columns if c == 'Intercept' or X[c].std() > 0]; X = X[keep]
    _, r = np.linalg.qr(X.values); dg = np.abs(np.diag(r))
    return y, X.loc[:, dg > 1e-8 * dg.max()]


def std_risks(params, X, fam):
    out = {}
    for m in (0, 1):
        for s in (0, 1):
            Z = X.copy(); Z['M'] = m; Z['S'] = s
            if 'M:S' in Z: Z['M:S'] = m * s
            out[(m, s)] = float(np.mean(fam.link.inverse(Z.values @ params)))
    return out, (out[(1, 1)] - out[(1, 0)]) - (out[(0, 1)] - out[(0, 0)])


def ai_se(res, X, fam):
    """Delta-method SE of the standardised additive interaction (numerical gradient)."""
    b = res.params.values; V = res.cov_params().values; base = std_risks(b, X, fam)[1]
    grad = np.zeros(len(b)); h = 1e-5
    for j in range(len(b)):
        bb = b.copy(); bb[j] += h
        grad[j] = (std_risks(bb, X, fam)[1] - base) / h
    return float(np.sqrt(grad @ V @ grad))


def fit(formula, d, link):
    y, X = design(formula, d)
    fam = sm.families.Binomial(link=LINKS[link])
    r = sm.GLM(y, X, family=fam).fit(cov_type='cluster', cov_kwds={'groups': d.loc[X.index, 'pid']})
    return r, X, fam


def cell(d, cohort, outcome, marker, shock):
    x = d.copy(); x['y'] = x[outcome]; x['M'] = x[marker]; x['S'] = x[shock]
    x = x.dropna(subset=['y', 'M', 'S'])
    n11 = int(((x.M == 1) & (x.S == 1)).sum())
    if x.S.sum() < 30 or x.M.sum() < 30 or x.y.sum() < 30 or n11 < 15:
        return None
    out = {'cohort': cohort, 'outcome': outcome, 'marker': marker, 'shock': shock, 'n': int(len(x)), 'persons': int(x.pid.nunique()),
           'events': int(x.y.sum()), 'n_shock': int(x.S.sum()), 'n_marker': int(x.M.sum()), 'n_marker_shock': n11}
    cr = {}
    for (m, s), g in x.groupby(['M', 'S']):
        cr[f'M{int(m)}S{int(s)}'] = {'n': int(len(g)), 'risk': float(g.y.mean())}
    out['crude'] = cr
    for link in LINKS:
        try:
            ri, Xi, fam = fit('y ~ M*S + ' + COV, x, link)
        except Exception as e:  # noqa: BLE001
            out[link] = {'error': str(e)[:120]}; continue
        b, se = float(ri.params['M:S']), float(ri.bse['M:S'])
        out[link] = {'int_coef': b, 'int_se': se, 'p': float(ri.pvalues['M:S'])}
        if link == 'logit':
            r0, X0, fam0 = fit('y ~ M + S + ' + COV, x, link)
            risks, ai_obs = std_risks(ri.params.values, Xi, fam)
            _, ai_pred = std_risks(r0.params.values, X0, fam0)
            out[link].update({'ratio': float(np.exp(b)), 'lo': float(np.exp(b - 1.96 * se)), 'hi': float(np.exp(b + 1.96 * se)),
                              'shock_OR_main': float(np.exp(r0.params['S'])), 'marker_OR_main': float(np.exp(r0.params['M'])),
                              'std_risk': {f'M{m}S{s}': v for (m, s), v in risks.items()},
                              'AI_obs': ai_obs, 'AI_obs_se': ai_se(ri, Xi, fam), 'AI_pred': ai_pred})
    return out


def pool(b, se, cohorts):
    """DerSimonian-Laird random-effects pooling of coefficients."""
    b, se = np.asarray(b, float), np.asarray(se, float); w = 1 / se ** 2; fe = np.sum(w * b) / w.sum(); q = np.sum(w * (b - fe) ** 2); k = len(b)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    wr = 1 / (se ** 2 + tau2); re = np.sum(wr * b) / wr.sum(); sre = np.sqrt(1 / wr.sum())
    return {'k': int(k), 'cohorts': list(cohorts), 'RE_coef': float(re), 'RE_se': float(sre), 'RE_exp': float(np.exp(re)),
            'lo': float(np.exp(re - 1.96 * sre)), 'hi': float(np.exp(re + 1.96 * sre)),
            'I2_pct': float(max(0, (q - (k - 1)) / q) * 100) if q > 0 else 0.0, 'tau2': float(tau2)}


def pool_logit(rows):
    rows = [r for r in rows if r and 'ratio' in r.get('logit', {})]
    if len(rows) < 2:
        return None
    p = pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
    return {'k': p['k'], 'cohorts': p['cohorts'], 'RE_ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'I2_pct': p['I2_pct'], 'tau2': p['tau2']}


def calibration(rows):
    rows = [r for r in rows if r and 'AI_obs' in r.get('logit', {})]
    o = np.array([r['logit']['AI_obs'] for r in rows]); pr = np.array([r['logit']['AI_pred'] for r in rows])
    se = np.array([r['logit']['AI_obs_se'] for r in rows]); w = 1 / se ** 2
    X = sm.add_constant(pr); m = sm.WLS(o, X, weights=w).fit()
    ex = o - pr; fe = np.sum(w * ex) / w.sum(); q = np.sum(w * (ex - fe) ** 2); k = len(ex)
    tau2 = max(0.0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + tau2)
    re = np.sum(wr * ex) / wr.sum(); sre = np.sqrt(1 / wr.sum())
    return {'k': int(k), 'slope': float(m.params[1]), 'slope_lo': float(m.conf_int()[1][0]), 'slope_hi': float(m.conf_int()[1][1]),
            'intercept_pp': float(100 * m.params[0]),
            'excess_AI_pp_RE': {'est': float(100 * re), 'lo': float(100 * (re - 1.96 * sre)), 'hi': float(100 * (re + 1.96 * sre))},
            'share_obs_gt_pred': float(np.mean(o > pr))}
