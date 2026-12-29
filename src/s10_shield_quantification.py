"""Step 10. Legacy predictions and relative event coefficients.
Use addendum/s7_paired_all_rows.py for the paired absolute contrasts and intervals.

(a) Relative latent impact R = (b_S + b_MS) / b_S: the event coefficient in people with low capacity divided by the
    event coefficient in people with high capacity, from the interaction model (logit and probit links; delta-method
    SE). R = 1 under the distance model and R > 1 under the shield model. Pooled by random effects over cells whose
    event coefficient in the high-capacity group is clearly positive (lower 95% limit > 0), where the ratio is defined.
(b) Absolute-scale predictions of the shield model. In the main-effects logistic model (no product term), the event
    coefficient of the low-capacity group is multiplied by k, and the standardised additive interaction is
    recomputed. k = 1 is the distance prediction; k > 1 are shield predictions. The pooled observed additive interaction
    is compared with the pooled predictions, and the k that reproduces it is reported.
(c) Subgroups by sex and by age (<75 and >=75 years).
(d) Measurement error in grip: test-retest correlation of sex-standardised grip between consecutive measurements
    and the corrected interaction per SD lower grip.

Inputs : results/main_interaction_cells.json, results/robustness_capacity.json, analytic frames.
Output : results/shield_quantification.json
"""
import json
import numpy as np
import pandas as pd
import analysis_core as A
from s08_grip_change import hrs_grip

KGRID = np.round(np.arange(0.5, 2.501, 0.01), 2)
SETS = {'capacity': A.CAPACITY, 'frailty_index': ['frail_fi'], 'masked_balance': A.MASKED, **{m: [m] for m in A.CAPACITY}}


def _subset(d, marker, shock, outcome='adl_next'):
    x = d.copy(); x['y'] = x[outcome]; x['M'] = x[marker]; x['S'] = x[shock]
    x = x.dropna(subset=['y', 'M', 'S'])
    n11 = int(((x.M == 1) & (x.S == 1)).sum())
    if x.S.sum() < 30 or x.M.sum() < 30 or x.y.sum() < 30 or n11 < 15:
        return None
    return x


def latent_ratio(res):
    bS, bMS = float(res.params['S']), float(res.params['M:S'])
    V = res.cov_params().loc[['S', 'M:S'], ['S', 'M:S']].values
    R = (bS + bMS) / bS
    g = np.array([-bMS / bS ** 2, 1 / bS])
    return {'bS': bS, 'bS_se': float(res.bse['S']), 'bMS': bMS, 'bMS_se': float(res.bse['M:S']), 'R': float(R), 'R_se': float(np.sqrt(g @ V @ g))}


def shield_ai(r0, X0, fam, kgrid):
    """Standardised additive interaction from the main-effects model with the low-capacity event coefficient times k."""
    b = r0.params.values; bS = float(r0.params['S'])
    risk = {}
    for m in (0, 1):
        for s in (0, 1):
            Z = X0.copy(); Z['M'] = m; Z['S'] = s
            risk[(m, s)] = Z.values @ b
    base = np.mean(fam.link.inverse(risk[(1, 0)])) + np.mean(fam.link.inverse(risk[(0, 1)])) - np.mean(fam.link.inverse(risk[(0, 0)]))
    return np.array([np.mean(fam.link.inverse(risk[(1, 1)] + (k - 1) * bS)) - base for k in kgrid])


def quantify_cells(data, main_cells):
    obs = {(r['cohort'], r['marker'], r['shock']): r for r in main_cells if r['outcome'] == 'adl_next' and 'AI_obs' in r.get('logit', {})}
    out = []
    for c, d in data.items():
        for m in A.MARKERS:
            if m not in d or d[m].notna().sum() < 500:
                continue
            for s in A.SHOCKS6:
                if s not in d or d[s].notna().sum() < 500 or (c, m, s) not in obs:
                    continue
                x = _subset(d, m, s)
                if x is None:
                    continue
                row = {'cohort': c, 'marker': m, 'shock': s, 'n': int(len(x)),
                       'AI_obs': obs[(c, m, s)]['logit']['AI_obs'], 'AI_obs_se': obs[(c, m, s)]['logit']['AI_obs_se'],
                       'AI_pred_distance': obs[(c, m, s)]['logit']['AI_pred']}
                for link in ['logit', 'probit']:
                    ri, Xi, fam = A.fit('y ~ M*S + ' + A.COV, x, link)
                    row[link] = latent_ratio(ri)
                r0, X0, fam0 = A.fit('y ~ M + S + ' + A.COV, x, 'logit')
                row['AI_shield_grid'] = shield_ai(r0, X0, fam0, KGRID).tolist()
                out.append(row)
                print(c, m, s, 'R_logit %.2f R_probit %.2f' % (row['logit']['R'], row['probit']['R']), flush=True)
    return out


def pooled_summary(rows):
    res = {}
    for link in ['logit', 'probit']:
        # ratio implied by the pooled product-term coefficient relative to the pooled event coefficient (all cells)
        pb = A.pool([r[link]['bS'] for r in rows], [r[link]['bS_se'] for r in rows], [r['cohort'] for r in rows])
        pi = A.pool([r[link]['bMS'] for r in rows], [r[link]['bMS_se'] for r in rows], [r['cohort'] for r in rows])
        s_coef, m_coef = float(pb['RE_coef']), float(pi['RE_coef'])
        r_est = 1 + m_coef / s_coef
        r_se = float(pi['RE_se'] / s_coef)
        # Joint delta-method interval including the uncertainty of the pooled event coefficient (covariance
        # between the two pooled coefficients is not identifiable from the separate random-effects pools and is
        # set to zero, which is conservative for the upper limit when both coefficients are positive).
        r_se_joint = float(np.sqrt((pi['RE_se'] / s_coef) ** 2 + (m_coef * pb['RE_se'] / s_coef ** 2) ** 2))
        res[f'relative_latent_impact_{link}_from_pooled_coefficients'] = {
            'k_cells': pi['k'], 'event_coef_pooled': s_coef, 'event_se': float(pb['RE_se']),
            'interaction_coef_pooled': m_coef, 'interaction_se': float(pi['RE_se']),
            'R': r_est, 'R_se': r_se, 'R_se_joint': r_se_joint,
            'lo': 1 + (m_coef - 1.96 * pi['RE_se']) / s_coef,
            'hi': 1 + (m_coef + 1.96 * pi['RE_se']) / s_coef,
            'lo_joint': r_est - 1.96 * r_se_joint, 'hi_joint': r_est + 1.96 * r_se_joint}
        ok = [r for r in rows if r[link]['bS'] - 1.96 * r[link]['bS_se'] > 0]
        p = A.pool([r[link]['R'] for r in ok], [r[link]['R_se'] for r in ok], [r['cohort'] for r in ok])
        res[f'relative_latent_impact_{link}'] = {'k_cells': p['k'], 'k_cells_total': len(rows), 'R': p['RE_coef'],
                                                'lo': p['RE_coef'] - 1.96 * p['RE_se'], 'hi': p['RE_coef'] + 1.96 * p['RE_se'], 'I2_pct': p['I2_pct']}
    po = A.pool([r['AI_obs'] for r in rows], [r['AI_obs_se'] for r in rows], [r['cohort'] for r in rows])
    se = np.array([r['AI_obs_se'] for r in rows]); w = 1 / (se ** 2 + po['tau2']); w = w / w.sum()
    grid = np.array([r['AI_shield_grid'] for r in rows])
    pred = w @ grid
    obs_est, obs_lo, obs_hi = po['RE_coef'], po['RE_coef'] - 1.96 * po['RE_se'], po['RE_coef'] + 1.96 * po['RE_se']
    implied = lambda v: float(np.interp(v, pred, KGRID)) if pred[0] <= v <= pred[-1] else None
    i1 = int(np.where(KGRID == 1.0)[0][0])
    res['additive_interaction_pp'] = {'observed': 100 * obs_est, 'observed_lo': 100 * obs_lo, 'observed_hi': 100 * obs_hi,
                                      'predicted_distance_k1': 100 * float(pred[i1]),
                                      'predicted_shield': {str(k): 100 * float(pred[np.where(KGRID == k)[0][0]]) for k in [1.25, 1.5, 2.0]},
                                      'implied_k': implied(obs_est), 'implied_k_lo': implied(obs_lo), 'implied_k_hi': implied(obs_hi),
                                      'k_cells': len(rows)}
    for k in [1.0, 1.25, 1.5, 2.0]:
        j = int(np.where(KGRID == k)[0][0])
        ex = A.pool([r['AI_obs'] - r['AI_shield_grid'][j] for r in rows], [r['AI_obs_se'] for r in rows], [r['cohort'] for r in rows])
        res['additive_interaction_pp'][f'excess_vs_k{k}'] = {'est': 100 * ex['RE_coef'], 'lo': 100 * (ex['RE_coef'] - 1.96 * ex['RE_se']),
                                                             'hi': 100 * (ex['RE_coef'] + 1.96 * ex['RE_se'])}
    return res


def subgroup_cells(data, fn, label):
    rows = []
    for c, d in data.items():
        dd = fn(d)
        for m in A.CAPACITY + ['frail_fi']:
            if m not in dd or dd[m].notna().sum() < 500:
                continue
            for s in A.SHOCKS6:
                if s not in dd or dd[s].notna().sum() < 500:
                    continue
                x = _subset(dd, m, s)
                if x is None:
                    continue
                try:
                    r, X, fam = A.fit('y ~ M*S + ' + A.COV, x, 'logit')
                except Exception:  # noqa: BLE001
                    continue
                rows.append({'subgroup': label, 'cohort': c, 'marker': m, 'shock': s, 'n': int(len(X)),
                             'coef': float(r.params['M:S']), 'se': float(r.bse['M:S'])})
    return rows


def subgroups(data):
    defs = {'women': lambda d: d[d.female == 1], 'men': lambda d: d[d.female == 0],
            'age_lt75': lambda d: d[d.age < 75], 'age_ge75': lambda d: d[d.age >= 75]}
    cells = {k: subgroup_cells(data, f, k) for k, f in defs.items()}
    out = {'cells': [r for v in cells.values() for r in v]}
    for k, rows in cells.items():
        for nm, ms in [('capacity', A.CAPACITY), ('frailty_index', ['frail_fi'])]:
            rr = [r for r in rows if r['marker'] in ms]
            if len(rr) >= 2:
                out[f'{k}|{nm}'] = A.pool([r['coef'] for r in rr], [r['se'] for r in rr], [r['cohort'] for r in rr])
    for a, b in [('women', 'men'), ('age_lt75', 'age_ge75')]:
        for nm in ['capacity', 'frailty_index']:
            pa, pb = out.get(f'{a}|{nm}'), out.get(f'{b}|{nm}')
            if pa and pb:
                z = (pa['RE_coef'] - pb['RE_coef']) / np.sqrt(pa['RE_se'] ** 2 + pb['RE_se'] ** 2)
                from scipy.stats import norm
                out[f'difference_{a}_vs_{b}|{nm}'] = {'ratio_of_ratios': float(np.exp(pa['RE_coef'] - pb['RE_coef'])), 'p': float(2 * norm.sf(abs(z)))}
    return out


def grip_reliability(data):
    out = {}
    D = {'HRS (4 years)': hrs_grip(data['HRS']), 'SHARE (next wave)': data['SHARE'], 'KLoSA (2 years)': data['KLoSA']}
    for nm, d in D.items():
        x = d.dropna(subset=['grip', 'n_grip']).copy()
        z0 = x.groupby('female').grip.transform(lambda v: (v - v.mean()) / v.std())
        z1 = x.groupby('female').n_grip.transform(lambda v: (v - v.mean()) / v.std())
        out[nm] = {'n': int(len(x)), 'r': float(np.corrcoef(z0, z1)[0, 1])}
    return out


def main():
    main_res = json.loads((A.OUT / 'main_interaction_cells.json').read_text())
    rob = json.loads((A.OUT / 'robustness_capacity.json').read_text())
    data = A.load_all()
    rows = quantify_cells(data, main_res['cells'])
    res = {'kgrid': KGRID.tolist(), 'cells': rows}
    for nm, ms in SETS.items():
        rr = [r for r in rows if r['marker'] in ms]
        res[nm] = pooled_summary(rr)
    res['subgroups'] = subgroups(data)
    rel = grip_reliability(data)
    rmin = min(v['r'] for v in rel.values())
    cg = rob['continuous_grip_logit']['pooled']['all']
    res['grip_measurement_error'] = {'test_retest': rel, 'r_used': rmin,
                                     'ratio_per_SD_observed': {'est': cg['RE_exp'], 'lo': cg['lo'], 'hi': cg['hi']},
                                     'ratio_per_SD_corrected': {'est': float(np.exp(cg['RE_coef'] / rmin)),
                                                                'lo': float(np.exp((cg['RE_coef'] - 1.96 * cg['RE_se']) / rmin)),
                                                                'hi': float(np.exp((cg['RE_coef'] + 1.96 * cg['RE_se']) / rmin))}}
    res['cells'] = [{k: v for k, v in r.items() if k != 'AI_shield_grid'} | {'AI_shield_k1.5': r['AI_shield_grid'][int(np.where(KGRID == 1.5)[0][0])],
                                                                             'AI_shield_k2': r['AI_shield_grid'][int(np.where(KGRID == 2.0)[0][0])]} for r in rows]
    (A.OUT / 'shield_quantification.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for nm in SETS:
        print(nm, json.dumps(r[nm], indent=1))
    for k, v in r['subgroups'].items():
        if k != 'cells':
            print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != 'cohorts'})
    print(json.dumps(r['grip_measurement_error'], indent=1))
