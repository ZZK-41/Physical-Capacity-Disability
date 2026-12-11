"""Step 5. Robustness of the capacity results: link functions; continuous grip (per SD lower, sex-specific);
restriction to good self-rated health; survivor-selection bound (decedents counted as exposed and disabled).

Input  : results/main_interaction_cells.json and the analytic frames.
Output : results/robustness_capacity.json
"""
import json
import numpy as np
import pandas as pd
import analysis_core as A
import cohort_hrs


def link_robustness(cells):
    prim = [r for r in cells if r['outcome'] == 'adl_next' and r['marker'] in A.CAPACITY and r['shock'] in A.SHOCKS6]
    out = {}
    for link in ['logit', 'probit', 'cloglog']:
        ok = [r for r in prim if 'int_coef' in r.get(link, {})]
        out[link] = A.pool([r[link]['int_coef'] for r in ok], [r[link]['int_se'] for r in ok], [r['cohort'] for r in ok])
        out[link]['note'] = 'exp(coef) is a ratio for logit (odds) and cloglog (hazard-type) links; for probit report the coefficient'
    return out


def continuous_grip(data, shocks):
    res = []
    for c, d in data.items():
        x0 = d.dropna(subset=['grip']).copy()
        x0['gz'] = -(x0.grip - x0.groupby('female').grip.transform('mean')) / x0.groupby('female').grip.transform('std')
        for s in shocks:
            if s not in x0:
                continue
            x = x0.dropna(subset=['adl_next', s]).copy(); x['S'] = x[s]; x['y'] = x['adl_next']
            if x.S.sum() < 30 or x.y.sum() < 30:
                continue
            try:
                r, X, fam = A.fit('y ~ S*gz + ' + A.COV, x, 'logit')
            except Exception:  # noqa: BLE001
                continue
            res.append({'cohort': c, 'shock': s, 'n': int(len(X)), 'n_shock': int(x.loc[X.index, 'S'].sum()),
                        'coef': float(r.params['S:gz']), 'se': float(r.bse['S:gz']), 'ratio_per_SD_lower_grip': float(np.exp(r.params['S:gz']))})
    pooled = {s: A.pool([r['coef'] for r in res if r['shock'] == s], [r['se'] for r in res if r['shock'] == s], [r['cohort'] for r in res if r['shock'] == s])
              for s in shocks if sum(r['shock'] == s for r in res) >= 2}
    pooled['all'] = A.pool([r['coef'] for r in res], [r['se'] for r in res], [r['cohort'] for r in res])
    return {'cells': res, 'pooled': pooled}


def restricted(data, shocks, markers, fn, label):
    rows = []
    for c, d in data.items():
        dd = fn(d)
        if dd is None:
            continue
        for m in markers:
            if m not in dd or dd[m].notna().sum() < 500:
                continue
            for s in shocks:
                if s not in dd or dd[s].notna().sum() < 500:
                    continue
                r = A.cell(dd, c, 'adl_next', m, s)
                if r and 'int_coef' in r.get('logit', {}):
                    rows.append(r)
    p = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
    p['label'] = label
    return {'pooled': p, 'cells': [{k: r[k] for k in ('cohort', 'marker', 'shock', 'n', 'n_marker_shock')}
                                   | {'ratio': r['logit']['ratio'], 'lo': r['logit']['lo'], 'hi': r['logit']['hi']} for r in rows]}


def good_health(d):
    if 'shlt' not in d or d.shlt.notna().sum() < 500:
        return None
    return d[d.shlt <= 3].copy()     # excellent, very good or good self-rated health (harmonised codes 1-3)


def survivor_bound(d):
    """Decedents before the next wave enter as exposed to every event and as disabled."""
    x = d.copy()
    dead = x.died_next == 1
    x.loc[dead, 'adl_next'] = 1.0
    for s in A.SHOCKS6:
        if s in x:
            x.loc[dead, s] = 1.0
    return x


def with_hrs_shlt(data):
    sh = cohort_hrs.prepare()[['hhidpn', 'wave', 'shlt', 'adl5a']]
    sh = sh[sh.adl5a == 0]
    data = dict(data)
    data['HRS'] = data['HRS'].merge(sh[['hhidpn', 'wave', 'shlt']].rename(columns={'hhidpn': 'pid'}).assign(pid=lambda z: z.pid.astype(str)),
                                    on=['pid', 'wave'], how='left')
    return data


def main():
    main_res = json.loads((A.OUT / 'main_interaction_cells.json').read_text())
    data = with_hrs_shlt(A.load_all())
    res = {'link_robustness': link_robustness(main_res['cells']),
           'continuous_grip_logit': continuous_grip(data, A.SHOCKS6),
           'good_health_only': restricted(data, A.SHOCKS6, A.CAPACITY, good_health, 'baseline self-rated health excellent, very good or good'),
           'survivor_bound': restricted(data, A.SHOCKS6, A.CAPACITY, survivor_bound, 'decedents counted as exposed and disabled')}
    (A.OUT / 'robustness_capacity.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for k, v in r['link_robustness'].items():
        print('LINK', k, 'k=%d coef %.3f (se %.3f) exp %.3f (%.3f-%.3f)' % (v['k'], v['RE_coef'], v['RE_se'], v['RE_exp'], v['lo'], v['hi']))
    v = r['continuous_grip_logit']['pooled']['all']; print('CONT all %.3f (%.3f-%.3f)' % (v['RE_exp'], v['lo'], v['hi']))
    for k in ['good_health_only', 'survivor_bound']:
        v = r[k]['pooled']; print(k, 'k=%d %.3f (%.3f-%.3f)' % (v['k'], v['RE_exp'], v['lo'], v['hi']))
