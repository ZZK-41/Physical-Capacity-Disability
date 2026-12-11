"""Step 6. Frailty index (deficit accumulation, FI >=0.25): link functions, survivor-selection bound, continuous FI
(per 0.1), and event exposure and baseline risk by frailty status.

Input  : results/main_interaction_cells.json and the analytic frames.
Output : results/frailty_index_checks.json
"""
import json
import numpy as np
import analysis_core as A
from s05_robustness import survivor_bound


def links(cells, marker_set):
    out = {}
    for link in ['logit', 'probit', 'cloglog']:
        ok = [r for r in cells if r['outcome'] == 'adl_next' and r['marker'] in marker_set and r['shock'] in A.SHOCKS6 and 'int_coef' in r.get(link, {})]
        out[link] = A.pool([r[link]['int_coef'] for r in ok], [r[link]['int_se'] for r in ok], [r['cohort'] for r in ok])
        main = [np.log(r['logit']['shock_OR_main']) for r in ok if 'shock_OR_main' in r.get('logit', {})]
        if link == 'logit' and main:
            out[link]['mean_log_shock_OR'] = float(np.mean(main))
    return out


def run(data, marker, fn=None, label=''):
    rows = []
    for c, d in data.items():
        dd = fn(d) if fn else d
        if dd is None or marker not in dd or dd[marker].notna().sum() < 500:
            continue
        for s in A.SHOCKS6:
            if s in dd and dd[s].notna().sum() >= 500:
                r = A.cell(dd, c, 'adl_next', marker, s)
                if r and 'int_coef' in r.get('logit', {}):
                    rows.append(r)
    p = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
    p['label'] = label
    return p, rows


def main():
    main_res = json.loads((A.OUT / 'main_interaction_cells.json').read_text())
    data = A.load_all(['HRS', 'CHARLS', 'ELSA', 'SHARE', 'MHAS'])
    res = {'links_capacity': links(main_res['cells'], set(A.CAPACITY)), 'links_fi': links(main_res['cells'], {'frail_fi'})}
    res['fi_survivor_bound'], _ = run(data, 'frail_fi', survivor_bound, 'decedents counted as exposed and disabled')
    rows = []
    for c, d in data.items():
        if 'fi' not in d:
            continue
        x0 = d.dropna(subset=['fi']).copy(); x0['fi10'] = x0.fi * 10
        for s in A.SHOCKS6:
            if s not in x0:
                continue
            x = x0.dropna(subset=['adl_next', s]).copy(); x['S'] = x[s]; x['y'] = x.adl_next
            if x.S.sum() < 30:
                continue
            try:
                r, X, fam = A.fit('y ~ S*fi10 + ' + A.COV, x, 'logit')
            except Exception:  # noqa: BLE001
                continue
            rows.append({'cohort': c, 'shock': s, 'coef': float(r.params['S:fi10']), 'se': float(r.bse['S:fi10'])})
    res['fi_continuous_per_0.1'] = A.pool([r['coef'] for r in rows], [r['se'] for r in rows], [r['cohort'] for r in rows])
    sev = {}
    for c, d in data.items():
        if 'frail_fi' not in d:
            continue
        ref = d['S_hosp'] if 'S_hosp' in d else d['S_newdx']
        sev[c] = {'share_frail': float(d.frail_fi.mean()),
                  'hosp_rate_frail': float(d.loc[d.frail_fi == 1, 'S_hosp'].mean()) if 'S_hosp' in d else None,
                  'hosp_rate_nonfrail': float(d.loc[d.frail_fi == 0, 'S_hosp'].mean()) if 'S_hosp' in d else None,
                  'stroke_rate_frail': float(d.loc[d.frail_fi == 1, 'S_stroke'].mean()) if 'S_stroke' in d else None,
                  'stroke_rate_nonfrail': float(d.loc[d.frail_fi == 0, 'S_stroke'].mean()) if 'S_stroke' in d else None,
                  'reference_event_for_baseline_risk': 'S_hosp' if 'S_hosp' in d else 'S_newdx',
                  'adl_base_risk_frail_noshock': float(d.loc[(d.frail_fi == 1) & (ref == 0), 'adl_next'].mean()),
                  'adl_base_risk_nonfrail_noshock': float(d.loc[(d.frail_fi == 0) & (ref == 0), 'adl_next'].mean())}
    res['exposure_and_baseline_risk'] = sev
    (A.OUT / 'frailty_index_checks.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for k in ['links_capacity', 'links_fi']:
        for lk, v in r[k].items():
            print(k, lk, 'k=%d coef %.3f exp %.3f (%.3f-%.3f)' % (v['k'], v['RE_coef'], v['RE_exp'], v['lo'], v['hi']))
    v = r['fi_continuous_per_0.1']; print('FI per 0.1 %.3f (%.3f-%.3f)' % (v['RE_exp'], v['lo'], v['hi']))
