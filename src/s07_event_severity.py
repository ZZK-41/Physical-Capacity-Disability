"""Step 7. Severity of hospital admissions: nights in hospital among admitted people by frailty and grip; interaction
for long stays (>=5 nights) and short stays versus no admission; dose model with log(1 + nights).
HRS (nights since the previous interview) and SHARE (nights in the previous 12 months).

Output : results/event_severity.json
"""
import json
import numpy as np
import analysis_core as A
import cohort_hrs


def data():
    D = A.load_all(['HRS', 'SHARE'])
    h = D['HRS']
    hp = cohort_hrs.prepare()[['hhidpn', 'wave', 'f1_hspnit', 'adl5a']]
    hp = hp[hp.adl5a == 0].rename(columns={'hhidpn': 'pid'}).assign(pid=lambda z: z.pid.astype(str))
    h = h.merge(hp[['pid', 'wave', 'f1_hspnit']], on=['pid', 'wave'], how='left').rename(columns={'f1_hspnit': 'nights'})
    s = D['SHARE'].rename(columns={'n_nights': 'nights'})
    out = {}
    for nm, d in [('HRS', h), ('SHARE', s)]:
        d = d.copy()
        d['nights'] = np.where(d.S_hosp == 0, 0, d.nights)
        d.loc[d.nights < 0, 'nights'] = np.nan
        d['lognights'] = np.log1p(d.nights)
        d['S_long'] = np.where(d.S_hosp == 0, 0.0, np.where(d.nights >= 5, 1.0, np.nan))
        d['S_short'] = np.where(d.S_hosp == 0, 0.0, np.where(d.nights < 5, 1.0, np.nan))
        out[nm] = d
    return out


def main():
    D = data(); res = {'nights_by_marker': {}, 'long_vs_none': [], 'short_vs_none': [], 'dose': []}
    for nm, d in D.items():
        for m in ['frail_fi', 'low_grip']:
            if m not in d:
                continue
            hs = d[(d.S_hosp == 1) & d.nights.notna() & d[m].notna()]
            res['nights_by_marker'][f'{nm}|{m}'] = {str(int(k)): {'n': int(len(g)), 'median': float(g.nights.median()), 'mean': float(g.nights.mean()),
                                                                 'pct_ge5': float(100 * (g.nights >= 5).mean())} for k, g in hs.groupby(m)}
            for key, sh in [('long_vs_none', 'S_long'), ('short_vs_none', 'S_short')]:
                r = A.cell(d, nm, 'adl_next', m, sh)
                if r and 'ratio' in r['logit']:
                    res[key].append({'cohort': nm, 'marker': m, 'n_marker_shock': r['n_marker_shock'], 'ratio': r['logit']['ratio'],
                                     'lo': r['logit']['lo'], 'hi': r['logit']['hi'], 'coef': r['logit']['int_coef'], 'se': r['logit']['int_se']})
            x = d.dropna(subset=['adl_next', m, 'lognights']).copy(); x['y'] = x.adl_next; x['M'] = x[m]
            rr, X, fam = A.fit('y ~ M*lognights + ' + A.COV, x, 'logit')
            res['dose'].append({'cohort': nm, 'marker': m, 'n': int(len(X)), 'ratio_per_log_night': float(np.exp(rr.params['M:lognights'])),
                                'lo': float(np.exp(rr.conf_int().loc['M:lognights', 0])), 'hi': float(np.exp(rr.conf_int().loc['M:lognights', 1])),
                                'shock_OR_per_log_night_M0': float(np.exp(rr.params['lognights']))})
    for key in ['long_vs_none', 'short_vs_none']:
        for m in ['frail_fi', 'low_grip']:
            rows = [r for r in res[key] if r['marker'] == m]
            if len(rows) >= 2:
                res[f'{key}_pooled_{m}'] = A.pool([r['coef'] for r in rows], [r['se'] for r in rows], [r['cohort'] for r in rows])
    (A.OUT / 'event_severity.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for k, v in r.items():
        if 'pooled' in k:
            print(k, 'k=%d %.3f (%.3f-%.3f)' % (v['k'], v['RE_exp'], v['lo'], v['hi']))
