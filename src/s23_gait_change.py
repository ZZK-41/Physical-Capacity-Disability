"""Step 23. Prespecified continuous outcome: change in gait speed (m/s) from baseline to the next gait measurement
after an event, by low grip strength (the prespecified binary modifier) and, additionally, by frailty (FI >=0.25).

Baseline person-waves are the analytic person-waves of step 4. The next gait measurement is read from the harmonised
source files, as for grip change (step 8), so follow-up gait is not restricted to people who remained free of ADL
difficulty. HRS: next physical-measure wave (4 years), with hospitalisation in either 2-year interval (as step 8).
CHARLS, ELSA, SHARE and MHAS: next wave in which gait speed was measured. KLoSA did not measure gait speed.
Linear models adjusted for baseline gait speed (spline) and the main covariates, errors clustered by participant.
A constant event effect predicts no interaction. Cells need >=500 person-waves, >=50 with the event and >=50 with
the modifier (as step 8). Only aggregate results are written.

Output : results/gait_change.json, results/tables/gait_change_cells.csv, results/tables/gait_change_pooled.csv
Run    : python src/s23_gait_change.py
"""
import json
import numpy as np
import pandas as pd
import pyreadstat
import statsmodels.api as sm
import analysis_core as A
import s08_grip_change as G
from settings import CACHE, RESULTS, RAW as SRC

MODS = ['low_grip', 'frail_fi']                       # low_grip: prespecified modifier; frail_fi: as figure 4
EVENTS = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx']
# source key, id column, course length (m), next wave by baseline wave (pairs as in steps 1-3)
RAW = {'ELSA': ('elsa_gateway', 'idauniq', 2.44, {2: 3, 4: 5, 6: 7, 8: 9}),
       'SHARE': ('share_gateway', 'mergeid', 2.5, {1: 2, 2: 4, 4: 5, 5: 6, 6: 7, 7: 8}),
       'MHAS': ('mhas_gateway', 'unhhidnp', 3.0, {3: 4})}
CHARLS_PAIRS = {1: 2, 2: 3, 3: 4}
COHORTS = ['HRS', 'CHARLS', 'ELSA', 'SHARE', 'MHAS']
TABLES = RESULTS / 'tables'


def key(s):
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def speed(t, course):
    t = pd.to_numeric(pd.Series(t), errors='coerce').to_numpy(float)
    v = np.where(t > 0, course / np.where(t > 0, t, 1), np.nan)
    v[v > 3] = np.nan                                   # same plausibility rule as the baseline measure
    return v


def long_next(ids, get, cols, course, pairs):
    out = []
    for w, v in pairs.items():
        c = f'r{v}wspeed'
        if c in cols:
            out.append(pd.DataFrame({'pid': ids, 'wave': w, 'n_gait': speed(get(c), course)}))
    if not out:
        return pd.DataFrame(columns=['pid', 'wave', 'n_gait'])
    x = pd.concat(out, ignore_index=True).dropna(subset=['n_gait'])
    assert not x.duplicated(['pid', 'wave']).any(), 'DUPLICATE NEXT-WAVE RECORDS'
    return x


def next_gait(c, d):
    if c == 'HRS':
        hp = pd.read_pickle(CACHE / 'hrs_panel.pkl')[['hhidpn', 'wave', 'f2_gait']].copy()
        hp['pid'] = key(hp.hhidpn)
        hp = hp.rename(columns={'f2_gait': 'n_gait'})[['pid', 'wave', 'n_gait']].dropna(subset=['n_gait'])
        hp.loc[hp.n_gait > 3, 'n_gait'] = np.nan
        assert not hp.duplicated(['pid', 'wave']).any(), 'DUPLICATE HRS PANEL RECORDS'
        x = hp
    elif c == 'CHARLS':
        hc = pd.read_pickle(CACHE / 'hcharls.pkl')
        x = long_next(key(hc.ID).to_numpy(), lambda k: hc[k], set(hc.columns), 2.5, CHARLS_PAIRS)
    else:
        fk, idc, course, pairs = RAW[c]
        src = SRC[fk]
        if not src.exists():                            # harmonised source file not available locally
            return None
        _, meta = pyreadstat.read_dta(str(src), metadataonly=True)
        cols = set(meta.column_names)
        use = [idc] + [f'r{v}wspeed' for v in pairs.values() if f'r{v}wspeed' in cols]
        df, _ = pyreadstat.read_dta(str(src), usecols=use, apply_value_formats=False)
        x = long_next(key(df[idc]).to_numpy(), lambda k: df[k], set(df.columns), course, pairs)
    x = x.assign(wave=pd.to_numeric(x.wave))
    d = d.assign(pid=key(d.pid), wave=pd.to_numeric(d.wave))
    n0 = len(d)
    d = d.merge(x, on=['pid', 'wave'], how='left')
    assert len(d) == n0, 'MERGE CHANGED THE NUMBER OF PERSON-WAVES'
    return d


def model(d, cohort, shock, mod):
    x = d.dropna(subset=['gait', 'n_gait', shock, mod]).copy()
    if len(x) < 500 or x[shock].sum() < 50 or x[mod].sum() < 50:
        return None
    x['dgait'] = x.n_gait - x.gait; x['S'] = x[shock]; x['M'] = x[mod]
    y, X = A.design('dgait ~ S*M + cr(gait, df=4) + ' + A.COV, x)
    r = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': x.loc[X.index, 'pid']})
    ci = r.conf_int()
    xi = x.loc[X.index]
    return {'cohort': cohort, 'event': shock, 'modifier': mod, 'n': int(len(X)), 'n_event': int(xi.S.sum()),
            'n_modifier_with_event': int(((xi.S == 1) & (xi.M == 1)).sum()),
            'mean_change_ms': float(xi.dgait.mean()),
            'event_ms_modifier0': float(r.params['S']), 'event_ci_low': float(ci.loc['S', 0]),
            'event_ci_high': float(ci.loc['S', 1]), 'event_se': float(r.bse['S']),
            'interaction_ms': float(r.params['S:M']), 'interaction_ci_low': float(ci.loc['S:M', 0]),
            'interaction_ci_high': float(ci.loc['S:M', 1]), 'interaction_se': float(r.bse['S:M']),
            'interaction_p': float(r.pvalues['S:M'])}


def main():
    D = A.load_all(COHORTS)
    D['HRS'] = G.hrs_grip(D['HRS'])                    # adds S_hosp4 (admission in either 2-year interval)
    rows, flow = [], []
    for c in COHORTS:
        d = next_gait(c, D[c])
        if d is None:
            flow.append({'cohort': c, 'source_file': 'not available; cohort not analysed'})
            continue
        base = d.gait.notna()
        flow.append({'cohort': c, 'person_waves_with_gait': int(base.sum()),
                     'with_next_gait': int((base & d.n_gait.notna()).sum()),
                     'persons_with_next_gait': int(d.loc[base & d.n_gait.notna(), 'pid'].nunique())})
        for s in EVENTS:
            s = 'S_hosp4' if (c == 'HRS' and s == 'S_hosp') else s
            if s not in d:
                continue
            for m in MODS:
                if m in d:
                    r = model(d, c, s, m)
                    if r:
                        rows.append(r)
    pooled = []
    for m in MODS:
        rr = [r for r in rows if r['modifier'] == m]
        if len(rr) >= 2:
            for q in ('interaction', 'event'):
                est = 'interaction_ms' if q == 'interaction' else 'event_ms_modifier0'
                p = A.pool([r[est] for r in rr], [r[f'{q}_se'] for r in rr], [r['cohort'] for r in rr])
                pooled.append({'modifier': m, 'quantity': q, 'k': p['k'],
                               'n_cohorts': len({r['cohort'] for r in rr}), 'ms': p['RE_coef'],
                               'lo': p['RE_coef'] - 1.96 * p['RE_se'], 'hi': p['RE_coef'] + 1.96 * p['RE_se'],
                               'I2_pct': p['I2_pct']})
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLES / 'gait_change_cells.csv', index=False)
    pd.DataFrame(pooled).to_csv(TABLES / 'gait_change_pooled.csv', index=False)
    res = {'flow': flow, 'cells': rows, 'pooled': pooled}
    (RESULTS / 'gait_change.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    print('FLOW')
    for f in r['flow']:
        print(' ', f)
    print('CELLS')
    for c in r['cells']:
        print('  %-6s %-9s %-8s n=%6d ev=%5d M&ev=%4d  event %.3f (%.3f, %.3f)  int %.3f (%.3f, %.3f) p=%.2f' % (
            c['cohort'], c['event'], c['modifier'], c['n'], c['n_event'], c['n_modifier_with_event'],
            c['event_ms_modifier0'], c['event_ci_low'], c['event_ci_high'],
            c['interaction_ms'], c['interaction_ci_low'], c['interaction_ci_high'], c['interaction_p']))
    print('POOLED')
    for p in r['pooled']:
        print('  %-8s %-11s k=%d (%d cohorts) %.3f m/s (%.3f, %.3f) I2=%.0f%%' % (
            p['modifier'], p['quantity'], p['k'], p['n_cohorts'], p['ms'], p['lo'], p['hi'], p['I2_pct']))
