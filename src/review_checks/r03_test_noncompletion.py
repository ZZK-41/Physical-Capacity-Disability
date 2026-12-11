"""Review check r03. People who could not complete a physical test, and a second cohort for the temporal-order check.

1. Raw harmonised codes behind missing capacity values (HRS, CHARLS) and the outcome risk of each code.
2. Sensitivity analysis: non-completers recoded as low capacity, in graded variants that do not depend on the exact
   meaning of each letter code (to be confirmed against the Harmonized HRS / CHARLS codebooks):
     V0 main analysis (must reproduce the HRS and CHARLS cells of interaction_cells.csv)
     V1 'n' codes, 0 kg grip, chair rise not completed or >60 s -> low capacity
     V2 V1 plus 'x' codes
     V3 every missing value -> low capacity (extreme bound)
   Each variant is pooled with the cells of the other four cohorts from interaction_cells.csv.
3. People without a gait-speed measurement, who are excluded from the HRS and CHARLS samples.
4. CHARLS lagged outcome (ADL free at t+1, new ADL difficulty at t+2 on adlab_c, the variable of the main outcome),
   and a two-cohort pooled lagged estimate with the HRS cells of check r02 (design D).

Inputs : cache hhrs_pm.pkl, hcharls.pkl, hrs_panel.pkl; HRS and CHARLS analytic frames (analysis_core.load_all);
         results/tables/interaction_cells.csv; results/review/r02_temporal_order_cells.csv (run r02 first)
Outputs: results/review/r03_test_noncompletion.{txt,json}, r03_test_noncompletion_cells.csv (aggregate statistics)
Run    : from src/, python -m review_checks.r03_test_noncompletion (or through s15_review_checks.py)
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from review_checks import common as C  # noqa: E402

A = C.A
NAME = 'r03_test_noncompletion'
CAP, EV = C.CAP, C.EV

# harmonised variable behind each capacity measure, by cohort
SPEC = {'HRS': {'semi_fail': 'semidone', 'low_grip': 'gripsum'},
        'CHARLS': {'semi_fail': 'semidone', 'chair_slow': 'chr5comp', 'low_grip': 'gripsum'}}

# codes counted as low capacity in each variant (None = main analysis, 'all' = every missing value)
VARIANTS = {'V0_main': None,
            'V1_unable': {'semidone': {'n'}, 'gripsum': {'n', '0'}, 'chr5comp': {'0'}},
            'V2_unable_or_x': {'semidone': {'n', 'x'}, 'gripsum': {'n', '0', 'x'}, 'chr5comp': {'0'}},
            'V3_all_missing_low': 'all'}


# ---------------------------------------------------------------- fitting
def _fit(d, cohort, label, cells, outcome='adl_next', markers=None):
    """Cells of one cohort; the cell records keep the outcome because section 4 uses a second outcome."""
    rows = C.fit_cells(d, cohort, label, outcome=outcome, markers=markers or CAP)
    for r in rows:
        lg = r['logit']
        cells.append({'analysis': label, 'cohort': cohort, 'outcome': outcome, 'marker': r['marker'],
                      'event': r['shock'], 'n': r['n'], 'n_marker': r['n_marker'],
                      'n_marker_event': r['n_marker_shock'], 'coef': lg['int_coef'], 'se': lg['int_se'],
                      'ratio': lg['ratio'], 'lo': lg['lo'], 'hi': lg['hi']})
    return rows


# ---------------------------------------------------------------- 1. raw codes
def _codes(data, srcs, log):
    codes = {}
    for c, d in data.items():
        ids, wv = C.key(d.pid), d.wave.values.astype(int)
        codes[c] = {m: C.raw_code(srcs[c], ids, wv, var) for m, var in SPEC[c].items() if m in d}
    chd = data['CHARLS']
    chsec = pd.to_numeric(pd.Series(C.raw_code(srcs['CHARLS'], C.key(chd.pid), chd.wave.values.astype(int),
                                                'chr5sec')), errors='coerce').values

    log('== 1. Raw codes behind missing capacity values (person-waves; new ADL difficulty among those with the outcome)')
    res = {}
    for c, d in data.items():
        for m, cm in codes[c].items():
            mis = d[m].isna().values
            t = pd.DataFrame({'code': cm[mis], 'y': d.adl_next.values[mis]})
            g = t.groupby('code').y.agg(n='size', with_outcome='count', new_adl='mean').sort_values('n', ascending=False)
            res[f'{c}|{m}'] = g.round(4).to_dict(orient='index')
            log(f'--- {c} {m}: missing {int(mis.sum())} of {len(d)}; risk in measured: not low '
                f"{d.loc[d[m] == 0, 'adl_next'].mean():.3f}, low {d.loc[d[m] == 1, 'adl_next'].mean():.3f}")
            log(g.round(3).to_string())
    log(f'CHARLS chair rise >60 s among missing chair_slow: {int((chd.chair_slow.isna().values & (chsec > 60)).sum())}')
    return codes, chsec, res


# ---------------------------------------------------------------- 2. recoding variants
def _recode(d, c, spec, codes, chsec):
    x = d.copy()
    info = {}
    if spec is None:
        return x, info
    for m, var in SPEC[c].items():
        if m not in x:
            continue
        mis = x[m].isna().values
        sel = mis.copy() if spec == 'all' else mis & np.isin(codes[c][m], list(spec.get(var, set())))
        if c == 'CHARLS' and m == 'chair_slow' and spec != 'all':
            sel |= mis & (chsec > 60)
        x[m] = np.where(sel, 1.0, x[m].values)
        y = x.adl_next.values[sel]
        info[m] = {'recoded': int(sel.sum()), 'with_outcome': int(np.sum(~np.isnan(y))),
                   'new_adl': float(np.nanmean(y)) if np.sum(~np.isnan(y)) else None}
    return x, info


def _variants(data, codes, chsec, cells, log):
    ic = C.table('interaction_cells.csv')
    ic = ic[(ic.outcome == 'adl_next') & ic.capacity_measure.isin(CAP) & ic.event.isin(EV)]
    other = ic[~ic.cohort.isin(['HRS', 'CHARLS'])]
    log(f'\n== 2. Non-completers recoded as low capacity (primary cells: {len(ic)}; other four cohorts: {len(other)})')
    res, rep = {}, {}
    for vn, spec in VARIANTS.items():
        log(f'\n-- {vn}')
        rv = res[vn] = {'recoded': {}, 'by_cohort': {}, 'by_marker': {}}
        allrows = []
        for c in ('HRS', 'CHARLS'):
            x, info = _recode(data[c], c, spec, codes, chsec)
            rv['recoded'][c] = info
            if info:
                log(f'{c} recoded:', info)
            rows = _fit(x, c, vn, cells)
            allrows += rows
            rv['by_cohort'][c] = C.pool_rows(rows)
            log(f'{c} pooled ({len(rows)} cells):', C.fmt(rv['by_cohort'][c]))
            if spec is None:
                ref = ic[ic.cohort == c].set_index(['capacity_measure', 'event']).logit_interaction_coef.to_dict()
                ours = {(r['marker'], r['shock']): r['logit']['int_coef'] for r in rows}
                rep[c] = C.check_reproduction(log, f'{c}, V0 vs interaction_cells.csv', ref, ours)
        b = list(other.logit_interaction_coef) + [r['logit']['int_coef'] for r in allrows]
        se = list(other.logit_interaction_se) + [r['logit']['int_se'] for r in allrows]
        lab = list(other.cohort) + [r['cohort'] for r in allrows]
        mk = list(other.capacity_measure) + [r['marker'] for r in allrows]
        rv['all'] = C.pooled(b, se, lab)
        log('ALL SIX COHORTS, four capacity measures:', C.fmt(rv['all']))
        for m in CAP:
            idx = [i for i, z in enumerate(mk) if z == m]
            rv['by_marker'][m] = C.pooled([b[i] for i in idx], [se[i] for i in idx], [lab[i] for i in idx])
            log(f'   {m:10s}', C.fmt(rv['by_marker'][m]))
    return res, rep


# ---------------------------------------------------------------- 3. people without gait speed
def _gait_missing(hpm, chc, log):
    log('\n== 3. ADL-free baseline person-waves without a gait-speed measurement (excluded from the samples)')
    res = {}
    hp = C.cache_pickle('hrs_panel.pkl')
    hb = hp[(hp.age >= 65) & (hp.proxy == 0) & (hp.nh == 0) & (hp.adl5a == 0)].copy()
    hb['adl2'] = np.where((hb.f1_iwstat == 1) & hb.f1_adl5a.notna(), (hb.f1_adl5a > 0).astype(float), np.nan)
    hb['code'] = C.raw_code(hpm, C.key(hb.hhidpn), hb.wave.values.astype(int), 'wspeed')
    hb['grp'] = np.where(hb.gait.notna(), 'measured', 'missing:' + pd.Series(hb.code.values).astype(str).values)
    gh = hb.groupby('grp').agg(n=('adl2', 'size'), with_outcome=('adl2', 'count'), new_adl=('adl2', 'mean'),
                               grip_measured=('grip', lambda z: z.notna().mean()))
    log('--- HRS (aged >=65, self-respondent, community, ADL free)')
    log(gh.sort_values('n', ascending=False).head(10).round(3).to_string())
    res['gait_missing_HRS'] = gh.round(4).to_dict(orient='index')

    def num(col):
        return pd.to_numeric(chc[col], errors='coerce') if col in chc.columns else pd.Series(np.nan, index=chc.index)

    parts = []
    for w in (1, 2, 3):
        base = ((num(f'r{w}iwstat') == 1) & (num(f'r{w}agey') >= 60) & (num(f'r{w}adlab_c') == 0)).values
        nx = num(f'r{w + 1}adlab_c')
        y = np.where((num(f'r{w + 1}iwstat') == 1).values & nx.notna().values, (nx > 0).astype(float).values, np.nan)
        meas = (num(f'r{w}wspeed') > 0).values
        code = C.norm(chc[f'r{w}wspeed'].astype(object).values)
        grp = np.where(meas, 'measured', np.char.add('missing:', code.astype(str)))
        parts.append(pd.DataFrame({'wave': w, 'grp': grp, 'adl2': y})[base])
    cb = pd.concat(parts)
    gc = cb.groupby('grp').agg(n=('adl2', 'size'), with_outcome=('adl2', 'count'), new_adl=('adl2', 'mean'))
    log('--- CHARLS (aged >=60, interviewed, ADL free; waves 1-3)')
    log(gc.sort_values('n', ascending=False).head(10).round(3).to_string())
    res['gait_missing_CHARLS'] = gc.round(4).to_dict(orient='index')
    return res


# ---------------------------------------------------------------- 4. CHARLS lagged outcome
def _charls_lag(data, chc, cells, log):
    log('\n== 4. CHARLS lagged outcome on adlab_c (main-outcome variable)')
    c4 = data['CHARLS'].copy()
    ids, wv = C.key(c4.pid), c4.wave.values.astype(int)
    st2 = pd.to_numeric(pd.Series(C.raw_code(chc, ids, wv + 2, 'iwstat')), errors='coerce').values
    a2 = pd.to_numeric(pd.Series(C.raw_code(chc, ids, wv + 2, 'adlab_c')), errors='coerce').values
    c4['adl_t2'] = np.where((st2 == 1) & ~np.isnan(a2), (a2 > 0).astype(float), np.nan)
    log('adl_t2 known', int(c4.adl_t2.notna().sum()), 'by base wave', c4.loc[c4.adl_t2.notna(), 'wave'].value_counts().to_dict())
    res = {}
    for kname, desc, d, outc in [('A_main', 'main outcome', c4, 'adl_next'),
                                 ('B_main_same_people', 'main outcome, ADL known at t+2', c4[c4.adl_t2.notna()], 'adl_next'),
                                 ('D_lag_free', 'ADL free at t+1, new ADL difficulty at t+2', c4[c4.adl_next == 0], 'adl_t2')]:
        rows = _fit(d, 'CHARLS', 'CHARLS_' + kname, cells, outc, CAP + ['frail_fi'])
        cap = [r for r in rows if r['marker'] in CAP]
        fi = [r for r in rows if r['marker'] == 'frail_fi']
        res[kname] = {'capacity': C.pool_rows(cap), 'frailty_index': C.pool_rows(fi),
                      'cells': [(r['marker'], r['shock'], r['logit']['ratio']) for r in rows]}
        log(f'-- {kname} ({desc}): capacity {C.fmt(C.pool_rows(cap))} | frailty index {C.fmt(C.pool_rows(fi))}')
        for r in rows:
            lg = r['logit']
            log(f"   {r['marker']:10s} {r['shock']:9s} n={r['n']:5d} n11={r['n_marker_shock']:4d} ratio {lg['ratio']:.3f} "
                f"({lg['lo']:.3f}-{lg['hi']:.3f})")
    return res


def _two_cohort_lag(cells, log):
    log('\n-- Two-cohort lagged estimate (HRS check r02 design D + CHARLS design D)')
    r2 = C.review_table('r02_temporal_order_cells.csv')
    r2 = r2[(r2.analysis == 'D_lag_free') & r2.ratio.notna()]
    ch_d = pd.DataFrame([x for x in cells if x['analysis'] == 'CHARLS_D_lag_free'])
    res = {}
    for grp, ms in (('capacity', CAP), ('frailty_index', ['frail_fi'])):
        h_ = r2[r2.marker.isin(ms)]
        c_ = ch_d[ch_d.marker.isin(ms)] if len(ch_d) else ch_d
        b = list(np.log(h_.ratio)) + (list(c_.coef) if len(c_) else [])
        se = list((np.log(h_.hi) - np.log(h_.lo)) / 3.92) + (list(c_.se) if len(c_) else [])
        lab = ['HRS'] * len(h_) + ['CHARLS'] * len(c_)
        res[grp] = C.pooled(b, se, lab)
        log(f'{grp}: HRS {len(h_)} + CHARLS {len(c_)} cells:', C.fmt(res[grp]))
    return res


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    log = log or C.Log(NAME)
    data = A.load_all(['HRS', 'CHARLS'])
    hpm, chc = C.indexed('hhrs_pm.pkl', 'hhidpn'), C.indexed('hcharls.pkl', 'ID')
    cells = []
    codes, chsec, res_codes = _codes(data, {'HRS': hpm, 'CHARLS': chc}, log)
    res = {'codes': res_codes}
    res['variants'], rep = _variants(data, codes, chsec, cells, log)
    res.update(_gait_missing(hpm, chc, log))
    res['charls_lag'] = _charls_lag(data, chc, cells, log)
    res['two_cohort_lag'] = _two_cohort_lag(cells, log)

    written = C.save(NAME, log, res, {'cells': cells})
    return {'check': NAME, 'title': 'Non-completion of physical tests, missing gait speed, CHARLS lagged design',
            'files': written,
            'reproduction': {'ok': bool(rep) and all(v['ok'] for v in rep.values()), 'by_cohort': rep},
            'headline': {'all_six_cohorts': {vn: res['variants'][vn]['all'] for vn in VARIANTS},
                         'two_cohort_lag': res['two_cohort_lag']},
            'elapsed_s': log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
