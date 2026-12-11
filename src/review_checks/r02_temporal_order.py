"""Review check r02. Temporal order of event and outcome (HRS).

Events and new ADL difficulty are both recorded at the next interview (t+1), so their order within the interval is
unknown. HRS has the interview after next: the event is recorded for t -> t+1, people free of ADL difficulty at t+1
are kept, and new ADL difficulty at t+2 is the outcome, so the event precedes onset. Capacity is measured at t.

Designs
  A_main               new ADL difficulty at t+1 (main analysis; must reproduce the HRS cells of interaction_cells.csv)
  B_main_same_people   A restricted to person-waves with ADL status known at t+2
  C_lag_any            ADL difficulty at t+2, any ADL status at t+1
  D_lag_free           free of ADL difficulty at t+1, new ADL difficulty at t+2 (key design)
  E_lag_free_adj       D adjusted for hospital admission between t+1 and t+2

Uses the model functions of the main analysis (analysis_core.cell / pool) unchanged.
Inputs : cache hrs_panel.pkl, the HRS analytic frame (analysis_core.load_all), results/tables/interaction_cells.csv
Outputs: results/review/r02_temporal_order.{txt,json}, r02_temporal_order_cells.csv (aggregate statistics only)
Run    : from src/, python -m review_checks.r02_temporal_order (or through s15_review_checks.py)
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from review_checks import common as C  # noqa: E402

A = C.A
NAME = 'r02_temporal_order'
MARKERS = C.CAP + ['frail_fi']


# ---------------------------------------------------------------- data
def _frame(log):
    h = A.load_all(['HRS'])['HRS'].copy()
    hp = C.cache_pickle('hrs_panel.pkl')[['hhidpn', 'wave', 'f2_iwstat', 'f2_adl5a', 'f2_hosp']].copy()
    hp['pid'] = hp.hhidpn.astype(str)
    h = h.merge(hp.drop(columns='hhidpn'), on=['pid', 'wave'], how='left', validate='one_to_one')
    alive2 = h.f2_iwstat == 1
    h['adl_t2'] = np.where(alive2 & h.f2_adl5a.notna(), (h.f2_adl5a > 0).astype(float), np.nan)
    h['hosp2'] = np.where(alive2, h.f2_hosp, np.nan)
    h['hosp2_m'] = h.hosp2.isna().astype(int)
    h['hosp2_i'] = h.hosp2.fillna(0)
    log('HRS person-waves', len(h), '| adl_next known', int(h.adl_next.notna().sum()),
        '| adl_t2 known', int(h.adl_t2.notna().sum()))
    log('f2_hosp values among alive at t+2:', h.loc[alive2, 'f2_hosp'].value_counts(dropna=False).to_dict())
    log('markers present:', [m for m in MARKERS if m in h])
    return h


def _cooccurrence(h, log):
    log.section('0. Among people with the event, share already reporting ADL difficulty at the same interview (t+1)')
    co = {}
    for s in C.EV:
        e = h[h[s] == 1]
        row = {'n_event': int(len(e)), 'adl_next_all': round(float(e.adl_next.mean()), 3)}
        for m in ['low_grip', 'slow_gait', 'frail_fi']:
            if m in e:
                row[f'{m}=0'] = round(float(e.loc[e[m] == 0, 'adl_next'].mean()), 3)
                row[f'{m}=1'] = round(float(e.loc[e[m] == 1, 'adl_next'].mean()), 3)
        co[s] = row
        log(f'{s:10s}', row)
    return co


# ---------------------------------------------------------------- fitting and pooling
def _fit(label, d, outcome, cov, cells):
    """All marker x event cells of one design; the covariate set is changed for this design only."""
    rows = []
    with C.swap_attr(A, COV=cov):
        for m in MARKERS:
            if m not in d:
                continue
            for s in C.EV:
                if s not in d:
                    continue
                r = A.cell(d, 'HRS', outcome, m, s)
                if r and 'ratio' in r.get('logit', {}):
                    rows.append(r)
                    lg = r['logit']
                    cells.append({'analysis': label, 'marker': m, 'event': s, 'n': r['n'], 'persons': r['persons'],
                                  'outcomes': r['events'], 'n_event': r['n_shock'],
                                  'n_marker_event': r['n_marker_shock'],
                                  'ratio': lg['ratio'], 'lo': lg['lo'], 'hi': lg['hi'],
                                  'AI_obs_pp': lg['AI_obs'] * 100, 'AI_pred_pp': lg['AI_pred'] * 100})
                else:
                    cells.append({'analysis': label, 'marker': m, 'event': s, 'n': np.nan,
                                  'note': 'below minimum cell size'})
    return rows


def _summ(rows):
    """Pooled ratio of odds ratios, observed additive interaction and its excess over the distance prediction.
    One cohort, so cells are labelled by event for the pooling."""
    if len(rows) < 2:
        return None
    lg = [r['logit'] for r in rows]
    lab = [r['shock'] for r in rows]
    p = A.pool([x['int_coef'] for x in lg], [x['int_se'] for x in lg], lab)
    ai = A.pool([x['AI_obs'] for x in lg], [x['AI_obs_se'] for x in lg], lab)
    ex = A.pool([x['AI_obs'] - x['AI_pred'] for x in lg], [x['AI_obs_se'] for x in lg], lab)
    pr = float(np.mean([x['AI_pred'] for x in lg]))
    return {'k': p['k'], 'ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'I2': p['I2_pct'], 'tau2': p['tau2'],
            'coef': p['RE_coef'], 'se': p['RE_se'],
            'AI_obs_pp': ai['RE_coef'] * 100, 'AI_obs_lo': (ai['RE_coef'] - 1.96 * ai['RE_se']) * 100,
            'AI_obs_hi': (ai['RE_coef'] + 1.96 * ai['RE_se']) * 100, 'AI_pred_mean_pp': pr * 100,
            'excess_pp': ex['RE_coef'] * 100, 'excess_lo': (ex['RE_coef'] - 1.96 * ex['RE_se']) * 100,
            'excess_hi': (ex['RE_coef'] + 1.96 * ex['RE_se']) * 100}


def _fmt(p):
    if p is None:
        return 'not estimable (<2 cells)'
    return (f"{p['ratio']:.3f} ({p['lo']:.3f}-{p['hi']:.3f}); k={p['k']}, I2={p['I2']:.0f}% | AI obs "
            f"{p['AI_obs_pp']:.2f} ({p['AI_obs_lo']:.2f} to {p['AI_obs_hi']:.2f}) pp, excess over distance "
            f"{p['excess_pp']:.2f} ({p['excess_lo']:.2f} to {p['excess_hi']:.2f}) pp")


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    log = log or C.Log(NAME)
    base = A.COV
    h = _frame(log)
    res, cells = {'cooccurrence': _cooccurrence(h, log)}, []

    designs = [
        ('A_main', 'main outcome: new ADL difficulty at t+1 (as in the manuscript)', h, 'adl_next', base),
        ('B_main_same_people', 'main outcome, restricted to person-waves with ADL status known at t+2',
         h[h.adl_t2.notna()], 'adl_next', base),
        ('C_lag_any', 'ADL difficulty at t+2, any ADL status at t+1', h, 'adl_t2', base),
        ('D_lag_free', 'KEY: free of ADL difficulty at t+1, new ADL difficulty at t+2 (event precedes onset)',
         h[h.adl_next == 0], 'adl_t2', base),
        ('E_lag_free_adj', 'as D, adjusted for hospital admission between t+1 and t+2', h[h.adl_next == 0], 'adl_t2',
         base + ' + hosp2_i + hosp2_m'),
    ]
    main_rows = []
    for key, desc, d, outc, cov in designs:
        log.section(f'{key}: {desc}')
        rows = _fit(key, d, outc, cov, cells)
        if key == 'A_main':
            main_rows = rows
        cap = [r for r in rows if r['marker'] in C.CAP]
        fi = [r for r in rows if r['marker'] == 'frail_fi']
        out = {'description': desc, 'n_person_waves': int(d[outc].notna().sum()),
               'capacity': _summ(cap), 'frailty_index': _summ(fi), 'by_marker': {}, 'by_event': {}}
        log('capacity measures:', _fmt(out['capacity']))
        log('frailty index    :', _fmt(out['frailty_index']))
        for m in C.CAP:
            out['by_marker'][m] = _summ([r for r in cap if r['marker'] == m])
            log(f'  {m:10s}', _fmt(out['by_marker'][m]))
        for s in C.EV:
            out['by_event'][s] = _summ([r for r in cap if r['shock'] == s])
            log(f'  {s:10s}', _fmt(out['by_event'][s]))
        res[key] = out

    # the main design must reproduce the HRS cells of the main analysis (same run)
    log.section('Reproduction of the main analysis')
    ic = C.table('interaction_cells.csv')
    # only the six acute events fitted here (the table also holds other HRS event cells)
    ref = ic[(ic.cohort == 'HRS') & (ic.outcome == 'adl_next') & ic.capacity_measure.isin(MARKERS)
             & ic.event.isin(C.EV)]
    ref = ref.set_index(['capacity_measure', 'event']).logit_interaction_coef.to_dict()
    ours = {(r['marker'], r['shock']): r['logit']['int_coef'] for r in main_rows}
    rep = C.check_reproduction(log, 'HRS, design A vs interaction_cells.csv', ref, ours)

    log.section('Comparison (same cohort, overlapping people: the z statistic ignores the correlation and is '
                'descriptive only)')
    for grp in ('capacity', 'frailty_index'):
        a, b = res['A_main'][grp], res['D_lag_free'][grp]
        if a and b:
            z = (b['coef'] - a['coef']) / np.hypot(a['se'], b['se'])
            log(f'{grp}: main {a["ratio"]:.3f} vs lagged {b["ratio"]:.3f}, z = {z:.2f}')
            res.setdefault('comparison', {})[grp] = {'main': a['ratio'], 'lagged': b['ratio'], 'z_descriptive': float(z)}

    written = C.save(NAME, log, res, {'cells': cells})
    return {'check': NAME, 'title': 'Temporal order of event and outcome (HRS, lagged design)',
            'files': written, 'reproduction': rep, 'headline': res.get('comparison', {}),
            'elapsed_s': log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
