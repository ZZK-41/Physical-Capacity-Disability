"""Review check r07. Change in grip strength after events (figure 4): scale, missing follow-up grip, HRS event window.

The manuscript reads 'the same loss in kg in frail and non-frail people' as evidence against amplification on a
continuous outcome without a threshold. Checks:
  0. reproduction of the main-analysis cells (s08 model, frailty index and slow gait, HRS and SHARE); must match
     results/tables/grip_change_cells.csv
  1. scale: percentage change 100*(next-base)/base and 100*log(next/base), same model
  2. inverse-probability weights for having follow-up grip among survivors (model: event x modifier, spline of
     baseline grip, covariates), truncated at the 1st and 99th percentiles
  3. worst-case bound: survivors without follow-up grip assigned a loss equal to the 90th percentile of observed
     loss (by sex), floor 1 kg
  4. HRS: grip is measured every 4 years but new major disease, stroke and cancer were defined over the first 2 years
     only; here they are defined over both intervals (status at t+2 among people free of the condition at t)
No random numbers are used; the results are deterministic.

Inputs : HRS and SHARE analytic frames (analysis_core.load_all, s08_grip_change.hrs_grip); cache hrs_panel.pkl;
         results/tables/grip_change_cells.csv
Outputs: results/review/r07_grip_change.{txt,json}, r07_grip_change_cells.csv (aggregate statistics only)
Run    : from src/, python -m review_checks.r07_grip_change (or through s15_review_checks.py)
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from review_checks import common as C  # noqa: E402
import s08_grip_change as S8  # noqa: E402

A = C.A
NAME = 'r07_grip_change'
MODS = ['frail_fi', 'slow_gait']
EVENTS = {'HRS': ['S_hosp4', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx'],
          'SHARE': ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx']}
EV4 = {'HRS': ['S_hosp4', 'S_newdx4', 'S_stroke4', 'S_cancer4'], 'SHARE': EVENTS['SHARE']}
YLAB = {'dgrip': 'kg', 'dpct': '% of baseline', 'dlog': '100 x log ratio'}
CONDS = ['hearte', 'stroke', 'cancre', 'lunge']


class _State:
    """Log, results (JSON) and cell records, in the order the models are fitted."""

    def __init__(self, log):
        self.log, self.res, self.cells = log, {'pooled': {}}, []


# ---------------------------------------------------------------- model
def _model(st, d, cohort, shock, mod, ycol='dgrip', w=None, label=''):
    """s08 model (change in grip ~ event x modifier + spline of baseline grip + covariates, person-clustered SEs)
    on the chosen scale, optionally weighted."""
    x = d.dropna(subset=['grip', 'n_grip', shock, mod]).copy()
    if w is not None:
        x = x[x[w].notna()]
    if len(x) < 500 or x[shock].sum() < 50 or x[mod].sum() < 50:
        return None
    x['dgrip'] = x.n_grip - x.grip
    x['dpct'] = 100 * (x.n_grip - x.grip) / x.grip
    x['dlog'] = 100 * np.log(x.n_grip / x.grip)
    x['S'], x['M'] = x[shock], x[mod]
    y, X = A.design(f'{ycol} ~ S*M + cr(grip, df=4) + ' + A.COV, x)
    cl = {'cov_type': 'cluster', 'cov_kwds': {'groups': x.loc[X.index, 'pid']}}
    r = sm.OLS(y, X).fit(**cl) if w is None else sm.WLS(y, X, weights=x.loc[X.index, w]).fit(**cl)
    V = r.cov_params()
    b1 = float(r.params['S'] + r.params['S:M'])
    se1 = float(np.sqrt(V.loc['S', 'S'] + V.loc['S:M', 'S:M'] + 2 * V.loc['S', 'S:M']))
    ev = x.loc[X.index]
    row = {'analysis': label, 'cohort': cohort, 'event': shock, 'modifier': mod, 'scale': ycol, 'n': int(len(X)),
           'n_event': int(ev.S.sum()), 'n_mod_event': int(((ev.S == 1) & (ev.M == 1)).sum()),
           'event_M0': float(r.params['S']), 'event_M1': b1, 'event_M1_se': se1,
           'int': float(r.params['S:M']), 'int_se': float(r.bse['S:M']), 'int_p': float(r.pvalues['S:M']),
           'base_grip_event_M0': float(ev.loc[(ev.S == 1) & (ev.M == 0), 'grip'].mean()),
           'base_grip_event_M1': float(ev.loc[(ev.S == 1) & (ev.M == 1), 'grip'].mean())}
    st.cells.append(row)
    return row


def _pool_int(rr):
    p = A.pool([r['int'] for r in rr], [r['int_se'] for r in rr], [r['cohort'] for r in rr])
    return p, {'k': p['k'], 'est': p['RE_coef'], 'lo': p['RE_coef'] - 1.96 * p['RE_se'],
               'hi': p['RE_coef'] + 1.96 * p['RE_se'], 'I2': p['I2_pct']}


def _run_set(st, label, frames, ycol='dgrip', w=None, events=EVENTS):
    """All event x modifier cells of one analysis, and the pooled difference by modifier."""
    rows = []
    for c, d in frames.items():
        for s in events[c]:
            if s not in d:
                continue
            for m in MODS:
                if m in d and d[m].notna().sum() >= 500:
                    r = _model(st, d, c, s, m, ycol, w, label)
                    if r:
                        rows.append(r)
    out = {}
    for m in MODS:
        rr = [r for r in rows if r['modifier'] == m]
        if len(rr) >= 2:
            _p, out[m] = _pool_int(rr)
            ev0 = A.pool([r['event_M0'] for r in rr], [r['int_se'] for r in rr], [r['cohort'] for r in rr])['RE_coef']
            out[m]['mean_event_effect_M0'] = ev0
    st.res['pooled'][label] = out
    txt = ' | '.join(f"{m}: {v['est']:.2f} ({v['lo']:.2f} to {v['hi']:.2f}), k={v['k']}, I2={v['I2']:.0f}%, "
                     f"event effect without modifier {v['mean_event_effect_M0']:.2f}" for m, v in out.items())
    st.log(f'{label:34s} [{YLAB[ycol]}] difference with modifier: {txt}')
    return rows


# ---------------------------------------------------------------- data
def _frames(st):
    D = A.load_all(['HRS', 'SHARE'])
    h = S8.hrs_grip(D['HRS'])
    hp = C.cache_pickle('hrs_panel.pkl')
    hp = hp[['hhidpn', 'wave'] + CONDS + ['f2_' + c for c in CONDS]].rename(columns={c: 'b_' + c for c in CONDS})
    hp['pid'] = hp.hhidpn.astype(str)
    h = h.merge(hp.drop(columns='hhidpn'), on=['pid', 'wave'], how='left', validate='one_to_one')
    alive2 = (h.f2_iwstat == 1).values
    for c, nm in (('stroke', 'S_stroke4'), ('cancre', 'S_cancer4')):
        h[nm] = np.where((h['b_' + c] == 0).values & alive2 & h['f2_' + c].notna().values,
                         (h['f2_' + c] == 1).astype(float), np.nan)
    newdx, known = np.zeros(len(h)), np.zeros(len(h), bool)
    for c in CONDS:
        newdx = np.maximum(newdx, ((h['b_' + c] == 0) & (h['f2_' + c] == 1)).astype(float).values)
        known |= h['f2_' + c].notna().values
    h['S_newdx4'] = np.where(alive2 & known, newdx, np.nan)
    h['alive_fu'] = alive2
    D['HRS'] = h
    D['SHARE']['alive_fu'] = (D['SHARE'].n_iwstat == 1).values
    for nm, a, b in (('new major disease', 'S_newdx', 'S_newdx4'), ('stroke', 'S_stroke', 'S_stroke4'),
                     ('cancer', 'S_cancer', 'S_cancer4')):
        g = h[h.n_grip.notna()]
        st.log(f'HRS {nm}: events with follow-up grip, first 2 years {int(g[a].sum())}, either interval {int(g[b].sum())}')
    return D


# ---------------------------------------------------------------- sections
def _followup(D, st):
    st.log('\n== Follow-up grip among survivors with baseline grip, event and modifier known')
    st.res['followup'] = {}
    for c, d in D.items():
        for m in MODS:
            if m not in d or d[m].notna().sum() < 500:
                continue
            base = d[d.grip.notna() & d[m].notna()]
            row = {}
            for lv in (0, 1):
                g = base[base[m] == lv]
                sv = g[g.alive_fu]
                row[lv] = {'n': int(len(g)), 'alive': round(float(g.alive_fu.mean()), 3),
                           'grip_measured_if_alive': round(float(sv.n_grip.notna().mean()), 3),
                           'base_grip': round(float(g.grip.mean()), 1)}
            st.res['followup'][f'{c}|{m}'] = row
            st.log(f'   {c:6s} {m:9s} 0: {row[0]} | 1: {row[1]}')


def _reproduction(main, st, tol=1e-6):
    """Main-analysis cells (kg) against results/tables/grip_change_cells.csv of the same run."""
    ref = C.table('grip_change_cells.csv').set_index(['cohort', 'event', 'modifier']).interaction_kg
    ours = pd.Series({(r['cohort'], r['event'], r['modifier']): r['int'] for r in main})
    j = pd.concat([ref.rename('ref'), ours.rename('ours')], axis=1)
    st.res['reproduction'] = {'submitted': int(j.ref.notna().sum()), 'refitted': int(j.ours.notna().sum()),
                              'max_abs_diff': float((j.ref - j.ours).abs().max())}
    st.log('   reproduction:', st.res['reproduction'])
    return C.check_reproduction(st.log, 'HRS+SHARE, main_kg vs grip_change_cells.csv', ref.to_dict(), ours.to_dict(),
                                tol)


def _ipw(D, st):
    st.log('\n== 2. Inverse-probability weights for having follow-up grip (survivors)')
    frames = {c: d.copy() for c, d in D.items()}
    wrows = []
    for c, d in frames.items():
        for s in EVENTS[c]:
            if s not in d:
                continue
            for m in MODS:
                if m not in d or d[m].notna().sum() < 500:
                    continue
                z = d[d.alive_fu & d.grip.notna() & d[s].notna() & d[m].notna()].copy()
                if len(z) < 500:
                    continue
                z['obs'] = z.n_grip.notna().astype(float)
                z['S'], z['M'] = z[s], z[m]
                try:
                    y, X = A.design('obs ~ S*M + cr(grip, df=4) + ' + A.COV, z)
                    p = sm.GLM(y, X, family=sm.families.Binomial()).fit().predict(X)
                except Exception as e:  # noqa: BLE001  (logged; the cell is left out of the weighted analysis)
                    st.log(f'   {c} {s} {m}: weight model failed ({str(e)[:80]})')
                    continue
                wt = 1 / p
                lo, hi = np.percentile(wt, [1, 99])
                col = f'ipw_{s}_{m}'
                d[col] = np.nan
                d.loc[X.index, col] = np.clip(wt, lo, hi)
                for ycol in ('dgrip', 'dpct'):
                    r = _model(st, d, c, s, m, ycol, col, 'ipw_' + ycol)
                    if r:
                        wrows.append(r)
    for ycol in ('dgrip', 'dpct'):
        out = {}
        for m in MODS:
            rr = [r for r in wrows if r['modifier'] == m and r['scale'] == ycol]
            if len(rr) >= 2:
                _p, out[m] = _pool_int(rr)
        st.res['pooled']['ipw_' + ycol] = out
        st.log(f'ipw_{ycol:30s} [{YLAB[ycol]}] ' + ' | '.join(
            f"{m}: {v['est']:.2f} ({v['lo']:.2f} to {v['hi']:.2f}), k={v['k']}" for m, v in out.items()))


def _bound(D, st):
    st.log('\n== 3. Worst-case bound: survivors without follow-up grip lose the 90th percentile of observed loss')
    bnd = {}
    for c, d in D.items():
        x = d.copy()
        obs = x.n_grip.notna() & x.grip.notna()
        loss = (x.grip - x.n_grip)[obs]
        q = loss.groupby(x.loc[obs, 'female']).quantile(0.9)
        miss = x.alive_fu & x.grip.notna() & x.n_grip.isna()
        imp = np.maximum(x.grip - x.female.map(q), 1.0)
        x.loc[miss, 'n_grip'] = imp[miss]
        bnd[c] = x
        st.log(f'   {c}: imputed {int(miss.sum())}; 90th percentile of loss by sex {q.round(1).to_dict()}')
    _run_set(st, 'bound_kg', bnd, 'dgrip')
    _run_set(st, 'bound_pct', bnd, 'dpct')


def _listing(st):
    st.log('\n== Cells on the percentage scale (event effect without and with modifier, difference)')
    for r in [r for r in st.cells if r['analysis'] == 'main_pct']:
        st.log(f"   {r['cohort']:6s} {r['event']:9s} {r['modifier']:9s} base grip {r['base_grip_event_M0']:.1f}/"
               f"{r['base_grip_event_M1']:.1f} kg | {r['event_M0']:.2f}% vs {r['event_M1']:.2f}% | diff {r['int']:.2f} "
               f"(p={r['int_p']:.3f})")


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    st = _State(log or C.Log(NAME))
    D = _frames(st)
    _followup(D, st)

    st.log('\n== 0-1. Submitted model on three scales')
    main = _run_set(st, 'main_kg', D, 'dgrip')
    rep = _reproduction(main, st)
    _run_set(st, 'main_pct', D, 'dpct')
    _run_set(st, 'main_log', D, 'dlog')

    _ipw(D, st)
    _bound(D, st)

    st.log('\n== 4. HRS events over the full 4-year grip interval')
    _run_set(st, 'hrs4y_kg', D, 'dgrip', events=EV4)
    _run_set(st, 'hrs4y_pct', D, 'dpct', events=EV4)
    _listing(st)

    written = C.save(NAME, st.log, st.res, {'cells': st.cells})
    P = st.res['pooled']
    headline = {lab: P.get(lab, {}) for lab in ('main_kg', 'main_pct', 'ipw_dgrip', 'bound_kg', 'hrs4y_kg')}
    return {'check': NAME, 'title': 'Change in grip strength after events: scale, missing follow-up, HRS window',
            'files': written, 'reproduction': rep, 'headline': headline, 'elapsed_s': st.log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
