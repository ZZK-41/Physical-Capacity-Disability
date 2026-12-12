"""Review check r05. How large an amplification of the latent event effect do the data exclude?

The historical 1.12 diagnostic filter is retained for reproducibility. Upper limits depend on the link,
pooling method and design. No single upper limit applies to all analyses.
  A. aggregate cells of the main analysis (68, four capacity measures): one-stage DerSimonian-Laird as in the
     manuscript, with Hartung-Knapp-Sidik-Jonkman (HKSJ) intervals; two-stage pooling (fixed effect within cohort,
     random effects across cohorts); leave-one-cohort-out; and the dependence-allowing, GLS and CR2 limits of
     cell_dependence.csv.
  B. HRS and CHARLS refitted with logit and probit links, main design and lagged design (free of ADL difficulty at
     t+1, new ADL difficulty at t+2). The main design must reproduce the HRS and CHARLS cells of the main analysis.
  C. hybrid set: lagged cells for HRS and CHARLS, main-analysis cells for the other four cohorts.
Relative latent impact R = 1 + pooled bMS / pooled bS, with the interval from the pooled bMS (the manuscript's method).

Inputs : results/tables/interaction_cells.csv, shield_cells.csv, cell_dependence.csv; cache hrs_panel.pkl,
         hcharls.pkl; HRS and CHARLS analytic frames (analysis_core.load_all)
Outputs: results/review/r05_amplification_bound.{txt,json}, r05_amplification_bound_cells.csv,
         r05_amplification_bound_summary.csv (aggregate statistics only)
Run    : from src/, python -m review_checks.r05_amplification_bound (or through s15_review_checks.py)
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from review_checks import common as C  # noqa: E402

A = C.A
NAME = 'r05_amplification_bound'
CAP, EV = C.CAP, C.EV
LINKS = ('logit', 'probit')
NEED = [f'{lk}_{b}' for lk in LINKS for b in ('bMS', 'bMS_se', 'bS', 'bS_se')]
AMP_LIMIT = 1.12          # historical reporting filter for the diagnostic log only, not a clinical threshold
HI_COLS = ['R_hi_normal', 'R_hi_hksj', 'R_hi_hksj_mod']


class _State:
    """Log, results (JSON) and the rows of the summary table, in the order the analyses are run."""

    def __init__(self, log):
        self.log, self.res, self.up = log, {'bounds': {}, 'dependence': {}}, []


# ---------------------------------------------------------------- pooling
def _dl(b, se):
    """DerSimonian-Laird estimate with HKSJ and modified HKSJ standard errors."""
    b, se = np.asarray(b, float), np.asarray(se, float)
    p = A.pool(b, se, ['cell'] * len(b))
    k, mu = len(b), p['RE_coef']
    out = {'k': k, 'est': mu, 'se': p['RE_se'], 'tau2': p['tau2'], 'I2': p['I2_pct'],
           'se_hk': np.nan, 'se_hk_mod': np.nan, 't': np.nan}
    if k > 1:
        wr = 1 / (se ** 2 + p['tau2'])
        se_hk = float(np.sqrt(np.sum(wr * (b - mu) ** 2) / ((k - 1) * np.sum(wr))))
        out.update(se_hk=se_hk, se_hk_mod=max(se_hk, p['RE_se']), t=float(stats.t.ppf(0.975, k - 1)))
    return out


def _report(st, label, link, d):
    pms = _dl(d[f'{link}_bMS'], d[f'{link}_bMS_se'])
    ps = _dl(d[f'{link}_bS'], d[f'{link}_bS_se'])
    bms, bs = pms['est'], ps['est']
    half = {'normal': 1.96 * pms['se'], 'hksj': pms['t'] * pms['se_hk'], 'hksj_mod': pms['t'] * pms['se_hk_mod']}
    out = {'k': pms['k'], 'I2': pms['I2'], 'tau2': pms['tau2'], 'bMS': bms, 'bS': bs}
    for kind, h in half.items():
        out[kind] = {'exp_bMS': [float(np.exp(bms)), float(np.exp(bms - h)), float(np.exp(bms + h))],
                     'R': [1 + bms / bs, 1 + (bms - h) / bs, 1 + (bms + h) / bs]}
    st.res['bounds'].setdefault(label, {})[link] = out
    R, Rh, Rm = out['normal']['R'], out['hksj']['R'], out['hksj_mod']['R']
    k, i2 = out['k'], out['I2']
    s = (f'{label:58s} {link:6s} k={k:3d} I2={i2:3.0f}% | R {R[0]:.3f} ({R[1]:.3f}-{R[2]:.3f}); '
         f'HKSJ {Rh[1]:.3f}-{Rh[2]:.3f}; HKSJ-mod {Rm[1]:.3f}-{Rm[2]:.3f}')
    if link == 'logit':
        e, eh = out['normal']['exp_bMS'], out['hksj']['exp_bMS']
        s += f' | ratio of ORs {e[0]:.3f} ({e[1]:.3f}-{e[2]:.3f}); HKSJ {eh[1]:.3f}-{eh[2]:.3f}'
    st.log(s)
    st.up.append({'analysis': label, 'link': link, 'k': k, 'R': R[0], 'R_hi_normal': R[2], 'R_hi_hksj': Rh[2],
                  'R_hi_hksj_mod': Rm[2]})
    return out


def _two_stage(d):
    """Fixed-effect pooling within cohort; the cohort estimates are then pooled across cohorts."""
    rows = []
    for c, g in d.groupby('cohort'):
        r = {'cohort': c}
        for link in LINKS:
            for b in ('bMS', 'bS'):
                w = 1 / g[f'{link}_{b}_se'] ** 2
                r[f'{link}_{b}'] = float((w * g[f'{link}_{b}']).sum() / w.sum())
                r[f'{link}_{b}_se'] = float(np.sqrt(1 / w.sum()))
        rows.append(r)
    return pd.DataFrame(rows)


def _run_set(st, label, d):
    for link in LINKS:
        _report(st, label + ' | one-stage', link, d)
    if d.cohort.nunique() > 1:
        t = _two_stage(d)
        for link in LINKS:
            _report(st, label + ' | two-stage', link, t)


# ---------------------------------------------------------------- A. aggregate cells of the main analysis
def aggregate_cells():
    """Main-analysis cells of the four capacity measures (adl_next, six acute events), one row per cell, with the
    logit and probit product-term (bMS) and event (bS) coefficients and their SEs. Also used for appendix table S16."""
    ic = C.table('interaction_cells.csv')
    ic = ic[(ic.outcome == 'adl_next') & ic.capacity_measure.isin(CAP) & ic.event.isin(EV)]
    sc = C.table('shield_cells.csv')
    scols = ['cohort', 'capacity_measure', 'event', 'event_coef_high_capacity_logit',
             'event_coef_high_capacity_logit_se', 'event_coef_high_capacity_probit',
             'event_coef_high_capacity_probit_se']
    agg = ic.merge(sc[scols], on=['cohort', 'capacity_measure', 'event'], how='left', validate='one_to_one')
    agg = agg.rename(columns={
        'capacity_measure': 'marker', 'logit_interaction_coef': 'logit_bMS', 'logit_interaction_se': 'logit_bMS_se',
        'probit_interaction_coef': 'probit_bMS', 'probit_interaction_se': 'probit_bMS_se',
        'event_coef_high_capacity_logit': 'logit_bS', 'event_coef_high_capacity_logit_se': 'logit_bS_se',
        'event_coef_high_capacity_probit': 'probit_bS', 'event_coef_high_capacity_probit_se': 'probit_bS_se'})
    return agg


def _submitted(st):
    agg = aggregate_cells()
    n_ev = int(agg[NEED].notna().all(axis=1).sum())
    st.log(f'== A. Submitted cells: {len(agg)} primary cells; event coefficients available for {n_ev}')
    st.log('   manuscript: R logit 0.951 (0.902-0.999), R probit 1.046 (0.995-1.097)')
    agg = agg.dropna(subset=NEED)
    _run_set(st, 'A six cohorts, submitted cells', agg)
    for c in sorted(agg.cohort.unique()):
        _run_set(st, f'A without {c}', agg[agg.cohort != c])
    return agg


def _dependence(st):
    st.log('\n-- submitted cell_dependence.csv (capacity measures): upper limits')
    dep = C.table('cell_dependence.csv')
    dep = dep[(dep.group == 'capacity') & dep.analysis.isin(
        ['ratio_of_odds_ratios', 'relative_latent_impact_logit', 'relative_latent_impact_probit'])]
    for _, r in dep.iterrows():
        a = r['analysis']
        st.log(f'   {a:30s} est {r.est:.3f} | upper: independent {r.ci_high:.3f}, dependence '
               f'{r.ci_high_dependence:.3f}, GLS {r.gls_ci_high:.3f}, CR2 {r.ci_high_cr2:.3f} (df {r.df_cr2:.1f})')
        st.res['dependence'][a] = {'est': r.est, 'independent': r.ci_high, 'dependence': r.ci_high_dependence,
                                   'gls': r.gls_ci_high, 'cr2': r.ci_high_cr2, 'df_cr2': r.df_cr2}
        lk = 'ratio' if a == 'ratio_of_odds_ratios' else a.split('_')[-1]
        for meth, col in (('dependence-allowing', 'ci_high_dependence'), ('GLS', 'gls_ci_high'),
                          ('CR2 cohorts as clusters', 'ci_high_cr2')):
            st.up.append({'analysis': f'A submitted {meth}', 'link': lk, 'k': int(r.k_cells), 'R': r.est,
                          'R_hi_normal': r[col], 'R_hi_hksj': np.nan, 'R_hi_hksj_mod': np.nan})


# ---------------------------------------------------------------- B. HRS and CHARLS refitted
def _frames(st):
    data = A.load_all(['HRS', 'CHARLS'])
    h = data['HRS'].copy()
    hp = C.cache_pickle('hrs_panel.pkl')[['hhidpn', 'wave', 'f2_iwstat', 'f2_adl5a']].copy()
    hp['pid'] = hp.hhidpn.astype(str)
    h = h.merge(hp.drop(columns='hhidpn'), on=['pid', 'wave'], how='left', validate='one_to_one')
    h['adl_t2'] = np.where((h.f2_iwstat == 1) & h.f2_adl5a.notna(), (h.f2_adl5a > 0).astype(float), np.nan)
    chc = C.indexed('hcharls.pkl', 'ID')
    c4 = data['CHARLS'].copy()
    ids, wv = C.key(c4.pid), c4.wave.values.astype(int)
    st2 = pd.to_numeric(pd.Series(C.raw_code(chc, ids, wv + 2, 'iwstat')), errors='coerce').values
    a2 = pd.to_numeric(pd.Series(C.raw_code(chc, ids, wv + 2, 'adlab_c')), errors='coerce').values
    c4['adl_t2'] = np.where((st2 == 1) & ~np.isnan(a2), (a2 > 0).astype(float), np.nan)
    st.log(f'\n== B. Refit: HRS adl_t2 known {int(h.adl_t2.notna().sum())}, '
           f'CHARLS adl_t2 known {int(c4.adl_t2.notna().sum())}')
    return {'HRS': h, 'CHARLS': c4}


def _fit_cell(d, cohort, design, outcome, m, s):
    """Event and product-term coefficients with logit and probit links; same minimum cell sizes as the main analysis."""
    x = d.copy()
    x['y'], x['M'], x['S'] = x[outcome], x[m], x[s]
    x = x.dropna(subset=['y', 'M', 'S'])
    n11 = int(((x.M == 1) & (x.S == 1)).sum())
    if x.S.sum() < 30 or x.M.sum() < 30 or x.y.sum() < 30 or n11 < 15:
        return None
    row = {'design': design, 'cohort': cohort, 'marker': m, 'event': s, 'n': int(len(x)), 'n_marker_event': n11}
    for link in LINKS:
        try:
            r, _X, _fam = A.fit('y ~ M*S + ' + A.COV, x, link)
        except Exception:  # noqa: BLE001  (a cell that does not converge is dropped, as in the main analysis)
            return None
        row.update({f'{link}_bS': float(r.params['S']), f'{link}_bS_se': float(r.bse['S']),
                    f'{link}_bMS': float(r.params['M:S']), f'{link}_bMS_se': float(r.bse['M:S'])})
    return row


def _refit(frames, st):
    cells = []
    for c, d in frames.items():
        for design, sub, outc in (('A_main', d, 'adl_next'), ('D_lag_free', d[d.adl_next == 0], 'adl_t2')):
            for m in CAP + ['frail_fi']:
                if m not in sub or sub[m].notna().sum() < 500:
                    continue
                for s in EV:
                    if s not in sub or sub[s].notna().sum() < 500:
                        continue
                    r = _fit_cell(sub, c, design, outc, m, s)
                    if r:
                        cells.append(r)
            nfit = sum(1 for z in cells if z['cohort'] == c and z['design'] == design)
            st.log(f'   {c} {design}: {nfit} cells fitted')
    return pd.DataFrame(cells)


def _reproduction(cf, agg, st, tol=1e-6):
    n_ref = int(agg.cohort.isin(('HRS', 'CHARLS')).sum())
    m0 = cf[(cf.design == 'A_main') & cf.marker.isin(CAP)].merge(agg, on=['cohort', 'marker', 'event'],
                                                                  suffixes=('', '_sub'))
    diffs = {col: float((m0[col] - m0[col + '_sub']).abs().max())
             for col in ('logit_bMS', 'probit_bMS', 'logit_bS', 'probit_bS')}
    st.res['reproduction'] = {'matched': int(len(m0)), 'submitted': n_ref, 'max_abs_diff': diffs}
    st.log(f'   reproduction of submitted HRS+CHARLS cells: matched {len(m0)} of {n_ref}; max |diff|',
           {k: f'{v:.1e}' for k, v in diffs.items()})
    ok = bool(len(m0) == n_ref and n_ref > 0 and all(np.isfinite(v) and v <= tol for v in diffs.values()))
    st.log(f"   -> {'ok' if ok else 'NOT REPRODUCED'}")
    return {'ok': ok, 'matched': int(len(m0)), 'submitted': n_ref, 'max_abs_diff': diffs}


def _refit_sets(cf, st):
    for design in ('A_main', 'D_lag_free'):
        for scope in (('HRS',), ('CHARLS',), ('HRS', 'CHARLS')):
            lab = '+'.join(scope)
            sub = cf[(cf.design == design) & cf.marker.isin(CAP) & cf.cohort.isin(scope)]
            _run_set(st, f'B {design} {lab} capacity', sub)
        fi = cf[(cf.design == design) & (cf.marker == 'frail_fi')]
        for link in LINKS:
            _report(st, f'B {design} HRS+CHARLS frailty index | one-stage', link, fi)


# ---------------------------------------------------------------- C. hybrid set and summary
def _hybrid(agg, cf, st):
    st.log('\n== C. Hybrid: lagged cells for HRS and CHARLS, submitted cells for ELSA, SHARE, KLoSA, MHAS')
    hyb = pd.concat([agg[~agg.cohort.isin(['HRS', 'CHARLS'])][['cohort', 'marker', 'event'] + NEED],
                     cf[(cf.design == 'D_lag_free') & cf.marker.isin(CAP)][['cohort', 'marker', 'event'] + NEED]],
                    ignore_index=True)
    _run_set(st, 'C hybrid six cohorts', hyb)


def _summary(st):
    st.log('\n== Summary: upper 95% limit of the relative latent impact R (capacity measures unless stated); '
           'amp = (upper - 1) x 100%')
    up = pd.DataFrame(st.up)
    for col in HI_COLS:
        up['amp_' + col[5:] + '_pct'] = 100 * (up[col] - 1)
    st.log(up.round(3).to_string(index=False))
    over = up[(up[HI_COLS].max(axis=1) > AMP_LIMIT) & ~up.analysis.str.contains('frailty|without')]
    st.log(f'\nAnalyses whose upper limit exceeds {AMP_LIMIT} (excluding leave-one-out and frailty rows):')
    st.log(over[['analysis', 'link', 'k', 'R'] + HI_COLS].round(3).to_string(index=False) if len(over) else '   none')
    return up, over


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    st = _State(log or C.Log(NAME))
    agg = _submitted(st)
    _dependence(st)
    cf = _refit(_frames(st), st)
    rep = _reproduction(cf, agg, st)
    _refit_sets(cf, st)
    _hybrid(agg, cf, st)
    up, over = _summary(st)

    written = C.save(NAME, st.log, st.res, {'cells': cf, 'summary': up})
    main = st.res['bounds']['A six cohorts, submitted cells | one-stage']
    headline = {'six_cohorts_one_stage': {lk: {'R': main[lk]['normal']['R'],
                                               'R_hi_hksj': main[lk]['hksj']['R'][2]} for lk in LINKS},
                'amplification_limit': AMP_LIMIT,
                'analyses_exceeding_limit': over[['analysis', 'link'] + HI_COLS].to_dict(orient='records')}
    return {'check': NAME, 'title': 'Upper bound on amplification of the latent event effect',
            'files': written, 'reproduction': rep, 'headline': headline, 'elapsed_s': st.log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
