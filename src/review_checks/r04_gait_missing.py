"""Review check r04. People without a gait-speed measurement, who are excluded from the HRS and CHARLS samples.

The loaders of the main analysis keep only person-waves with gait speed measured. Here the samples are rebuilt with
the same loaders, but with person-waves lacking gait speed kept, and the main interaction model is refitted:
  G0  rebuild of the main sample (must reproduce the HRS and CHARLS cells of interaction_cells.csv)
  G1  gait-missing people in the gait module added back (gait still missing; other measures used as observed)
  G2  G1 + harmonised gait code 'n' (not able / not completed) counted as slow gait
  G3  G2 + non-completers of the other tests counted as low capacity (definition V1 of check r03)
Each variant is pooled with the cells of the other four cohorts from interaction_cells.csv.

How missing gait is kept: inside the sample build only, pd.read_pickle is wrapped so that missing gait speed gets a
sentinel value (HRS -1 m/s, CHARLS a walking time giving 2.5e-7 m/s) that passes the loaders' filter; the sentinel
is set back to missing straight after the build. Items that the loaders read from the harmonised source files (HRS
joint replacement, CHARLS frailty-index items) are read when those files are configured and otherwise left missing
(see common.raw_or_skip); none of them enters the capacity-measure cells, which G0 confirms.

Inputs : cache hrs_panel.pkl, hcharls.pkl, hhrs_pm.pkl; results/tables/interaction_cells.csv
Outputs: results/review/r04_gait_missing.{txt,json}, r04_gait_missing_cells.csv (aggregate statistics only)
Run    : from src/, python -m review_checks.r04_gait_missing (or through s15_review_checks.py)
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
NAME = 'r04_gait_missing'
CAP, EV = C.CAP, C.EV

DESC = {'G0': 'rebuild of the submitted sample',
        'G1': 'gait-missing people in the module added back (gait still missing)',
        'G2': 'G1 + gait code n counted as slow gait',
        'G3': 'G2 + non-completers as low capacity (planned definition)'}

GAIT_SENTINEL_MAX = 1e-5      # any gait speed below this value is a sentinel set during the build


# ---------------------------------------------------------------- sample build with missing gait kept
def _fill_gait(name, x):
    """Transform for C.wrapped_read_pickle: sentinel for missing gait speed, so that the loaders keep the row."""
    if name == 'hrs_panel.pkl':
        x = x.copy()
        x['gait'] = x['gait'].where(x['gait'].notna(), -1.0)
        return x
    if name == 'hcharls.pkl':
        x = x.copy()
        for w in (1, 2, 3):
            c = f'r{w}wspeed'
            v = pd.to_numeric(x[c], errors='coerce')
            x[c] = np.where(v > 0, v, 1e7).astype(float)        # walking time 1e7 s -> gait 2.5e-7 m/s
        return x
    return None


def _build(srcs):
    with C.wrapped_read_pickle(_fill_gait):
        fr = {'HRS': A.hrs(), 'CHARLS': A.charls()}
    for c, d in fr.items():
        d['gait_missing'] = (d.gait < GAIT_SENTINEL_MAX).values
        d.loc[d.gait_missing, 'gait'] = np.nan
        d['gcode'] = C.raw_code(srcs[c], C.key(d.pid), d.wave.values.astype(int), 'wspeed')
    return fr


def _describe(full, log, res):
    for c, d in full.items():
        g = d[d.gait_missing].groupby('gcode').adl_next.agg(n='size', with_outcome='count', new_adl='mean')
        log(f'--- {c}: built {len(d)} ADL-free person-waves, gait missing {int(d.gait_missing.sum())}; '
            f'new ADL with gait measured {d.loc[~d.gait_missing, "adl_next"].mean():.3f}')
        log(g.sort_values('n', ascending=False).head(8).round(3).to_string())
        res[f'gait_missing_{c}'] = g.round(4).to_dict(orient='index')


# ---------------------------------------------------------------- variants
def _recode_v1(x, c, src):
    """Definition V1 of check r03: 'n' codes, 0 kg grip, chair rise not completed or >60 s -> low capacity."""
    ids, wv = C.key(x.pid), x.wave.values.astype(int)
    semi, grip = C.raw_code(src, ids, wv, 'semidone'), C.raw_code(src, ids, wv, 'gripsum')
    n = {}
    m = x.semi_fail.isna().values & (semi == 'n')
    x['semi_fail'] = np.where(m, 1.0, x.semi_fail.values)
    n['semi_fail'] = int(m.sum())
    m = x.low_grip.isna().values & np.isin(grip, ['n', '0'])
    x['low_grip'] = np.where(m, 1.0, x.low_grip.values)
    n['low_grip'] = int(m.sum())
    if c == 'CHARLS' and 'chair_slow' in x:
        comp = C.raw_code(src, ids, wv, 'chr5comp')
        sec = pd.to_numeric(pd.Series(C.raw_code(src, ids, wv, 'chr5sec')), errors='coerce').values
        m = x.chair_slow.isna().values & ((comp == '0') | (sec > 60))
        x['chair_slow'] = np.where(m, 1.0, x.chair_slow.values)
        n['chair_slow'] = int(m.sum())
    return n


def _frame(full, srcs, c, v):
    d = full[c]
    keep = ~d.gait_missing if v == 'G0' else (~d.gait_missing | (d.gcode != 's'))
    x = A.prep(d[keep].copy())
    info = {'person_waves': int(len(x)), 'added': int(x.gait_missing.sum()),
            'grip_tertile_cut': {int(k): round(float(q), 2) for k, q in x.groupby('female').grip.quantile(1 / 3).items()}}
    if v in ('G2', 'G3'):
        m = x.gait_missing.values & (x.gcode.values == 'n')
        x['slow_gait'] = np.where(m, 1.0, x.slow_gait.values)
        info['gait_n_as_slow'] = int(m.sum())
        info['gait_n_new_adl'] = float(np.nanmean(x.adl_next.values[m])) if m.any() else None
    if v == 'G3':
        info['v1_recoded'] = _recode_v1(x, c, srcs[c])
    return x, info


def _variants(full, srcs, cells, log):
    ic = C.table('interaction_cells.csv')
    ic = ic[(ic.outcome == 'adl_next') & ic.capacity_measure.isin(CAP) & ic.event.isin(EV)]
    other = ic[~ic.cohort.isin(['HRS', 'CHARLS'])]
    res, rep = {}, {}
    for v, desc in DESC.items():
        log.section(f'{v}: {desc}')
        rv = res[v] = {'description': desc, 'info': {}, 'by_cohort': {}, 'by_marker': {}}
        allrows = []
        for c in ('HRS', 'CHARLS'):
            x, info = _frame(full, srcs, c, v)
            rv['info'][c] = info
            log(f'{c}:', info)
            rows = C.fit_cells(x, c, v, sink=cells)
            allrows += rows
            rv['by_cohort'][c] = C.pool_rows(rows)
            log(f'{c} pooled ({len(rows)} cells):', C.fmt(rv['by_cohort'][c]))
            if v == 'G0':
                ref = ic[ic.cohort == c].set_index(['capacity_measure', 'event']).logit_interaction_coef.to_dict()
                ours = {(r['marker'], r['shock']): r['logit']['int_coef'] for r in rows}
                rep[c] = C.check_reproduction(log, f'{c}, G0 vs interaction_cells.csv', ref, ours)
                rv['reproduction_' + c] = rep[c]['max_abs_diff']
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


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    log = log or C.Log(NAME)
    srcs = {'HRS': C.indexed('hhrs_pm.pkl', 'hhidpn'), 'CHARLS': C.indexed('hcharls.pkl', 'ID')}
    res, cells = {'variants': {}}, []
    with C.raw_or_skip(log) as skipped:
        full = _build(srcs)
        _describe(full, log, res)
        res['variants'], rep = _variants(full, srcs, cells, log)

    log.section('Summary (six cohorts, four capacity measures)')
    for v in DESC:
        r = res['variants'][v]
        log(f"{v}: all {C.fmt(r['all'])} | HRS {C.fmt(r['by_cohort']['HRS'])} | CHARLS {C.fmt(r['by_cohort']['CHARLS'])}")

    written = C.save(NAME, log, res, {'cells': cells})
    return {'check': NAME, 'title': 'People without a gait-speed measurement (HRS, CHARLS)',
            'files': written,
            'reproduction': {'ok': bool(rep) and all(x['ok'] for x in rep.values()), 'by_cohort': rep},
            'raw_files_skipped': list(skipped),
            'headline': {v: {'all': res['variants'][v]['all'], 'HRS': res['variants'][v]['by_cohort']['HRS'],
                             'CHARLS': res['variants'][v]['by_cohort']['CHARLS']} for v in DESC},
            'elapsed_s': log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
