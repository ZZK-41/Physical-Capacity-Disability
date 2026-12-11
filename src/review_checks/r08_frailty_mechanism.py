"""Review check r08. Why is the ratio of event odds ratios below 1 for the frailty index (0.70)?

Already shown: not odds-ratio compression (risk-ratio scale 0.71 vs 0.73), not marker strength as such
(meta-regression), about half removed by the lagged design (r02). Remaining hypothesis: the index contains mobility
and IADL items that sit close to the ADL threshold. Checks:
  A. HRS (the only cache with item-level data): rebuild the index (must reproduce the index of the analytic frame),
     then a reduced index (conditions, self-rated health, BMI, depressive symptoms, recall; no mobility or IADL
     items), the index without the chair item, and a function-items-only index. Each is cut at the prevalence of
     the main frailty definition so that prevalence does not drive the comparison. The 'full_submitted' variant uses
     the main definition and must reproduce the HRS frailty-index cells of interaction_cells.csv.
  B. All cohorts with the index: frailty and low grip (and slow gait where measured) product terms in one model,
     with the single-marker model on the same rows for comparison.
The item lists of analysis_core (CONDS, FI_ITEMS) are changed only inside each index rebuild and restored after it.
No random numbers are used.

Inputs : analytic frames of all cohorts (analysis_core.load_all); cache rand_core.pkl;
         results/tables/interaction_cells.csv
Outputs: results/review/r08_frailty_mechanism.{txt,json}, r08_frailty_mechanism_cells.csv (aggregate statistics)
Run    : from src/, python -m review_checks.r08_frailty_mechanism (or through s15_review_checks.py)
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
NAME = 'r08_frailty_mechanism'
EV = C.EV
MUTUAL = (('frailty + low grip', ['low_grip'], ['HRS', 'CHARLS', 'ELSA', 'SHARE', 'MHAS']),
          ('frailty + low grip + slow gait', ['low_grip', 'slow_gait'], ['HRS', 'CHARLS', 'ELSA']))


# ---------------------------------------------------------------- helpers
def _pooled(b, se, lab):
    """DerSimonian-Laird pooling (no tau2 in the output, as in the original check)."""
    if len(b) < 2:
        return None
    p = A.pool(b, se, lab)
    return {'k': p['k'], 'ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'I2': p['I2_pct']}


def _fi_variant(rd, d, conds, items, min_n):
    """Frailty index from the given condition and function items, plus BMI, depressive symptoms and recall."""
    with C.swap_attr(A, CONDS=list(conds), FI_ITEMS=list(items)):
        s, n = A.fi_from(rd, 'hhidpn', d.pid.values, d.wave.values)
    s = s + ((d.bmi < 18.5) | (d.bmi >= 35)).astype(float).where(d.bmi.notna(), 0).values
    n = n + d.bmi.notna().astype(int).values
    dq, rq = d.dep.quantile(0.8), d.recall.quantile(0.2)
    dep_def = np.where(d.dep.notna(), (d.dep >= dq).astype(float), np.nan)
    rec_def = np.where(d.recall.notna(), (d.recall <= rq).astype(float), np.nan)
    s = s + np.nan_to_num(dep_def) + np.nan_to_num(rec_def)
    n = n + (~np.isnan(dep_def)).astype(int) + (~np.isnan(rec_def)).astype(int)
    return np.where(n >= min_n, s / np.where(n > 0, n, 1), np.nan)


def _fit_marker(d, cohort, label, marker, cells):
    rows = []
    for s in EV:
        if s not in d or d[s].notna().sum() < 500:
            continue
        r = A.cell(d, cohort, 'adl_next', marker, s)
        if r and 'ratio' in r.get('logit', {}):
            lg = r['logit']
            rows.append(r)
            cells.append({'analysis': label, 'cohort': cohort, 'event': s, 'n': r['n'], 'n_marker': r['n_marker'],
                          'n_marker_event': r['n_marker_shock'], 'coef': lg['int_coef'], 'se': lg['int_se'],
                          'ratio': lg['ratio'], 'lo': lg['lo'], 'hi': lg['hi'], 'marker_OR': lg['marker_OR_main'],
                          'AI_obs_pp': 100 * lg['AI_obs'], 'AI_pred_pp': 100 * lg['AI_pred']})
    return rows


# ---------------------------------------------------------------- A. HRS index variants
def _hrs_variants(data, res, cells, log, tol=1e-9):
    h = data['HRS'].copy()
    rd = C.cache_pickle('rand_core.pkl')
    conds0, items0 = list(A.CONDS), list(A.FI_ITEMS)
    full = _fi_variant(rd, h, conds0, items0, 15)
    ok = ~np.isnan(full) & h.fi.notna().values
    rep = {'n_compared': int(ok.sum()), 'max_abs_diff': float(np.nanmax(np.abs(full[ok] - h.fi.values[ok]))),
           'missing_mismatch': int((np.isnan(full) != h.fi.isna().values).sum())}
    res['reproduction_fi'] = rep
    log('== A. HRS frailty-index variants; reproduction of the submitted index:', rep)
    fi_ok = bool(rep['n_compared'] > 0 and rep['max_abs_diff'] <= tol and rep['missing_mismatch'] == 0)
    log(f"   -> index {'ok' if fi_ok else 'NOT REPRODUCED'}")
    prev = float(h.frail_fi.mean())
    log(f'   prevalence of the submitted definition (index >=0.25): {prev:.3f}')

    variants = {'full_submitted': (None, None, None),
                'reduced_no_function_items': (conds0, [], 9),
                'without_chair_item': (conds0, [i for i in items0 if i != 'chaira'], 15),
                'function_items_only': ([], items0, 12)}
    full_rows = []
    for vn, (cn, it, mn) in variants.items():
        x = h.copy()
        if cn is None:
            x['fv'] = x.frail_fi
            score = x.fi.values
        else:
            score = _fi_variant(rd, x, cn, it, mn)
            cut = float(np.nanquantile(score, 1 - prev))
            x['fv'] = np.where(np.isnan(score), np.nan, (score >= cut).astype(float))
        agree = float(np.nanmean(x.fv.values[ok] == h.frail_fi.values[ok]))
        rho = float(pd.Series(score).corr(h.fi.reset_index(drop=True), method='spearman'))
        rows = _fit_marker(x, 'HRS', 'HRS_' + vn, 'fv', cells)
        if cn is None:
            full_rows = rows
        p = _pooled([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows],
                    [r['shock'] for r in rows])
        mor = float(np.median([r['logit']['marker_OR_main'] for r in rows])) if rows else np.nan
        risk0 = float(x.loc[(x.fv == 1), 'adl_next'].mean())
        res['hrs_variants'][vn] = {'pooled': p, 'prevalence': float(np.nanmean(x.fv)),
                                   'agreement_with_submitted': agree, 'spearman_with_submitted_index': rho,
                                   'median_marker_OR': mor, 'new_adl_if_frail': risk0}
        log(f'   {vn:27s} prevalence {np.nanmean(x.fv):.3f}, agreement {agree:.3f}, rho {rho:.2f}, marker OR '
            f'{mor:.2f}, new ADL if frail {risk0:.3f} | ratio {C.fmt(p)}')

    ic = C.table('interaction_cells.csv')
    ref = ic[(ic.cohort == 'HRS') & (ic.outcome == 'adl_next') & (ic.capacity_measure == 'frail_fi')
             & ic.event.isin(EV)].set_index('event').logit_interaction_coef.to_dict()
    ours = {r['shock']: r['logit']['int_coef'] for r in full_rows}
    rep_cells = C.check_reproduction(log, 'HRS frailty index, full_submitted vs interaction_cells.csv', ref, ours)
    return {'ok': bool(fi_ok and rep_cells['ok']), 'index': dict(rep, ok=fi_ok), 'cells': rep_cells}


# ---------------------------------------------------------------- B. mutual adjustment
def _mutual(d, cohort, others, log):
    out = []
    for s in EV:
        if s not in d or d[s].notna().sum() < 500:
            continue
        x = d.dropna(subset=['adl_next', s, 'frail_fi'] + others).copy()
        x['y'], x['S'], x['F'] = x.adl_next, x[s], x.frail_fi
        if x.S.sum() < 30 or x.y.sum() < 30 or ((x.F == 1) & (x.S == 1)).sum() < 15:
            continue
        terms = ' + '.join(f'S*{o}' for o in others)
        try:
            r1, _, _ = A.fit('y ~ S*F + ' + A.COV, x, 'logit')
            r2, _, _ = A.fit(f'y ~ S*F + {terms} + ' + A.COV, x, 'logit')
        except Exception as e:  # noqa: BLE001  (logged; the cell is left out)
            log(f'   {cohort} {s}: failed ({str(e)[:80]})')
            continue
        row = {'cohort': cohort, 'event': s, 'n': int(len(x)), 'single_F': float(r1.params['S:F']),
               'single_F_se': float(r1.bse['S:F']), 'adj_F': float(r2.params['S:F']), 'adj_F_se': float(r2.bse['S:F'])}
        for o in others:
            row[f'adj_{o}'], row[f'adj_{o}_se'] = float(r2.params[f'S:{o}']), float(r2.bse[f'S:{o}'])
        out.append(row)
    return out


def _mutual_all(data, res, log):
    log('\n== B. Frailty and capacity product terms in one model (same rows for single-marker comparison)')
    for label, others, cohorts in MUTUAL:
        rows = []
        for c in cohorts:
            d = data[c]
            if d.frail_fi.notna().sum() < 500 or any(o not in d or d[o].notna().sum() < 500 for o in others):
                continue
            rows += _mutual(d, c, others, log)
        lab = [r['cohort'] for r in rows]
        out = {'k': len(rows),
               'single_F': _pooled([r['single_F'] for r in rows], [r['single_F_se'] for r in rows], lab),
               'adj_F': _pooled([r['adj_F'] for r in rows], [r['adj_F_se'] for r in rows], lab)}
        for o in others:
            out['adj_' + o] = _pooled([r[f'adj_{o}'] for r in rows], [r[f'adj_{o}_se'] for r in rows], lab)
        res['mutual'][label] = {'pooled': out, 'cells': rows}
        log(f'-- {label}: {len(rows)} cohort-event cells')
        log(f'   frailty, single-marker model, same rows: {C.fmt(out["single_F"])}')
        log(f'   frailty, mutually adjusted            : {C.fmt(out["adj_F"])}')
        for o in others:
            log(f'   {o:9s}, mutually adjusted            : {C.fmt(out["adj_" + o])}')


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    log = log or C.Log(NAME)
    data = A.load_all()
    res, cells = {'hrs_variants': {}, 'mutual': {}}, []
    rep = _hrs_variants(data, res, cells, log)
    _mutual_all(data, res, log)

    written = C.save(NAME, log, res, {'cells': cells})
    headline = {'hrs_variants': {vn: v['pooled'] for vn, v in res['hrs_variants'].items()},
                'mutual': {lab: {k: v for k, v in m['pooled'].items() if k != 'k'} for lab, m in res['mutual'].items()}}
    return {'check': NAME, 'title': 'Frailty-index result: index items and mutual adjustment',
            'files': written, 'reproduction': rep, 'headline': headline, 'elapsed_s': log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
