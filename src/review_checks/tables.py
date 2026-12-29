"""Appendix tables S14-S21 (supplementary appendix, section 9) from the outputs of the review checks.

Each table is written as one long-format CSV, results/tables/review_S<n>_<name>.csv, with one row per value:
  table, section, row, column   position of the value in the appendix table
  estimate, ci_low, ci_high     point estimate and 95% CI (ratio scale for ratios; kg, % or counts otherwise)
  k, I2                         number of pooled estimates and I2 (%), where the value is pooled
  display                       the value as printed in the appendix (mid-line decimal point, en dash, true minus)
  source                        check and result key the value comes from (results/review/<check>.json)
Values are read from the JSON outputs of checks r02-r08. The only new computation is the relative latent impact
within each cohort for table S16 (one-stage DerSimonian-Laird over the cohort's cells, as in check r05); for HRS and
CHARLS it is checked against the values that r05 obtains from the refitted cells. Table S21 pools the survivor-bound
cells of s05 by event, cohort and capacity measure (SE of each log ratio recovered from its 95% CI); pooling all cells
the same way is checked against the pooled estimate of s05.

Inputs : results/review/r02-r08 *.json; results/tables/interaction_cells.csv, shield_cells.csv;
         results/robustness_capacity.json (s05), results/frailty_index_checks.json (s06)
Outputs: results/tables/review_S14_temporal_order.csv ... review_S21_survivor_bound.csv
Run    : from src/, python -m review_checks.tables (s15_review_checks.py calls it after the checks)
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from review_checks import common as C  # noqa: E402
from review_checks import r05_amplification_bound as R5  # noqa: E402

CHECKS = ['r02_temporal_order', 'r03_test_noncompletion', 'r04_gait_missing', 'r05_amplification_bound',
          'r06_event_severity', 'r07_grip_change', 'r08_frailty_mechanism']
COLS = ['table', 'section', 'row', 'column', 'estimate', 'ci_low', 'ci_high', 'k', 'I2', 'display', 'source']
COHORTS = ['HRS', 'CHARLS', 'ELSA', 'SHARE', 'KLoSA', 'MHAS']
MEASURE = {'capacity': 'All four capacity measures', 'low_grip': 'Low grip strength', 'slow_gait': 'Slow gait speed',
           'semi_fail': 'Failed semi-tandem stand', 'chair_slow': 'Slow chair rise', 'frail_fi': 'Frailty index >=0.25'}
EVENT = {'S_hosp': 'Hospital admission', 'S_newdx': 'New major disease', 'S_stroke': 'Incident stroke',
         'S_cancer': 'Incident cancer', 'S_hipfx': 'Hip fracture', 'S_fallinj': 'Injurious fall'}
ONE_STAGE = 'A six cohorts, submitted cells | one-stage'
TWO_STAGE = 'A six cohorts, submitted cells | two-stage'
HYBRID1, HYBRID2 = 'C hybrid six cohorts | one-stage', 'C hybrid six cohorts | two-stage'
TOL = 1e-9


# ---------------------------------------------------------------- formatting
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def dec(x, nd=2):
    """Display convention for historical step-15 tables with mid-line decimal point, true minus sign, no negative zero."""
    x = _f(x)
    if np.isnan(x):
        return ''
    if abs(x) < 0.5 * 10 ** -nd:
        x = 0.0
    return f'{x:.{nd}f}'.replace('-', '−').replace('.', '·')


def ci_text(est, lo, hi, nd=2):
    """'0.96 (0.92-1.00)' with an en dash, or '-0.14 to 0.14' when a limit is negative."""
    est, lo, hi = _f(est), _f(lo), _f(hi)
    if np.isnan(est):
        return ''
    if np.isnan(lo) or np.isnan(hi):
        return dec(est, nd)
    sep = ' to ' if min(round(lo, nd), round(hi, nd)) < 0 else '–'
    return f'{dec(est, nd)} ({dec(lo, nd)}{sep}{dec(hi, nd)})'


class _Table:
    def __init__(self, num, name):
        self.num, self.name, self.rows = num, name, []

    def add(self, section, row, column, est=None, lo=None, hi=None, k=None, i2=None, source='', nd=2, display=None):
        self.rows.append({'table': f'S{self.num}', 'section': section, 'row': row, 'column': column,
                          'estimate': _f(est), 'ci_low': _f(lo), 'ci_high': _f(hi), 'k': _f(k), 'I2': _f(i2),
                          'display': ci_text(est, lo, hi, nd) if display is None else display, 'source': source})

    def ratio(self, section, row, column, p, source, est='ratio', nd=2):
        """Pooled estimate from a check ({'ratio' or 'est', 'lo', 'hi', 'k', 'I2'}); None gives 'not estimable'."""
        if not p:
            self.add(section, row, column, source=source, display='not estimable')
        else:
            self.add(section, row, column, p.get(est), p.get('lo'), p.get('hi'), p.get('k'), p.get('I2'), source, nd)

    def count(self, section, row, column, n, source):
        self.add(section, row, column, n, source=source, display='' if n is None else str(int(n)))

    def frame(self):
        return pd.DataFrame(self.rows, columns=COLS)


# ---------------------------------------------------------------- r05 bounds
def _ror(b, label, kind='normal'):
    """Pooled ratio of odds ratios (logit product term) of one r05 analysis."""
    x = b.get(label, {}).get('logit')
    if not x:
        return None
    e = x[kind]['exp_bMS']
    return {'ratio': e[0], 'lo': e[1], 'hi': e[2], 'k': x['k'], 'I2': x['I2']}


def _rli(b, label, link, kind='normal'):
    """Relative latent impact R of one r05 analysis."""
    x = b.get(label, {}).get(link)
    if not x:
        return None
    r = x[kind]['R']
    return {'ratio': r[0], 'lo': r[1], 'hi': r[2], 'k': x['k'], 'I2': x['I2']}


def _by_cohort(b):
    """Ratio of odds ratios and R within each cohort, from the main-analysis cells; HRS and CHARLS are compared with
    the r05 values from the refitted cells."""
    agg = R5.aggregate_cells().dropna(subset=R5.NEED)
    out, diffs = {}, {}
    present = [c for c in COHORTS if c in set(agg.cohort)] + sorted(set(agg.cohort) - set(COHORTS))
    for c in present:
        g = agg[agg.cohort == c]
        for link in R5.LINKS:
            pms = R5._dl(g[f'{link}_bMS'], g[f'{link}_bMS_se'])
            ps = R5._dl(g[f'{link}_bS'], g[f'{link}_bS_se'])
            h = 1.96 * pms['se']
            rr = [1 + (pms['est'] + d) / ps['est'] for d in (0.0, -h, h)]
            out[(c, link)] = {'ratio': rr[0], 'lo': rr[1], 'hi': rr[2], 'k': pms['k'], 'I2': pms['I2']}
            if link == 'logit':
                out[(c, 'ror')] = {'ratio': float(np.exp(pms['est'])), 'lo': float(np.exp(pms['est'] - h)),
                                   'hi': float(np.exp(pms['est'] + h)), 'k': pms['k'], 'I2': pms['I2']}
            ref = b.get(f'B A_main {c} capacity | one-stage', {}).get(link)
            if ref:
                diffs[f'{c} {link}'] = float(np.max(np.abs(np.asarray(ref['normal']['R'], float) - np.asarray(rr))))
    return present, out, diffs


# ---------------------------------------------------------------- tables
def s14(J):
    t = _Table(14, 'temporal_order')
    r2, r3, b = J['r02_temporal_order'], J['r03_test_noncompletion'], J['r05_amplification_bound']['bounds']
    sec, groups = 'Ratio of event odds ratios by design', (('capacity', 'Capacity measures'),
                                                          ('frailty_index', 'Frailty index'))
    for key, lab in (('A_main', 'HRS A: main design (new ADL difficulty at t+1)'),
                     ('B_main_same_people', 'HRS B: main design, ADL status known at t+2'),
                     ('C_lag_any', 'HRS C: ADL difficulty at t+2, any status at t+1'),
                     ('D_lag_free', 'HRS D: free of ADL difficulty at t+1, new difficulty at t+2'),
                     ('E_lag_free_adj', 'HRS E: as D, adjusted for admission between t+1 and t+2')):
        for g, col in groups:
            t.ratio(sec, lab, col, r2[key][g], f'r02 {key}/{g}')
    for key, lab in (('A_main', 'CHARLS A: main design'),
                     ('B_main_same_people', 'CHARLS B: main design, ADL status known at t+2'),
                     ('D_lag_free', 'CHARLS D: free of ADL difficulty at t+1, new difficulty at t+2')):
        for g, col in groups:
            t.ratio(sec, lab, col, r3['charls_lag'][key][g], f'r03 charls_lag/{key}/{g}')
    for g, col in groups:
        lbl = f"B A_main HRS+CHARLS {'capacity' if g == 'capacity' else 'frailty index'} | one-stage"
        t.ratio(sec, 'HRS + CHARLS: main design', col, _ror(b, lbl), f'r05 bounds/{lbl}/logit')
    for g, col in groups:
        t.ratio(sec, 'HRS + CHARLS: design D', col, r3['two_cohort_lag'][g], f'r03 two_cohort_lag/{g}')
    t.ratio(sec, 'Six cohorts: design D cells for HRS and CHARLS', 'Capacity measures', _ror(b, HYBRID1),
            f'r05 bounds/{HYBRID1}/logit')
    for m in C.CAP:
        t.ratio('HRS design D by capacity measure (exploratory)', MEASURE[m], 'Ratio of event odds ratios',
                r2['D_lag_free']['by_marker'].get(m), f'r02 D_lag_free/by_marker/{m}')
    sec = 'HRS: new ADL difficulty already reported at the interview recording the event (%)'
    for s, row in r2['cooccurrence'].items():
        t.count(sec, EVENT.get(s, s), 'People with the event', row.get('n_event'), f'r02 cooccurrence/{s}/n_event')
        for kk, v in row.items():
            if kk != 'n_event':
                col = 'All with the event' if kk == 'adl_next_all' else kk
                t.add(sec, EVENT.get(s, s), col, 100 * _f(v), nd=1, source=f'r02 cooccurrence/{s}/{kk}')
    return t


def s15(J):
    t = _Table(15, 'noncompletion_gait')
    r3, r4 = J['r03_test_noncompletion'], J['r04_gait_missing']
    variants = ((r3, 'r03', 'V0_main', 'Main analysis'),
                (r3, 'r03', 'V1_unable', 'V1: code n, 0 kg grip, chair rise not completed or >60 s counted as low'),
                (r3, 'r03', 'V2_unable_or_x', 'V2: V1 plus code x counted as low'),
                (r3, 'r03', 'V3_all_missing_low', 'V3: every missing value counted as low'),
                (r4, 'r04', 'G1', 'G1: people without gait speed added back'),
                (r4, 'r04', 'G2', 'G2: G1 plus unable to walk the course counted as slow gait'),
                (r4, 'r04', 'G3', 'G3: G2 plus V1'))
    sec = 'Ratio of event odds ratios'
    for res, chk, vn, lab in variants:
        v, src = res['variants'][vn], f'{chk} variants/{vn}'
        t.ratio(sec, lab, 'Six cohorts, four capacity measures', v['all'], src + '/all')
        for c in ('HRS', 'CHARLS'):
            t.ratio(sec, lab, f'{c}, four capacity measures', v['by_cohort'].get(c), f'{src}/by_cohort/{c}')
        for m in C.CAP:
            t.ratio(sec, lab, f'Six cohorts, {MEASURE[m].lower()}', v['by_marker'].get(m), f'{src}/by_marker/{m}')
    sec = 'Person-waves recoded or added'
    for vn in ('V1_unable', 'V2_unable_or_x', 'V3_all_missing_low'):
        for c, info in r3['variants'][vn]['recoded'].items():
            for m, x in info.items():
                t.count(sec, vn, f'{c}, {MEASURE[m].lower()} recoded', x['recoded'], f'r03 variants/{vn}/recoded/{c}/{m}')
    for vn in ('G1', 'G2', 'G3'):
        for c, info in r4['variants'][vn]['info'].items():
            t.count(sec, vn, f'{c}, added without gait speed', info['added'], f'r04 variants/{vn}/info/{c}/added')
            if 'gait_n_as_slow' in info:
                t.count(sec, vn, f'{c}, unable to walk counted as slow', info['gait_n_as_slow'],
                        f'r04 variants/{vn}/info/{c}/gait_n_as_slow')
            for m, n in info.get('v1_recoded', {}).items():
                t.count(sec, vn, f'{c}, {MEASURE[m].lower()} recoded', n, f'r04 variants/{vn}/info/{c}/v1_recoded/{m}')
    return t


def s16(J):
    t = _Table(16, 'two_stage_by_cohort')
    b = J['r05_amplification_bound']['bounds']
    sec = 'Two-stage pooling (Hartung-Knapp-Sidik-Jonkman 95% CI)'
    rows = [('Six cohorts', TWO_STAGE)] + [(f'Without {c}', f'A without {c} | two-stage') for c in COHORTS]
    for lab, lbl in rows:
        if lbl not in b:
            continue
        t.ratio(sec, lab, 'Ratio of odds ratios', _ror(b, lbl, 'hksj'), f'r05 bounds/{lbl}/logit/hksj')
        for link in R5.LINKS:
            t.ratio(sec, lab, f'Relative latent impact, {link}', _rli(b, lbl, link, 'hksj'),
                    f'r05 bounds/{lbl}/{link}/hksj')
    present, byc, diffs = _by_cohort(b)
    sec = 'Within each cohort (one-stage DerSimonian-Laird, 95% CI)'
    src = 'computed from interaction_cells.csv and shield_cells.csv'
    for c in present:
        t.ratio(sec, c, 'Ratio of odds ratios', byc[(c, 'ror')], src)
        for link in R5.LINKS:
            t.ratio(sec, c, f'Relative latent impact, {link}', byc[(c, link)], src)
    return t, {'compared_with': 'r05 refitted HRS and CHARLS cells (within-cohort R)', 'diffs': diffs,
               'ok': bool(diffs) and all(v <= TOL for v in diffs.values())}


def s17(J):
    t = _Table(17, 'amplification_upper_limits')
    r5 = J['r05_amplification_bound']
    b, dep = r5['bounds'], r5['dependence']
    sec = 'Upper 95% limit of the relative latent impact, four capacity measures'

    def bound_row(lab, lbl, kind):
        for link in R5.LINKS:
            p = _rli(b, lbl, link, kind)
            if p:
                t.add(sec, lab, link, p['ratio'], p['lo'], p['hi'], p['k'], p['I2'], f'r05 bounds/{lbl}/{link}/{kind}',
                      display=dec(p['hi']))

    bound_row('One-stage DerSimonian-Laird (main analysis)', ONE_STAGE, 'normal')
    bound_row('One-stage, Hartung-Knapp-Sidik-Jonkman', ONE_STAGE, 'hksj')
    for lab, key in (('Allowing for correlation between cells', 'dependence'), ('Generalised least squares', 'gls'),
                     ('Robust variance with cohorts as clusters (CR2)', 'cr2')):
        for link in R5.LINKS:
            d = dep.get(f'relative_latent_impact_{link}')
            if d:
                t.add(sec, lab, link, d['est'], hi=d[key], source=f'r05 dependence/relative_latent_impact_{link}/{key}',
                      display=dec(d[key]))
    bound_row('Two-stage, Hartung-Knapp-Sidik-Jonkman', TWO_STAGE, 'hksj')
    bound_row('Lagged cells in HRS and CHARLS, other cohorts unchanged (hybrid): one-stage', HYBRID1, 'normal')
    bound_row('Lagged cells in HRS and CHARLS, other cohorts unchanged (hybrid): two-stage, Hartung-Knapp-Sidik-Jonkman', HYBRID2, 'hksj')
    return t


def s18(J):
    t = _Table(18, 'length_of_stay')
    r6 = J['r06_event_severity']
    stays = (('long_vs_none', '>=5 nights vs no admission'), ('short_vs_none', '<5 nights vs no admission'),
             ('any_vs_none', 'Any admission vs no admission'))
    for key, sec in (('main_pooled', 'HRS and SHARE, main design: ratio of event odds ratios'),
                     ('HRS_lag', 'HRS, design D: ratio of event odds ratios')):
        for g in ['capacity'] + C.CAP + ['frail_fi']:
            if not any(r6[key][s].get(g) for s, _ in stays):
                continue
            label = 'Three capacity measures' if key == 'HRS_lag' and g == 'capacity' else MEASURE[g]
            for s, col in stays:
                item = r6[key][s].get(g)
                if item and item['k'] == 1:
                    item = dict(item, I2=None)
                t.ratio(sec, label, col, item, f'r06 {key}/{s}/{g}')
            z = r6[key]['long_minus_short_z'].get(g)
            if z is not None:
                t.add(sec, label, 'z, >=5 minus <5 cumulative nights (descriptive)', z, display=dec(z),
                      source=f'r06 {key}/long_minus_short_z/{g}')
    stay_lab = {'none': 'No admission', 'short': '<5 nights', 'long': '>=5 nights'}
    sec = 'New ADL difficulty at the interview recording the admission (%)'
    for ck, row in r6['cooccurrence'].items():
        c, m = ck.split('|')
        for kk, v in row.items():
            stay, lv = kk.split('|')
            t.add(sec, f'{c}, {MEASURE[m].lower()} = {lv}', stay_lab[stay], 100 * _f(v), nd=1,
                  source=f'r06 cooccurrence/{ck}/{kk}')
    sec = 'Nights in hospital among admitted person-waves'
    for ck, row in r6['nights'].items():
        c, m = ck.split('|')
        for lv, x in row.items():
            lab, src = f'{c}, {MEASURE[m].lower()} = {lv}', f'r06 nights/{ck}/{lv}'
            t.count(sec, lab, 'Admitted person-waves', x['n'], src + '/n')
            t.add(sec, lab, 'Median nights', x['median'], nd=1, source=src + '/median')
            t.add(sec, lab, 'Person-waves with >=5 cumulative nights (%)', x['long_pct'], nd=1, source=src + '/long_pct')
    return t


def s19(J):
    t = _Table(19, 'grip_change')
    r7 = J['r07_grip_change']
    P = r7['pooled']
    short = {'frail_fi': 'Frailty', 'slow_gait': 'Slow gait'}
    sec = 'Pooled difference in grip change after the event, with versus without the modifier'
    for lab, kg, rel in (('Main analysis (relative scale: % of baseline)', 'main_kg', 'main_pct'),
                         ('100 x log ratio', None, 'main_log'),
                         ('Weights for missing follow-up grip (relative scale: % of baseline)', 'ipw_dgrip', 'ipw_dpct'),
                         ('Large loss assigned to survivors without follow-up grip (relative scale: % of baseline)',
                          'bound_kg', 'bound_pct'),
                         ('HRS events over both 2-year intervals (relative scale: % of baseline)', 'hrs4y_kg', 'hrs4y_pct')):
        for m in ('frail_fi', 'slow_gait'):
            for lbl, unit in ((kg, 'kg'), (rel, 'relative scale')):
                if lbl is not None:
                    t.ratio(sec, lab, f'{short[m]}, {unit}', P.get(lbl, {}).get(m), f'r07 pooled/{lbl}/{m}', est='est')
    sec = 'Pooled event effect without the modifier'
    for lbl, unit in (('main_kg', 'kg'), ('main_pct', '% of baseline')):
        for m in ('frail_fi', 'slow_gait'):
            v = P.get(lbl, {}).get(m, {}).get('mean_event_effect_M0')
            t.add(sec, f'Without {short[m].lower()}', unit, v, display=dec(v), source=f'r07 pooled/{lbl}/{m}/mean_event_effect_M0')
    sec = 'Follow-up grip among people with baseline grip'
    for ck, row in r7['followup'].items():
        c, m = ck.split('|')
        for lv, x in row.items():
            lab, src = f'{c}, {MEASURE[m].lower()} = {lv}', f'r07 followup/{ck}/{lv}'
            t.count(sec, lab, 'People', x['n'], src + '/n')
            t.add(sec, lab, 'Alive at follow-up (%)', 100 * _f(x['alive']), nd=1, source=src + '/alive')
            t.add(sec, lab, 'Grip measured if alive (%)', 100 * _f(x['grip_measured_if_alive']), nd=1,
                  source=src + '/grip_measured_if_alive')
    return t


def s20(J):
    t = _Table(20, 'frailty_index_items')
    r8 = J['r08_frailty_mechanism']
    sec = 'HRS: index variants cut at the prevalence of the main definition'
    for vn, lab in (('full_submitted', 'Index as in the main analysis'), ('without_chair_item', 'Without the chair item'),
                    ('function_items_only', 'Function items, plus background items'),
                    ('reduced_no_function_items', 'Conditions, plus background items')):
        v, src = r8['hrs_variants'][vn], f'r08 hrs_variants/{vn}'
        t.ratio(sec, lab, 'Ratio of event odds ratios', v['pooled'], src + '/pooled')
        t.add(sec, lab, 'Median odds ratio of the marker', v['median_marker_OR'], display=dec(v['median_marker_OR']),
              source=src + '/median_marker_OR')
        t.add(sec, lab, 'Prevalence (%)', 100 * _f(v['prevalence']), nd=1, source=src + '/prevalence')
        t.add(sec, lab, 'Agreement with the main definition (%)', 100 * _f(v['agreement_with_submitted']), nd=1,
              source=src + '/agreement_with_submitted')
        t.add(sec, lab, 'Spearman correlation with the main index', v['spearman_with_submitted_index'],
              display=dec(v['spearman_with_submitted_index']), source=src + '/spearman_with_submitted_index')
    sec = 'Frailty and capacity product terms in one model: ratio of event odds ratios'
    for label, mres in r8['mutual'].items():
        P, src = mres['pooled'], f'r08 mutual/{label}/pooled'
        t.ratio(sec, label, 'Frailty index, single-marker model on the same rows', P.get('single_F'), src + '/single_F')
        t.ratio(sec, label, 'Frailty index, mutually adjusted', P.get('adj_F'), src + '/adj_F')
        for o in ('low_grip', 'slow_gait'):
            if P.get('adj_' + o):
                t.ratio(sec, label, f'{MEASURE[o]}, mutually adjusted', P['adj_' + o], f'{src}/adj_{o}')
    return t


def _pool_cells(cells):
    """DerSimonian-Laird pooling of cell ratios; the SE of each log ratio is recovered from its 95% CI."""
    cells = [c for c in cells if _f(c.get('ratio')) > 0 and _f(c.get('lo')) > 0 and _f(c.get('hi')) > 0]
    if not cells:
        return None
    b = np.log([float(c['ratio']) for c in cells])
    se = (np.log([float(c['hi']) for c in cells]) - np.log([float(c['lo']) for c in cells])) / (2 * 1.96)
    if len(cells) == 1:
        return {'ratio': float(np.exp(b[0])), 'lo': float(cells[0]['lo']), 'hi': float(cells[0]['hi']), 'k': 1,
                'I2': np.nan}
    p = C.A.pool(list(b), list(se), [c['cohort'] for c in cells])
    return {'ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'k': p['k'], 'I2': p['I2_pct']}


def _groups(cells, key, order):
    seen = [g for g in order if any(c[key] == g for c in cells)]
    return seen + sorted({c[key] for c in cells} - set(seen))


def s21(J):
    t = _Table(21, 'survivor_bound')
    rob = C.result_json('robustness_capacity.json')['survivor_bound']
    cells, ref = rob['cells'], rob['pooled']
    src = 's05 survivor_bound/cells (pooled here)'
    sec = 'Ratio of event odds ratios, decedents counted as exposed to every event and as disabled'
    allp = _pool_cells(cells)
    t.ratio(sec, 'All four capacity measures', 'Pooled', allp, src)
    diffs = {'pooled ratio': abs(allp['ratio'] - ref['RE_exp']), 'lower limit': abs(allp['lo'] - ref['lo']),
             'upper limit': abs(allp['hi'] - ref['hi']), 'k': float(abs(allp['k'] - ref['k']))}
    for key, names, order, title in (('shock', EVENT, list(EVENT), 'by type of event'),
                                     ('cohort', {}, COHORTS, 'by cohort'),
                                     ('marker', MEASURE, C.CAP, 'by capacity measure')):
        for g in _groups(cells, key, order):
            t.ratio(f'{sec}, {title}', names.get(g, g), 'Pooled', _pool_cells([c for c in cells if c[key] == g]),
                    f'{src}, {key} = {g}')
    fi = C.result_json('frailty_index_checks.json').get('fi_survivor_bound')
    if fi:
        p = fi.get('pooled', fi)
        t.ratio(sec, MEASURE['frail_fi'], 'Pooled',
                {'ratio': p.get('RE_exp', p.get('ratio')), 'lo': p.get('lo'), 'hi': p.get('hi'), 'k': p.get('k'),
                 'I2': p.get('I2_pct', p.get('I2'))}, 's06 fi_survivor_bound')
    for c in cells:
        lab = f"{c['cohort']}, {MEASURE.get(c['marker'], c['marker']).lower()}"
        t.ratio('Cells', lab, EVENT.get(c['shock'], c['shock']),
                {'ratio': c['ratio'], 'lo': c['lo'], 'hi': c['hi'], 'k': 1},
                f"s05 survivor_bound/cells/{c['cohort']}/{c['marker']}/{c['shock']}")
    return t, {'compared_with': 's05 pooled survivor bound (all cells)', 'diffs': diffs,
               'ok': all(v <= 1e-6 for v in diffs.values())}


BUILDERS = (s14, s15, s16, s17, s18, s19, s20, s21)


def build_all(log=print):
    """Write tables S14-S21 and return the files written, row counts and the S16 and S21 consistency checks."""
    J = {c: json.loads(C._need(C.REVIEW / f'{c}.json', 's15_review_checks.py').read_text(encoding='utf-8'))
         for c in CHECKS}
    C.TABLES.mkdir(parents=True, exist_ok=True)
    out = {'files': [], 'rows': {}, 'checks': {}}
    for fn in BUILDERS:
        res = fn(J)
        t, chk = res if isinstance(res, tuple) else (res, None)
        path = C.TABLES / f'review_S{t.num}_{t.name}.csv'
        df = t.frame()
        df.to_csv(path, index=False, encoding='utf-8')
        out['files'].append(path.name)
        out['rows'][f'S{t.num}'] = int(len(df))
        log(f'  table S{t.num}: {len(df):4d} rows -> {path.name}')
        if chk is not None:
            out['checks'][f'S{t.num}'] = chk
            log(f"  table S{t.num} check against {chk['compared_with']}: " +
                ', '.join(f'{k} {v:.1e}' for k, v in chk['diffs'].items()) +
                f" -> {'ok' if chk['ok'] else 'NOT CONSISTENT'}")
    out['ok'] = all(c['ok'] for c in out['checks'].values())
    return out


if __name__ == '__main__':
    s = build_all()
    raise SystemExit(0 if s['ok'] else 1)
