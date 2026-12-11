"""Review check r06. Severity of hospital admission: is the stronger attenuation for long stays a timing artefact?

The manuscript reports that the attenuation of event effects in frail people was strongest for stays of >=5 nights
(0.66) and uses this to argue that milder admissions do not explain the frailty result. A long stay may itself reflect
disability that began during the admission, recorded at the same interview as the admission. Here:
  1. length of stay by marker among admitted people;
  2. long (>=5 nights), short and any stay versus no admission, for every capacity measure and the frailty index,
     HRS and SHARE (must reproduce the cells of results/event_severity.json written by s07);
  3. share already reporting new ADL difficulty at the same interview, by stay length and marker;
  4. HRS lagged design (free of ADL difficulty at t+1, new ADL difficulty at t+2) by stay length.
SHARE asks about stays in the 12 months before the next interview only, i.e. the latest part of a 2-5 year interval.

Inputs : analytic frames of s07_event_severity.data() (HRS, SHARE); cache hrs_panel.pkl;
         results/event_severity.json (s07)
Outputs: results/review/r06_event_severity.{txt,json}, r06_event_severity_cells.csv (aggregate statistics only)
Run    : from src/, python -m review_checks.r06_event_severity (or through s15_review_checks.py)
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from review_checks import common as C  # noqa: E402
import s07_event_severity as S7  # noqa: E402

A = C.A
NAME = 'r06_event_severity'
MARKERS = C.CAP + ['frail_fi']
SEV = [('long_vs_none', 'S_long'), ('short_vs_none', 'S_short'), ('any_vs_none', 'S_hosp')]


# ---------------------------------------------------------------- fitting and pooling
def _pooled(rows):
    if not rows:
        return None
    p = A.pool([r['coef'] for r in rows], [r['se'] for r in rows], [r['cohort'] for r in rows])
    return {'k': p['k'], 'coef': p['RE_coef'], 'se': p['RE_se'], 'ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'],
            'I2': p['I2_pct']}


def _fmt(p):
    if p is None:
        return 'not estimable'
    return f"{p['ratio']:.3f} ({p['lo']:.3f}-{p['hi']:.3f}); k={p['k']}, I2={p['I2']:.0f}%"


def _fit(d, cohort, label, outcome, cells):
    """Interaction model for every marker x stay-length contrast (no admission is the reference)."""
    rows = []
    for m in MARKERS:
        if m not in d or d[m].notna().sum() < 500:
            continue
        for key, s in SEV:
            if s not in d or d[s].notna().sum() < 500:
                continue
            r = A.cell(d, cohort, outcome, m, s)
            if r and 'ratio' in r.get('logit', {}):
                lg = r['logit']
                row = {'analysis': label, 'cohort': cohort, 'marker': m, 'severity': key, 'n': r['n'],
                       'n_marker_event': r['n_marker_shock'], 'coef': lg['int_coef'], 'se': lg['int_se'],
                       'ratio': lg['ratio'], 'lo': lg['lo'], 'hi': lg['hi'], 'event_OR_main': lg['shock_OR_main'],
                       'AI_obs_pp': 100 * lg['AI_obs'], 'AI_pred_pp': 100 * lg['AI_pred']}
                rows.append(row)
                cells.append(row)
    return rows


def _summarise(rows, title, log):
    log(f'-- {title}')
    out = {}
    for key, _ in SEV:
        out[key] = {}
        for grp, ms in [('capacity', C.CAP)] + [(m, [m]) for m in MARKERS]:
            out[key][grp] = _pooled([r for r in rows if r['severity'] == key and r['marker'] in ms])
    for grp in ['capacity'] + MARKERS:
        log(f'   {grp:10s} ' + ' | '.join(f'{k.split("_")[0]} {_fmt(out[k][grp])}' for k, _ in SEV))
    out['long_minus_short_z'] = {}
    for grp in ['capacity'] + MARKERS:
        a, b = out['long_vs_none'][grp], out['short_vs_none'][grp]
        if a and b:
            z = (a['coef'] - b['coef']) / np.hypot(a['se'], b['se'])
            out['long_minus_short_z'][grp] = float(z)
            log(f'   {grp:10s} long {a["ratio"]:.3f} vs short {b["ratio"]:.3f}: z = {z:.2f} '
                '(descriptive; shares the no-admission group)')
    return out


# ---------------------------------------------------------------- sections
def _nights(D, log):
    log('== 1. Nights in hospital among admitted person-waves, by marker (0 = not low / not frail, 1 = low / frail)')
    res = {}
    for c, d in D.items():
        adm = d[(d.S_hosp == 1) & d.nights.notna()]
        log(f'--- {c}: admitted with nights known {len(adm)}; stays >=5 nights {100 * (adm.nights >= 5).mean():.1f}%')
        for m in MARKERS:
            if m not in adm or adm[m].notna().sum() < 50:
                continue
            row = {}
            for lv in (0, 1):
                g = adm.loc[adm[m] == lv, 'nights']
                row[lv] = {'n': int(len(g)), 'median': float(g.median()) if len(g) else None,
                           'long_pct': float(100 * (g >= 5).mean()) if len(g) else None}
            res[f'{c}|{m}'] = row
            log(f'   {m:10s} 0: n={row[0]["n"]}, median {row[0]["median"]}, long {row[0]["long_pct"]:.1f}% | '
                f'1: n={row[1]["n"]}, median {row[1]["median"]}, long {row[1]["long_pct"]:.1f}%')
    return res


def _reproduction(main_rows, log, tol=1e-6):
    """Long and short stay cells against results/event_severity.json of the same run (s07)."""
    ref = C.result_json('event_severity.json')
    diffs, missing = [], 0
    for key in ('long_vs_none', 'short_vs_none'):
        for r in ref.get(key, []):
            mine = [x for x in main_rows
                    if x['cohort'] == r['cohort'] and x['marker'] == r['marker'] and x['severity'] == key]
            if mine:
                diffs.append(abs(mine[0]['coef'] - r['coef']))
            else:
                missing += 1
    rec = {'compared': len(diffs), 'missing': missing, 'max_abs_diff': float(max(diffs)) if diffs else None}
    log(f'   reproduction of submitted cells: compared {len(diffs)}, not refitted {missing}, '
        f'max |diff| {max(diffs) if diffs else float("nan"):.2e}')
    ok = bool(diffs and missing == 0 and max(diffs) <= tol)
    log(f"   -> {'ok' if ok else 'NOT REPRODUCED'}")
    return rec, dict(rec, ok=ok)


def _cooccurrence(D, log):
    log('\n== 3. New ADL difficulty at the same interview as the admission, by stay length (none/short/long) '
        'and marker level')
    res = {}
    for c, d in D.items():
        for m in ['low_grip', 'slow_gait', 'frail_fi']:
            if m not in d or d[m].notna().sum() < 500:
                continue
            row = {}
            for lab, sel in (('none', d.S_hosp == 0), ('short', d.S_short == 1), ('long', d.S_long == 1)):
                for lv in (0, 1):
                    g = d.loc[sel & (d[m] == lv), 'adl_next']
                    row[f'{lab}|{lv}'] = round(float(g.mean()), 3) if g.notna().any() else None
            res[f'{c}|{m}'] = row
            log(f'   {c:6s} {m:10s}', row)
    return res


def _hrs_lag(D, cells, log):
    log('\n== 4. HRS lagged design by stay length (free of ADL difficulty at t+1, new ADL difficulty at t+2)')
    h = D['HRS'].copy()
    hp = C.cache_pickle('hrs_panel.pkl')[['hhidpn', 'wave', 'f2_iwstat', 'f2_adl5a']].copy()
    hp['pid'] = hp.hhidpn.astype(str)
    h = h.merge(hp.drop(columns='hhidpn'), on=['pid', 'wave'], how='left', validate='one_to_one')
    h['adl_t2'] = np.where((h.f2_iwstat == 1) & h.f2_adl5a.notna(), (h.f2_adl5a > 0).astype(float), np.nan)
    h0 = h[h.adl_next == 0]
    log(f'   person-waves free of ADL difficulty at t+1 with ADL known at t+2: {int(h0.adl_t2.notna().sum())}; '
        f'long stays {int((h0.S_long == 1).sum())}, short stays {int((h0.S_short == 1).sum())}')
    return _summarise(_fit(h0, 'HRS', 'HRS_lag_free', 'adl_t2', cells), 'HRS lagged', log)


# ---------------------------------------------------------------- check
def run(log=None):
    """Run the check, write its outputs and return a summary for results/review_checks.json."""
    log = log or C.Log(NAME)
    D = S7.data()
    res, cells = {}, []
    res['nights'] = _nights(D, log)

    log('\n== 2. Long, short and any stay versus no admission (main outcome, new ADL difficulty at t+1)')
    main_rows = []
    for c, d in D.items():
        main_rows += _fit(d, c, 'main', 'adl_next', cells)
    res['reproduction'], rep = _reproduction(main_rows, log)
    res['main_pooled'] = _summarise(main_rows, 'pooled over HRS and SHARE', log)
    for c in D:
        res['main_' + c] = _summarise([r for r in main_rows if r['cohort'] == c], c, log)

    res['cooccurrence'] = _cooccurrence(D, log)
    res['HRS_lag'] = _hrs_lag(D, cells, log)

    written = C.save(NAME, log, res, {'cells': cells})
    pick = ('capacity', 'frail_fi')
    headline = {'main_pooled': {k: {g: res['main_pooled'][k][g] for g in pick} for k, _ in SEV},
                'HRS_lagged': {k: {g: res['HRS_lag'][k][g] for g in pick} for k, _ in SEV}}
    return {'check': NAME, 'title': 'Length of hospital stay and the frailty-index result (HRS, SHARE)',
            'files': written, 'reproduction': rep, 'headline': headline, 'elapsed_s': log.elapsed()}


if __name__ == '__main__':
    s = run()
    raise SystemExit(0 if s['reproduction']['ok'] else 1)
