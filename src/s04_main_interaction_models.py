"""Step 4. Main analysis: capacity x event interaction models for every cohort, capacity measure and event;
random-effects pooling; calibration of observed against distance-predicted additive interactions.

Outcome: new ADL difficulty at the next interview (adl_next). The planned secondary outcomes death and ADL difficulty
or death are not modelled: events are recorded only for people interviewed alive at the next wave, so neither adds
information (appendix, departures from the analysis plan).

The analytic frames are rebuilt from the harmonised source files. Set STUDY_USE_CACHE=1 to reuse
cache/analytic_cohorts.pkl written by an earlier run of this step instead.

Outputs: results/main_interaction_cells.json, results/calibration_summary.json (aggregate estimates only).
"""
import json
import os
import numpy as np
import analysis_core as A

OUTCOMES = ['adl_next']


def main():
    data = A.load_all(use_cache=os.environ.get('STUDY_USE_CACHE') == '1')
    cells = []
    for c, d in data.items():
        for outc in OUTCOMES:
            for m in A.MARKERS:
                if m not in d or d[m].notna().sum() < 500:
                    continue
                for s in A.SHOCKS:
                    if s not in d or d[s].notna().sum() < 500:
                        continue
                    r = A.cell(d, c, outc, m, s)
                    if r:
                        cells.append(r)
                        lg = r.get('logit', {})
                        print(c, outc, m, s, r['n'], r['n_marker_shock'], 'ratio %.2f (%.2f-%.2f)' % (lg.get('ratio', np.nan), lg.get('lo', np.nan), lg.get('hi', np.nan)), flush=True)
    sens = []
    for c, d in data.items():
        sub = d[d.low_grip_ew.notna()]
        for s in A.SHOCKS:
            if s in d:
                r = A.cell(sub, c, 'adl_next', 'low_grip_ew', s)
                if r: sens.append(r)
    pooled = {}
    for outc in OUTCOMES:
        for m in A.MARKERS:
            for s in A.SHOCKS:
                pz = A.pool_logit([r for r in cells if r['outcome'] == outc and r['marker'] == m and r['shock'] == s])
                if pz: pooled[f'{outc}|{m}|{s}'] = pz
    # pooled summaries use the six event types
    prim = [r for r in cells if r['outcome'] == 'adl_next' and r['marker'] not in A.MASKED and r['shock'] in A.SHOCKS6]
    res = {'n_by_cohort': {c: {'person_waves': int(len(d)), 'persons': int(d.pid.nunique())} for c, d in data.items()},
           'cells': cells, 'sensitivity_EWGSOP2': sens, 'pooled': pooled,
           'calibration_primary_adl': A.calibration(prim),
           'grand_pooled_primary_adl': A.pool_logit(prim)}
    (A.OUT / 'main_interaction_cells.json').write_text(json.dumps(res, indent=1))
    # calibration by marker group and two pooled sensitivity summaries
    adl = [r for r in cells if r['outcome'] == 'adl_next' and r['shock'] in A.SHOCKS6]
    out = {'calibration_capacity': A.calibration([r for r in adl if r['marker'] in A.CAPACITY]),
           'calibration_fi': A.calibration([r for r in adl if r['marker'] == 'frail_fi']),
           'calibration_masked': A.calibration([r for r in adl if r['marker'] in A.MASKED])}
    ew = [r for r in sens if 'int_coef' in r.get('logit', {}) and r['shock'] in A.SHOCKS6]
    out['ewgsop2_pooled'] = A.pool([r['logit']['int_coef'] for r in ew], [r['logit']['int_se'] for r in ew], [r['cohort'] for r in ew])
    (A.OUT / 'calibration_summary.json').write_text(json.dumps(out, indent=1))
    return res, out


if __name__ == '__main__':
    r, c = main()
    print('GRAND', json.dumps(r['grand_pooled_primary_adl']))
    for k, v in c.items():
        print(k, json.dumps(v)[:300])
