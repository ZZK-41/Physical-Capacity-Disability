"""Reconstruct and check the published denominators for appendix tables S6, S8 and S9.

Usage: python3 countcheck.py /path/to/Research_Data [--output counts.json]
Inputs are aggregate, unrounded files from the same release. A rate is used to
reconstruct an integer pair only when the bounds permit a unique solution.
Do not use rounded manuscript percentages. No individual-level files are read.
"""
import argparse
import csv
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(x):
    require(abs(x-round(x)) < 1e-8, f'Non-integral product: {x!r}')
    return round(x)


def unique(rate, lo, hi):
    pairs = [(round(rate*i), i) for i in range(max(1, lo), hi+1) if abs(rate*i-round(rate*i)) < 1e-8]
    require(len(pairs) == 1, f'No unique pair for rate {rate!r} within [{lo}, {hi}]: {pairs[:5]}')
    n, total = pairs[0]
    return {'n': n, 'N': total}


def check(base):
    def table(name):
        with (base / 'tables' / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def read(name):
        location = base / 'json' if (base / 'json').is_dir() else base
        return json.loads((location / (name+'.json')).read_text(encoding='utf-8'))

    desc = read('descriptives')['descriptives']
    frailty = read('frailty_index_checks')['exposure_and_baseline_risk']
    cells = read('main_interaction_cells')['cells']
    sizes = {r['cohort']: int(r['person_waves']) for r in table('sample_flow')
             if r['step'].startswith('no ADL')}
    followup = {}
    for row in table('attrition_weights_summary'):
        c = row['cohort']
        total = int(row['n_at_risk'])
        n = exact(total*float(row['observed_pct'])/100)
        require(n == desc[c]['adl_next_known_n'], 'Inconsistent follow-up counts: '+c)
        followup[c] = {'n': n, 'N': total}

    by_frailty = {}
    for c, v in frailty.items():
        x = desc[c]
        # Baseline FI denominators include follow-up nonrespondents.
        # The lower bound is the count with known follow-up and available FI.
        prev = unique(v['share_frail'], int(x['frail_fi_measured_n']), sizes[c])
        nf, nd = prev['n'], prev['N']
        values = {'prevalence': prev}
        excluded = [nf-x['frail_n'], nd-nf-x['frail_fi_measured_n']+x['frail_n']]
        require(min(excluded) >= 0, 'Invalid baseline bounds: '+c)
        group = ('frail', 'nonfrail')
        for event, label in [('S_hosp', 'hosp_rate_'), ('S_stroke', 'stroke_rate_')]:
            rc = next((r for r in cells if r['marker'] == 'frail_fi' and r['cohort'] == c
                       and r['shock'] == event), None)
            if v[label+'frail'] is None:
                values[event] = None
                continue
            if rc:
                lower = [rc['n_marker'], rc['n']-rc['n_marker']]
                upper = [n+miss for n, miss in zip(lower, excluded)]
            else:
                # In MHAS, the stroke cell was too small to fit. Missing stroke
                # status may belong to either stratum. Its upper bound includes
                # all baseline-only observations with a known frailty index.
                require(c == 'MHAS' and event == 'S_stroke', 'Unexpected missing cell')
                hosp = next(r for r in cells if r['marker'] == 'frail_fi' and r['cohort'] == c
                            and r['shock'] == 'S_hosp')
                require(hosp['n'] == x['adl_next_known_n'], 'MHAS risk sets differ')
                at_risk = [hosp['n_marker'], hosp['n']-hosp['n_marker']]
                lower = [n-hosp['n']+x['shock_known_n'][event] for n in at_risk]
                upper = [n+miss for n, miss in zip(at_risk, excluded)]
            values[event] = {g: unique(v[label+g], lo, hi)
                             for g, lo, hi in zip(group, lower, upper)}

        ref = v['reference_event_for_baseline_risk']
        rc = next(r for r in cells if r['marker'] == 'frail_fi' and r['cohort'] == c
                  and r['shock'] == ref)
        values['ADL_without_'+ref] = {}
        for name, g in zip(['M1S0', 'M0S0'], group):
            n = rc['crude'][name]['n']
            rate = v['adl_base_risk_'+g+'_noshock']
            require(abs(rc['crude'][name]['risk']-rate) < 1e-12, 'Crude risk mismatch: '+c)
            values['ADL_without_'+ref][g] = {'n': exact(n*rate), 'N': n}
        by_frailty[c] = values

    rows = table('review_S20_frailty_index_items')
    # Missing variant scores are disagreements with the full-index classification.
    # Agreement thus supplies a lower bound for the number classified.
    nh = read('review_checks')['checks']['r08_frailty_mechanism']['reproduction']['index']['n_compared']
    require(nh == sizes['HRS'], 'HRS classification denominator changed')
    variants = {}
    for row in rows:
        if row['column'] == 'Prevalence (%)':
            a = next(v for v in rows if v['row'] == row['row']
                     and v['column'] == 'Agreement with the main definition (%)')
            min_n = exact(nh*float(a['estimate'])/100)
            variants[row['row']] = unique(float(row['estimate'])/100, min_n, nh)

    nights = {}
    for k, v in read('event_severity')['nights_by_marker'].items():
        nights[k] = {}
        for level, g in v.items():
            nights[k][level] = {'person_waves': g['n'], 'total_nights': exact(g['mean']*g['n']),
                                'at_least_5_nights': exact(g['n']*g['pct_ge5']/100)}
    return {'S6_followup': followup, 'S8_frailty': by_frailty,
            'S8_HRS_index_variants': variants, 'S9_nights': nights}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, nargs='?', help='Extracted Research_Data or pipeline results')
    parser.add_argument('--output', type=Path, help='Output JSON, defaults to stdout for explicit inputs')
    args = parser.parse_args()
    if args.data is None:
        from settings import RESULTS
        args.data = RESULTS
        if args.output is None:
            args.output = RESULTS / 'appendix_counts.json'
    content = json.dumps(check(args.data), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(content+'\n', encoding='utf-8')
    else:
        print(content)
