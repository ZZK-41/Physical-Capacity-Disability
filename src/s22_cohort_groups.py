"""Step 22. Results by group of cohorts on the relative and absolute scales (appendix table S16).

For the 68 main cells (four capacity measures x six events, new ADL difficulty at the next interview), the ratio of
odds ratios is pooled by DerSimonian-Laird random effects within groups of cohorts: all six; HRS and CHARLS, in
which the hypothesis was developed; the four other cohorts; the four other cohorts without SHARE; and the six
cohorts without SHARE. The 95% CIs keep the DerSimonian-Laird weights and add the within-cohort sampling
covariances between cells (correlation matrices from step 14), as in step 17. The absolute-scale columns (observed
and distance-predicted additive interaction and their difference, with intervals from the joint influence functions
of both models) are read from step 21 for the same groups. The weight of SHARE in each pooled estimate is reported.

Aggregate inputs only; standard library only. Before writing, the step reproduces the published
correlation-adjusted intervals in summary_checks.csv and stops if any differs.

Usage: python s22_cohort_groups.py [--data DIR] [--s21 FILE] [--out DIR]
  --data  results directory of a full run, or an extracted Research_Data release (default: configured results)
  --s21   observed_expected_pooled.csv from step 21 (default: searched under --data)
  --out   output directory (default: <data>/tables)
"""
import argparse
import csv
import json
import math
from pathlib import Path

CAPACITY = ('low_grip', 'slow_gait', 'semi_fail', 'chair_slow')
EVENTS = ('S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj')
GROUPS = {
    'six cohorts': ('HRS', 'CHARLS', 'ELSA', 'SHARE', 'KLoSA', 'MHAS'),
    'HRS and CHARLS': ('HRS', 'CHARLS'),
    'four other cohorts': ('ELSA', 'SHARE', 'KLoSA', 'MHAS'),
    'four other cohorts without SHARE': ('ELSA', 'KLoSA', 'MHAS'),
    'six cohorts without SHARE': ('HRS', 'CHARLS', 'ELSA', 'KLoSA', 'MHAS'),
}
# group -> analysis label of the same quantity in summary_checks.csv (published, must be reproduced)
PUBLISHED = {'six cohorts': 'main', 'four other cohorts': 'additional four cohorts',
             'six cohorts without SHARE': 'without SHARE'}
Z = 1.959963984540054
TOL = 1e-4


def find(base, name):
    for p in (base / name, base / 'json' / name, base / 'tables' / name):
        if p.is_file():
            return p
    raise FileNotFoundError(f'{name} not found under {base}')


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def main_cells(rows):
    cells = [r for r in rows if r['outcome'] == 'adl_next'
             and r['capacity_measure'] in CAPACITY and r['event'] in EVENTS]
    keys = {(r['cohort'], r['capacity_measure'], r['event']) for r in cells}
    assert len(cells) == 68 and len(keys) == 68, ('MAIN CELLS', len(cells), len(keys))
    return cells


def pool_ror(cells, matrices):
    """DerSimonian-Laird pooled logit interaction, with conventional and within-cohort-covariance variances."""
    b = [float(c['logit_interaction_coef']) for c in cells]
    s = [float(c['logit_interaction_se']) for c in cells]
    k = len(b)
    w0 = [1 / x ** 2 for x in s]
    W0 = math.fsum(w0)
    m0 = math.fsum(w * y for w, y in zip(w0, b)) / W0
    Q = math.fsum(w * (y - m0) ** 2 for w, y in zip(w0, b))
    C = W0 - math.fsum(w * w for w in w0) / W0
    tau2 = max(0.0, (Q - (k - 1)) / C) if k > 1 else 0.0
    w = [1 / (x ** 2 + tau2) for x in s]
    W = math.fsum(w)
    mu = math.fsum(a * y for a, y in zip(w, b)) / W
    by_cohort = {}
    for i, c in enumerate(cells):
        by_cohort.setdefault(c['cohort'], []).append(i)
    cross = []
    for cohort, ii in by_cohort.items():
        m = matrices[cohort]
        pos = {name: j for j, name in enumerate(m['cells'])}
        R = m['logit']
        idx = [pos[cells[i]['capacity_measure'] + '|' + cells[i]['event']] for i in ii]
        for a, i in enumerate(ii):
            for bb, j in enumerate(ii):
                if i != j:
                    cross.append(w[i] * w[j] * s[i] * s[j] * R[idx[a]][idx[bb]])
    se_ind = math.sqrt(1 / W)
    se_dep = math.sqrt((W + math.fsum(cross)) / W ** 2)
    weights = {}
    for c, a in zip(cells, w):
        weights[c['cohort']] = weights.get(c['cohort'], 0.0) + 100 * a / W
    return {'k_cells': k, 'n_cohorts': len(by_cohort), 'coef': mu,
            'ror': math.exp(mu),
            'ror_ci_low_independent': math.exp(mu - Z * se_ind), 'ror_ci_high_independent': math.exp(mu + Z * se_ind),
            'ror_ci_low': math.exp(mu - Z * se_dep), 'ror_ci_high': math.exp(mu + Z * se_dep),
            'I2_pct': max(0.0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0.0, 'tau2': tau2,
            'weights': weights}


def share_weight(text):
    """'CHARLS 9.3; ...; SHARE 42.7' -> 42.7 (0 if SHARE absent)."""
    for part in (text or '').split(';'):
        name, _, val = part.strip().partition(' ')
        if name == 'SHARE':
            return float(val)
    return 0.0


def close(a, b, what):
    assert abs(float(a) - float(b)) < TOL, ('NOT REPRODUCED', what, a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--s21')
    ap.add_argument('--out')
    args = ap.parse_args()
    if args.data:
        data = Path(args.data).resolve()
    else:
        from settings import RESULTS
        data = RESULTS
    out = Path(args.out).resolve() if args.out else data / 'tables'
    out.mkdir(parents=True, exist_ok=True)

    cells = main_cells(read_csv(find(data, 'interaction_cells.csv')))
    matrices = json.loads(find(data, 'cell_dependence.json').read_text(encoding='utf-8'))['correlation_matrices']
    checks = read_csv(find(data, 'summary_checks.csv'))
    s21_path = Path(args.s21).resolve() if args.s21 else find(data, 'observed_expected_pooled.csv')
    s21 = {r['group']: r for r in read_csv(s21_path)}

    rows = []
    for group, cohorts in GROUPS.items():
        sub = [c for c in cells if c['cohort'] in cohorts]
        r = pool_ror(sub, matrices)
        a = s21[group]
        assert int(a['k_cells']) == r['k_cells'], ('CELL COUNT DIFFERS FROM STEP 21', group)
        rows.append({
            'group': group, 'cohorts': ';'.join(cohorts), 'k_cells': r['k_cells'], 'n_cohorts': r['n_cohorts'],
            'ratio_of_odds_ratios': r['ror'],
            'ror_ci_low': r['ror_ci_low'], 'ror_ci_high': r['ror_ci_high'],
            'ror_ci_low_independent': r['ror_ci_low_independent'],
            'ror_ci_high_independent': r['ror_ci_high_independent'],
            'I2_pct': r['I2_pct'],
            'share_weight_ror_pct': r['weights'].get('SHARE', 0.0),
            'observed_pp': float(a['observed_pp']),
            'observed_ci_low': float(a['observed_ci_low']), 'observed_ci_high': float(a['observed_ci_high']),
            'expected_pp': float(a['expected_pp']),
            'difference_pp': float(a['difference_pp']),
            'diff_ci_low': float(a['diff_ci_low']), 'diff_ci_high': float(a['diff_ci_high']),
            'share_weight_ai_pct': share_weight(a['observed_weight_by_cohort_pct']),
            'calibration_slope': a.get('calibration_slope', ''),
            'calibration_slope_ci_low': a.get('calibration_slope_ci_low', ''),
            'calibration_slope_ci_high': a.get('calibration_slope_ci_high', ''),
        })

    # reproduce published values before writing
    got = {x['group']: x for x in rows}
    for group, label in PUBLISHED.items():
        for method, lo, hi in (('DL within-cohort covariance', 'ror_ci_low', 'ror_ci_high'),
                               ('DL conventional', 'ror_ci_low_independent', 'ror_ci_high_independent')):
            ref = [c for c in checks if c['analysis'] == label and c['quantity'] == 'ROR' and c['method'] == method]
            assert len(ref) == 1, ('PUBLISHED ROW', label, method, len(ref))
            close(got[group]['ratio_of_odds_ratios'], ref[0]['estimate'], (group, 'estimate'))
            close(got[group][lo], ref[0]['ci_low'], (group, method, 'low'))
            close(got[group][hi], ref[0]['ci_high'], (group, method, 'high'))
    six = got['six cohorts']
    for quantity, method, value in (('additive interaction (pp)', 'DL within-cohort covariance', None),
                                    ('predicted additive interaction (pp)', 'k=1', six['expected_pp'])):
        ref = [c for c in checks if c['analysis'] == 'main' and c['quantity'] == quantity and c['method'] == method]
        assert len(ref) == 1, ('PUBLISHED ROW', quantity, method)
        if value is None:
            close(six['observed_pp'], ref[0]['estimate'], 'observed additive interaction')
            close(six['observed_ci_low'], ref[0]['ci_low'], 'observed additive interaction low')
            close(six['observed_ci_high'], ref[0]['ci_high'], 'observed additive interaction high')
        else:
            close(value, ref[0]['estimate'], 'predicted additive interaction')

    path = out / 'cohort_groups.csv'
    with open(path, 'w', encoding='utf-8', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print('published values reproduced (tolerance', TOL, ')')
    print(f"{'group':34s} {'k':>3s}  {'ROR (adjusted 95% CI)':24s} {'SHARE%':>6s}  "
          f"{'observed pp (95% CI)':22s} {'pred':>5s}  {'obs-pred (95% CI)':22s} {'SHARE%':>6s}")
    for x in rows:
        print(f"{x['group']:34s} {x['k_cells']:3d}  "
              f"{x['ratio_of_odds_ratios']:.3f} ({x['ror_ci_low']:.3f}-{x['ror_ci_high']:.3f})     "
              f"{x['share_weight_ror_pct']:6.1f}  "
              f"{x['observed_pp']:5.2f} ({x['observed_ci_low']:5.2f} to {x['observed_ci_high']:5.2f}) "
              f"{x['expected_pp']:5.2f}  "
              f"{x['difference_pp']:5.2f} ({x['diff_ci_low']:5.2f} to {x['diff_ci_high']:5.2f}) "
              f"{x['share_weight_ai_pct']:6.1f}")
    print('written:', path)


if __name__ == '__main__':
    main()
