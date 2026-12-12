"""Step 17. Recalculate selected pooled statistics and tabulate saved checks.

Run with Python 3.9+ and an extracted Research_Data directory, the corresponding
ZIP, or the pipeline results directory. With an explicit input, this uses only
the standard library and writes to stdout unless --output is given. Without
an input, it reads and writes the configured results directory.

The severe-event restriction was planned. Within-cohort dependence analyses
and contrasts between HRS and CHARLS were added after the plan. No individual
observations are required. Extracted statistics cannot verify the source fits.
"""
import argparse
import csv
import io
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

CAPACITY = {'low_grip', 'slow_gait', 'semi_fail', 'chair_slow'}
EVENTS = {'S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj'}
SEVERE = {'S_stroke', 'S_cancer', 'S_hipfx'}
FIELDS = {'logit': ('logit_interaction_coef', 'logit_interaction_se'),
          'probit': ('probit_interaction_coef', 'probit_interaction_se'),
          'AI': ('AI_observed', 'AI_observed_se')}
COLUMNS = ['analysis', 'quantity', 'method', 'provenance', 'k_cells', 'I2_pct',
           'estimate', 'ci_low', 'ci_high', 'p_two_sided']


def load(path):
    """Read a release (JSON in json/) or a new run (JSON in the results root)."""
    with (ZipFile(path) if path.is_file() else nullcontext()) as archive:
        def read(name):
            if archive is None:
                return (path / name).read_text(encoding='utf-8-sig')
            keys = [k for k in archive.namelist() if k == name or k.endswith('/' + name)]
            if len(keys) != 1:
                raise ValueError(f'Expected one match for {name}, found {len(keys)}')
            return archive.read(keys[0]).decode('utf-8-sig')

        def table(name):
            return list(csv.DictReader(io.StringIO(read('tables/' + name + '.csv'))))

        def result(name):
            prefix = 'json/' if archive or (path / 'json').is_dir() else ''
            return json.loads(read(prefix + name + '.json'))

        return (table('cohort_characteristics'), table('interaction_cells'), table('shield_cells'),
                result('cell_dependence')['correlation_matrices'], result('review_checks')['checks'],
                table('review_S15_noncompletion_gait'), table('review_S14_temporal_order'),
                table('cell_dependence'), table('review_S17_amplification_upper_limits'))


def weighted(y, w):
    return math.fsum(a*b for a, b in zip(y, w)) / math.fsum(w)


def estimate(rows, scale, matrices):
    """DL weights and SEs, then substitute within-cohort sampling covariances.

    w are normalised. The conventional variance already includes tau^2 and the
    diagonal sampling variances. Add only off-diagonal terms from step 14.
    """
    vname, sname = FIELDS[scale]
    y = [float(r[vname]) for r in rows]
    se = [float(r[sname]) for r in rows]
    w = [1 / s**2 for s in se]
    mean = weighted(y, w)
    q = math.fsum(wi * (yi-mean)**2 for yi, wi in zip(y, w))
    tau2 = max(0, (q-len(rows)+1) / (sum(w)-weighted(w, w)))
    i2 = 100 * max(0, 1-(len(rows)-1)/q) if q > 0 else 0
    w = [1 / (s*s+tau2) for s in se]
    mu = weighted(y, w)
    var = 1 / sum(w)
    w = [a * var for a in w]
    grouped = {}
    for r, s, a in zip(rows, se, w):
        cohort = r['cohort']
        index = matrices[cohort]['cells'].index(r['capacity_measure'] + '|' + r['event'])
        grouped.setdefault(cohort, []).append((index, s*a))
    adjusted = var
    for cohort, terms in grouped.items():
        corr = matrices[cohort][scale]
        adjusted += math.fsum(x*z*corr[i][j] for i, x in terms for j, z in terms if i != j)
    return mu, math.sqrt(var), math.sqrt(adjusted), w, i2


def key(row):
    return row['cohort'], row['capacity_measure'], row['event']


def one(rows):
    rows = list(rows)
    if len(rows) != 1:
        raise ValueError(f'Expected a unique comparison, found {len(rows)}')
    return rows[0]


def check(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1e-6, rel_tol=1e-7):
        raise ValueError(f'Discordant aggregate results: {x} and {y}')


def compile_rows(path):
    cohorts, rows, shield, matrices, checks, gait, lag, dep, upper = load(path)
    out = []
    for name in ('persons', 'person_waves', 'died_next_n', 'adl_next_known_n', 'adl_next_n'):
        total = sum(int(r[name]) for r in cohorts)
        out.append(['sample', name, 'sum', 'calculated', None, None, total, None, None, None])
    for c in cohorts:
        check(c['person_waves'], int(c['died_next_n']) + int(c['adl_next_known_n']))

    rows = [r for r in rows if r['outcome'] == 'adl_next' and r['event'] in EVENTS]
    cap = [r for r in rows if r['capacity_measure'] in CAPACITY]
    if not cap or len(cap) != len(set(map(key, cap))):
        raise ValueError('Expected a nonempty set of unique cohort, measure, event combinations.')
    methods = ['DL conventional', 'DL within-cohort covariance']
    samples = {'main': cap,
               'additional four cohorts': [r for r in cap if r['cohort'] not in ('HRS', 'CHARLS')],
               'without SHARE': [r for r in cap if r['cohort'] != 'SHARE'],
               'without composite disease indicator': [r for r in cap if r['event'] != 'S_newdx'],
               'stroke, cancer, hip fracture': [r for r in cap if r['event'] in SEVERE],
               'frailty index': [r for r in rows if r['capacity_measure'] == 'frail_fi']}
    for label, sample in samples.items():
        m, s, a, w, i2 = estimate(sample, 'logit', matrices)
        for i, se in enumerate((s, a)):
            ci = [math.exp(m+z*se) for z in (0, -1.96, 1.96)]
            out.append([label, 'ROR', methods[i], 'calculated', len(sample), i2, *ci, None])
            if label in ('main', 'frailty index'):
                group = 'capacity' if label == 'main' else 'frailty_index'
                ref = one(r for r in dep if r['group'] == group and r['analysis'] == 'ratio_of_odds_ratios')
                for value, name in zip(ci, ('est', 'ci_low', 'ci_high')):
                    check(value, ref[name + ('_dependence' if i and name != 'est' else '')])
        if label == 'main':
            for col in ('cohort', 'capacity_measure'):
                for level in sorted({r[col] for r in sample}):
                    share = 100*sum(z for z, r in zip(w, sample) if r[col] == level)
                    out.append([level, 'DL weight (%)', 'main ROR', 'calculated', None, None,
                                share, None, None, None])

    m, s, a, w, i2 = estimate(cap, 'AI', matrices)
    ref = one(r for r in dep if r['group'] == 'capacity' and r['analysis'] == 'additive_interaction_pp')
    for i, se in enumerate((s, a)):
        ci = [100*(m+z*se) for z in (0, -1.96, 1.96)]
        out.append(['main', 'additive interaction (pp)', methods[i], 'calculated', len(cap), i2, *ci, None])
        for value, name in zip(ci, ('est', 'ci_low', 'ci_high')):
            check(value, ref[name + ('_dependence' if i and name != 'est' else '')])
    prediction = {key(r): r for r in shield}
    for col, factor in (('AI_predicted_distance', 'k=1'), ('AI_predicted_shield_k1.5', 'k=1.5')):
        pp = 100*weighted([float(prediction[key(r)][col]) for r in cap], w)
        out.append(['main', 'predicted additive interaction (pp)', factor, 'calculated',
                    len(cap), None, pp, None, None, None])

    for scale in ['logit', 'probit']:
        groups = [[r for r in cap if r['cohort'] == c] for c in ('HRS', 'CHARLS')]
        left, right = [estimate(sample, scale, matrices) for sample in groups]
        diff = left[0] - right[0]
        for i, method in enumerate(methods, 1):
            for sample, result in zip(groups, (left, right)):
                transform = math.exp if scale == 'logit' else float
                unit = 'ROR' if scale == 'logit' else 'probit coefficient'
                ci = [transform(result[0]+z*result[i]) for z in (0, -1.96, 1.96)]
                out.append([sample[0]['cohort'], unit, method, 'calculated', len(sample),
                            result[4], *ci, None])
            # Distinct cohorts are independent. Compare on the coefficient scale.
            se = math.hypot(left[i], right[i])
            p = math.erfc(abs(diff)/se/math.sqrt(2))
            out.append(['HRS minus CHARLS', scale + ' coefficient difference', method,
                        'calculated', sum(map(len, groups)), None, diff, diff-1.96*se, diff+1.96*se, p])

    g1 = checks['r04_gait_missing']['headline']['G1']['all']
    d = checks['r03_test_noncompletion']['headline']['two_cohort_lag']['capacity']
    for label, result, ref in [
            ('G1 missing gait included', g1, one(r for r in gait if r['source'] == 'r04 variants/G1/all')),
            ('lagged HRS and CHARLS', d, one(r for r in lag if r['source'] == 'r03 two_cohort_lag/capacity'))]:
        for src, dest in [('ratio', 'estimate'), ('lo', 'ci_low'), ('hi', 'ci_high'), ('k', 'k'), ('I2', 'I2')]:
            check(result[src], ref[dest])
        out.append([label, 'ROR', 'DL conventional', 'extracted and cross-checked', result['k'],
                    result['I2'], result['ratio'], result['lo'], result['hi'], None])
    hybrid = one(r for r in lag if r['source'] == 'r05 bounds/C hybrid six cohorts | one-stage/logit')
    out.append(['hybrid six cohorts', 'ROR', 'DL conventional', 'extracted', int(float(hybrid['k'])),
                hybrid['I2'], hybrid['estimate'], hybrid['ci_low'], hybrid['ci_high'], None])

    # These are upper limits for the ratio of event coefficients (R), not limits
    # for the ratio of odds ratios (ROR). The release includes only the saved
    # upper limits for the pure lagged design, so no lower bound is imputed.
    headline = checks['r05_amplification_bound']['headline']
    for stage in ('one-stage', 'two-stage'):
        for link in ('logit', 'probit'):
            prefix = f'B D_lag_free HRS+CHARLS capacity | {stage}'
            entry = one(x for x in headline['analyses_exceeding_limit']
                        if x['analysis'] == prefix and x['link'] == link)
            for col, method in [('R_hi_normal', 'normal'), ('R_hi_hksj', 'HKSJ')]:
                out.append(['lagged HRS and CHARLS', 'R '+link, stage+' '+method,
                            'extracted', d['k'], None, None, None, entry[col], None])
    for r in upper:
        if 'C hybrid six cohorts' in r['source']:
            out.append(['hybrid six cohorts', 'R '+r['column'], r['row'], 'extracted', int(float(hybrid['k'])),
                        r['I2'], r['estimate'], r['ci_low'], r['ci_high'], None])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, nargs='?', help='Extracted data, data ZIP, or pipeline results')
    parser.add_argument('--output', type=Path, help='CSV output. With an explicit input, defaults to stdout.')
    args = parser.parse_args()
    if args.data is None:
        from settings import RESULTS
        args.data = RESULTS
        if args.output is None:
            args.output = RESULTS / 'tables' / 'summary_checks.csv'
    rows = compile_rows(args.data)
    stream = args.output.open('w', encoding='utf-8', newline='') if args.output else nullcontext(sys.stdout)
    with stream as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(COLUMNS)
        writer.writerows(rows)


if __name__ == '__main__':
    main()
