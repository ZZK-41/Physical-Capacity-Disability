"""Export Supplementary Data 1 from archived estimates with Python 3.10+."""
import argparse
import csv
import io
from math import exp, isclose, isfinite
from pathlib import Path
import zipfile


BASE = Path(__file__).resolve().parent
COHORTS = ('HRS', 'CHARLS', 'ELSA', 'SHARE', 'KLoSA', 'MHAS')
MEASURES = {
    'low_grip': 'Low grip strength', 'slow_gait': 'Slow gait speed',
    'semi_fail': 'Failed semi-tandem stand', 'chair_slow': 'Slow chair rise',
    'frail_fi': 'Frailty index ≥0.25', 'FT_lt30': 'Full tandem stand <30 s',
    'C10': 'Compensation during semi-tandem stand',
}
EVENTS = {
    'S_hosp': 'Hospital admission', 'S_newdx': 'New major disease',
    'S_stroke': 'Incident stroke', 'S_cancer': 'Incident cancer',
    'S_hipfx': 'Hip fracture', 'S_fallinj': 'Injurious fall',
}
HEADER = [
    'measure', 'event', 'cohort', 'person_waves', 'person_waves_with_marker_and_event',
    'person_waves_with_new_ADL_difficulty', 'ratio_of_event_odds_ratios',
    'ratio_lower_95CI', 'ratio_upper_95CI', 'observed_additive_interaction_pp',
    'observed_lower_95CI_pp', 'observed_upper_95CI_pp', 'predicted_additive_interaction_pp',
]


def load(archive, name):
    path = 'tables/' + name + '.csv'
    if archive.is_dir():
        data = (archive / path).read_bytes()
    else:
        with zipfile.ZipFile(archive) as z:
            matches = [n for n in z.namelist() if n.endswith('/' + path) or n == path]
            if len(matches) != 1:
                raise ValueError(f'Expected one copy of {path}')
            data = z.read(matches[0])
    cells = {}
    for r in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
        key = r['capacity_measure'], r['event'], r['cohort']
        if r.get('outcome', 'adl_next') != 'adl_next' or r['event'] not in EVENTS:
            continue
        if key in cells:
            raise ValueError(f'Duplicate row for {key}')
        cells[key] = r
    return cells


def extract(archive):
    cells = load(archive, 'interaction_cells')
    model = load(archive, 'shield_cells')
    if len(cells) != 107 or cells.keys() != model.keys():
        raise ValueError('The two tables must contain the same 107 combinations.')
    rows = []
    for m, label in MEASURES.items():
        for e, event in EVENTS.items():
            for cohort in COHORTS:
                key = m, e, cohort
                if key not in cells:
                    continue
                r, other = cells[key], model[key]
                for field in ('n_person_waves', 'AI_observed', 'AI_observed_se', 'AI_predicted_distance'):
                    if not isclose(float(r[field]), float(other[field]), rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError(f'Inconsistent {field} in {key}')
                n, joint, outcome = (int(r[k]) for k in
                                     ('n_person_waves', 'n_low_capacity_with_event', 'n_outcome'))
                if not (0 <= joint <= n and 0 <= outcome <= n and joint == int(r['crude_n_M1S1'])):
                    raise ValueError(f'Invalid counts in {key}')
                ratio = [float(r[k]) for k in ('ratio_of_odds_ratios', 'ratio_ci_low', 'ratio_ci_high')]
                b, se = float(r['logit_interaction_coef']), float(r['logit_interaction_se'])
                if not all(isclose(x, exp(b + z * se), rel_tol=1e-10)
                           for x, z in zip(ratio, (0, -1.96, 1.96))):
                    raise ValueError(f'Inconsistent ratio or confidence limits in {key}')
                obs, sd, pred = (100 * float(r[k]) for k in
                                 ('AI_observed', 'AI_observed_se', 'AI_predicted_distance'))
                values = [n, joint, outcome, *ratio, obs, obs - 1.96 * sd, obs + 1.96 * sd, pred]
                if not all(map(isfinite, values)) or sd < 0:
                    raise ValueError(f'Invalid estimate in {key}')
                rows.append([label, event, cohort, *values])
    if len(rows) != len(cells):
        raise ValueError('Unrecognised measure or cohort.')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='New CSV file')
    parser.add_argument('--research', type=Path,
                        default=next((q for q in (BASE.parent / 'Research_Data',
                                                  BASE.parent / 'Research_Data.zip',
                                                  BASE / 'Research_Data.zip') if q.exists()),
                                     BASE.parent / 'Research_Data.zip'))
    args = parser.parse_args()
    records = extract(args.research)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(records)
    print(f'Exported {len(records)} combinations to {args.out}.')
