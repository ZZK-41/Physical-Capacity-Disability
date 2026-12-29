"""Step 9. Sample derivation, cohort characteristics and marker-level and event-level pooled summaries.

Outputs: results/descriptives.json (aggregate counts, means and pooled estimates only).
"""
import json
import numpy as np
import pandas as pd
import analysis_core as A
import cohort_charls
import cohort_hrs
from settings import CACHE

YEARS = {'HRS': '2006–2020', 'CHARLS': '2011–2018', 'ELSA': '2004–2019', 'SHARE': '2004–2020', 'KLoSA': '2006–2020', 'MHAS': '2012–2015'}
COUNTRY = {'HRS': 'USA', 'CHARLS': 'China', 'ELSA': 'England', 'SHARE': '28 European countries and Israel (ADL analysis excludes Ireland)', 'KLoSA': 'South Korea', 'MHAS': 'Mexico'}
SHOCKS = A.SHOCKS6
SHARE_COUNTRY = {'AT': 'Austria', 'BG': 'Bulgaria', 'Bf': 'Belgium', 'Bn': 'Belgium', 'CY': 'Cyprus', 'CZ': 'Czech Republic', 'Cf': 'Switzerland',
                 'Cg': 'Switzerland', 'Ci': 'Switzerland', 'DE': 'Germany', 'DK': 'Denmark', 'EE': 'Estonia', 'ES': 'Spain', 'Eg': 'Spain',
                 'F1': 'France', 'FR': 'France', 'FI': 'Finland', 'GR': 'Greece', 'HR': 'Croatia', 'HU': 'Hungary', 'IE': 'Ireland', 'IT': 'Italy',
                 'Ia': 'Israel', 'Ih': 'Israel', 'Ir': 'Israel', 'LT': 'Lithuania', 'LU': 'Luxembourg', 'LV': 'Latvia', 'MT': 'Malta',
                 'NL': 'Netherlands', 'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'SE': 'Sweden', 'SI': 'Slovenia', 'SK': 'Slovakia'}


def flow_hrs():
    p = pd.read_pickle(CACHE / 'hrs_panel.pkl')
    steps = [('physical-measure wave, interviewed', p.iwstat == 1), ('aged 65 years or older', p.age >= 65), ('self-respondent', p.proxy == 0),
             ('living in the community', p.nh == 0), ('gait speed measured', p.gait.notna()), ('no ADL difficulty at baseline', p.adl5a == 0)]
    return _flow(p, 'hhidpn', steps)


def flow_charls():
    p = cohort_charls.build()
    steps = [('interviewed at baseline wave', p.iwstat == 1), ('aged 60 years or older', p.age >= 60), ('gait speed measured', p.gait.notna()),
             ('no ADL difficulty at baseline', p.adl5a == 0)]
    return _flow(p, 'pid', steps)


def _flow(p, idc, steps):
    keep = pd.Series(True, index=p.index); out = []
    for label, cond in steps:
        keep &= cond.fillna(False)
        out.append({'step': label, 'person_waves': int(keep.sum()), 'persons': int(p.loc[keep, idc].nunique())})
    return out


def main():
    data = A.load_all()
    desc = {}
    for c, d in data.items():
        a = d[d.adl_next.notna() | (d.died_next == 1)]
        cut = d.groupby('female')['grip'].quantile(1 / 3)
        desc[c] = {'country': COUNTRY[c], 'years': YEARS[c], 'waves': sorted(int(w) for w in a.wave.unique()),
                   'person_waves': int(len(a)), 'persons': int(a.pid.nunique()),
                   'person_waves_per_person_mean': float(len(a) / a.pid.nunique()),
                   'age_mean': float(a.age.mean()), 'age_sd': float(a.age.std()), 'age_ge75_pct': float(100 * (a.age >= 75).mean()),
                   'female_n': int((a.female == 1).sum()), 'female_pct': float(100 * a.female.mean()),
                   'grip_mean_kg_women': float(a.loc[a.female == 1, 'grip'].mean()), 'grip_sd_kg_women': float(a.loc[a.female == 1, 'grip'].std()),
                   'grip_mean_kg_men': float(a.loc[a.female == 0, 'grip'].mean()), 'grip_sd_kg_men': float(a.loc[a.female == 0, 'grip'].std()),
                   'low_grip_cutoff_kg_women': float(cut.get(1.0, np.nan)), 'low_grip_cutoff_kg_men': float(cut.get(0.0, np.nan)),
                   'low_grip_n': int((a.low_grip == 1).sum()), 'low_grip_pct': float(100 * a.low_grip.mean()),
                   'slow_gait_pct': float(100 * a.slow_gait.mean()) if 'slow_gait' in a and a.slow_gait.notna().any() else None,
                   'semi_fail_pct': float(100 * a.semi_fail.mean()) if 'semi_fail' in a and a.semi_fail.notna().any() else None,
                   'chair_slow_pct': float(100 * a.chair_slow.mean()) if 'chair_slow' in a and a.chair_slow.notna().any() else None,
                   **{f'{m}_n': int((a[m] == 1).sum()) for m in ['slow_gait', 'semi_fail', 'chair_slow'] if m in a and a[m].notna().any()},
                   **{f'{m}_measured_n': int(a[m].notna().sum()) for m in ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow', 'frail_fi'] if m in a and a[m].notna().any()},
                   'adl_next_known_n': int(a.adl_next.notna().sum()), 'died_next_known_n': int(a.died_next.notna().sum()),
                   'shock_known_n': {s: int(a[s].notna().sum()) for s in SHOCKS if s in a and a[s].notna().sum() > 500},
                   'conditions_mean': float(a.conde.mean()), 'conditions_sd': float(a.conde.std()),
                   'fi_mean': float(a.fi.mean()) if 'fi' in a and a.fi.notna().any() else None,
                   'fi_sd': float(a.fi.std()) if 'fi' in a and a.fi.notna().any() else None,
                   'frail_n': int((a.frail_fi == 1).sum()) if 'frail_fi' in a and a.frail_fi.notna().any() else None,
                   'frail_pct': float(100 * a.frail_fi.mean()) if 'frail_fi' in a and a.frail_fi.notna().any() else None,
                   'adl_next_n': int((a.adl_next == 1).sum()), 'adl_next_pct': float(100 * a.adl_next.mean()),
                   'died_next_n': int((a.died_next == 1).sum()), 'died_next_pct': float(100 * a.died_next.mean()),
                   'shock_n': {s: int((a[s] == 1).sum()) for s in SHOCKS if s in a and a[s].notna().sum() > 500},
                   'shock_pct': {s: float(100 * a[s].mean()) for s in SHOCKS if s in a and a[s].notna().sum() > 500}}
        if c == 'SHARE':
            cc = a.pid.str.slice(0, 2).map(SHARE_COUNTRY)
            desc[c]['share_countries'] = sorted(cc.dropna().unique().tolist())
            desc[c]['share_country_count'] = int(cc.nunique())
            cc_adl = cc[a.adl_next.notna()]
            assert cc.notna().all() and set(cc) - set(cc_adl) == {'Ireland'}
            assert cc_adl.nunique() == 28 and cc.nunique() == 29
            desc[c]['share_person_waves_by_country'] = {k: int(v) for k, v in cc.value_counts().items()}
    hp = cohort_hrs.prepare()[['hhidpn', 'wave', 'race_black', 'race_other', 'hispanic']].rename(columns={'hhidpn': 'pid'})
    hp = hp.assign(pid=hp.pid.astype(str))
    ah = data['HRS'][data['HRS'].adl_next.notna() | (data['HRS'].died_next == 1)][['pid', 'wave']].merge(hp, on=['pid', 'wave'], how='left')
    desc['HRS']['race_ethnicity_pct'] = {'non-Hispanic Black': float(100 * ah.race_black.mean()), 'non-Hispanic other race': float(100 * ah.race_other.mean()),
                                         'Hispanic': float(100 * ah.hispanic.mean()),
                                         'non-Hispanic White': float(100 * (1 - ah.race_black - ah.race_other - ah.hispanic).mean())}
    main_res = json.loads((A.OUT / 'main_interaction_cells.json').read_text())
    cells = [r for r in main_res['cells'] if r['outcome'] == 'adl_next' and 'int_coef' in r.get('logit', {})]
    by_marker = {}
    for m in A.MARKERS:
        rows = [r for r in cells if r['marker'] == m and r['shock'] in A.SHOCKS6]
        if len(rows) >= 2:
            p = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
            p['n_cohorts'] = len(set(p['cohorts'])); p['shocks'] = sorted({r['shock'] for r in rows})
            by_marker[m] = p
    by_shock = {}
    for s in SHOCKS:
        rows = [r for r in cells if r['shock'] == s and r['marker'] in A.CAPACITY]
        if len(rows) >= 2:
            by_shock[s] = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
    by_cohort = {}
    for c in A.COHORTS:
        rows = [r for r in cells if r['cohort'] == c and r['marker'] in A.CAPACITY and r['shock'] in A.SHOCKS6]
        if len(rows) >= 2:
            by_cohort[c] = A.pool([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows], [r['cohort'] for r in rows])
    cap = [r for r in cells if r['marker'] in A.CAPACITY and r['shock'] in A.SHOCKS6]
    res = {'descriptives': desc, 'pooled_by_marker': by_marker, 'pooled_capacity_by_shock': by_shock, 'pooled_capacity_by_cohort': by_cohort,
           'pooled_capacity_all': A.pool([r['logit']['int_coef'] for r in cap], [r['logit']['int_se'] for r in cap], [r['cohort'] for r in cap]),
           'total_person_waves': int(sum(v['person_waves'] for v in desc.values())), 'total_persons': int(sum(v['persons'] for v in desc.values())),
           'sample_flow': {'HRS': flow_hrs(), 'CHARLS': flow_charls(),
                           'analytic_with_outcome': {c: {'person_waves': v['person_waves'], 'persons': v['persons']} for c, v in desc.items()}}}
    (A.OUT / 'descriptives.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    r = main()
    for c, v in r['descriptives'].items():
        print(c, v['person_waves'], v['persons'], round(v['age_mean'], 1), round(v['female_pct'], 1))
    print('TOTAL', r['total_person_waves'], r['total_persons'], 'SHARE countries', r['descriptives']['SHARE']['share_country_count'])
    p = r['pooled_capacity_all']; print('CAPACITY ALL k=%d %.3f (%.3f-%.3f)' % (p['k'], p['RE_exp'], p['lo'], p['hi']))
