"""Step 13. Export the aggregate results to flat CSV tables (results/tables/) for sharing and for the manuscript.
Every value is an aggregate statistic; no row refers to an individual participant.
"""
import json
import numpy as np
import pandas as pd
from settings import RESULTS

# Table order only. Export from aggregate results without importing the model-fitting stack.
CAPACITY_ORDER = ['low_grip', 'slow_gait', 'semi_fail', 'chair_slow']

T = RESULTS / 'tables'
T.mkdir(parents=True, exist_ok=True)
J = lambda name: json.loads((RESULTS / name).read_text())
MEASURE = {'low_grip': 'Low grip strength (sex-specific lowest tertile)', 'low_grip_ew': 'Low grip strength (EWGSOP2 cut-offs)',
           'slow_gait': 'Slow gait (<0.8 m/s)', 'semi_fail': 'Semi-tandem stand not held 10 s', 'chair_slow': 'Five chair rises >15 s',
           'frail_fi': 'Frailty index >=0.25', 'FT_lt30': 'Full tandem stand <30 s', 'C10': 'Compensation during semi-tandem stand'}
EVENT = {'S_hosp': 'Hospital admission', 'S_newdx': 'New major disease', 'S_stroke': 'Incident stroke', 'S_cancer': 'Incident cancer',
         'S_hipfx': 'Hip fracture', 'S_fallinj': 'Injurious fall', 'S_fx': 'Fracture', 'S_jointr': 'Joint replacement',
         'S_long': 'Hospital admission >=5 nights', 'S_short': 'Hospital admission <5 nights', 'S_hosp4': 'Hospital admission (4 years)'}
# only the main outcome is modelled (s04); death and ADL difficulty or death are not reported
OUTCOME = {'adl_next': 'New ADL difficulty at next interview'}


def pooled_row(label, group, p, scale='ratio'):
    if p is None:
        return None
    est = p.get('RE_exp', p.get('RE_ratio'))
    lo, hi = p['lo'], p['hi']
    if scale == 'coefficient':
        # A.pool stores exponentiated limits for every link. Report probit on the fitted scale.
        lo = p['RE_coef'] - 1.96 * p['RE_se']
        hi = p['RE_coef'] + 1.96 * p['RE_se']
        est = None
    return {'analysis': label, 'group': group, 'k_cells': p['k'], 'n_cohorts': len(set(p.get('cohorts', []))),
            'cohorts': ';'.join(sorted(set(p.get('cohorts', [])))), 'pooled_coefficient': p.get('RE_coef', np.log(est) if est else None),
            'pooled_se': p.get('RE_se'), 'pooled_exp': est, 'ci_low': lo, 'ci_high': hi, 'I2_pct': p.get('I2_pct'),
            'tau2': p.get('tau2'), 'scale': scale}


def main():
    m = J('main_interaction_cells.json'); cal = J('calibration_summary.json'); rob = J('robustness_capacity.json')
    fi = J('frailty_index_checks.json'); sev = J('event_severity.json'); gc = J('grip_change.json'); de = J('descriptives.json')
    sq = J('shield_quantification.json'); aw = J('attrition_weights.json'); pc = J('prespecified_checks.json')
    flow_o = json.loads((RESULTS / 'sample_flow_other_cohorts.json').read_text())

    # 1. cohort characteristics
    rows = []
    for c, v in de['descriptives'].items():
        r = {k: v[k] for k in v if not isinstance(v[k], (dict, list))}
        r['cohort'] = c; r['waves'] = ';'.join(map(str, v['waves']))
        for s, x in v['shock_pct'].items():
            r[f'event_pct_{s}'] = x; r[f'event_n_{s}'] = v['shock_n'][s]; r[f'event_known_n_{s}'] = v['shock_known_n'][s]
        if c == 'HRS':
            for k, x in v['race_ethnicity_pct'].items():
                r[f'race_ethnicity_pct_{k}'] = x
        if c == 'SHARE':
            r['share_countries'] = ';'.join(v['share_countries'])
        rows.append(r)
    pd.DataFrame(rows).set_index('cohort').reset_index().to_csv(T / 'cohort_characteristics.csv', index=False)
    if 'SHARE' in de['descriptives']:
        pd.DataFrame([{'country': k, 'person_waves': x} for k, x in de['descriptives']['SHARE']['share_person_waves_by_country'].items()]).to_csv(
            T / 'share_person_waves_by_country.csv', index=False)

    # 2. sample flow
    rows = []
    for c, fl in list(de['sample_flow'].items())[:2] + list(flow_o.items()):
        for i, x in enumerate(fl):
            rows.append({'cohort': c, 'order': i + 1, **x})
    for c, x in de['sample_flow']['analytic_with_outcome'].items():
        rows.append({'cohort': c, 'order': 99, 'step': 'vital status and ADL status (survivors) known at next interview', **x})
    pd.DataFrame(rows).sort_values(['cohort', 'order']).to_csv(T / 'sample_flow.csv', index=False)

    # 3. interaction cells
    rows = []
    for r in m['cells']:
        lg, pb, cl = r.get('logit', {}), r.get('probit', {}), r.get('cloglog', {})
        x = {'cohort': r['cohort'], 'outcome': r['outcome'], 'outcome_label': OUTCOME[r['outcome']], 'capacity_measure': r['marker'],
             'capacity_label': MEASURE[r['marker']], 'event': r['shock'], 'event_label': EVENT[r['shock']], 'n_person_waves': r['n'],
             'n_persons': r['persons'], 'n_outcome': r['events'], 'n_event': r['n_shock'], 'n_low_capacity': r['n_marker'],
             'n_low_capacity_with_event': r['n_marker_shock']}
        for k in ['M0S0', 'M0S1', 'M1S0', 'M1S1']:
            x[f'crude_n_{k}'] = r['crude'].get(k, {}).get('n'); x[f'crude_risk_{k}'] = r['crude'].get(k, {}).get('risk')
        x.update({'logit_interaction_coef': lg.get('int_coef'), 'logit_interaction_se': lg.get('int_se'), 'logit_interaction_p': lg.get('p'),
                  'ratio_of_odds_ratios': lg.get('ratio'), 'ratio_ci_low': lg.get('lo'), 'ratio_ci_high': lg.get('hi'),
                  'event_OR_main_effects_model': lg.get('shock_OR_main'), 'capacity_OR_main_effects_model': lg.get('marker_OR_main'),
                  'AI_observed': lg.get('AI_obs'), 'AI_observed_se': lg.get('AI_obs_se'), 'AI_predicted_distance': lg.get('AI_pred')})
        for k in ['M0S0', 'M0S1', 'M1S0', 'M1S1']:
            x[f'std_risk_{k}'] = lg.get('std_risk', {}).get(k)
        x.update({'probit_interaction_coef': pb.get('int_coef'), 'probit_interaction_se': pb.get('int_se'), 'probit_interaction_p': pb.get('p'),
                  'cloglog_interaction_coef': cl.get('int_coef'), 'cloglog_interaction_se': cl.get('int_se'), 'cloglog_interaction_p': cl.get('p')})
        rows.append(x)
    pd.DataFrame(rows).to_csv(T / 'interaction_cells.csv', index=False)
    pd.DataFrame([{'cohort': r['cohort'], 'event': r['shock'], 'n_person_waves': r['n'], 'n_low_capacity_with_event': r['n_marker_shock'],
                   'ratio_of_odds_ratios': r['logit'].get('ratio'), 'ci_low': r['logit'].get('lo'), 'ci_high': r['logit'].get('hi'),
                   'logit_interaction_coef': r['logit'].get('int_coef'), 'logit_interaction_se': r['logit'].get('int_se')}
                  for r in m['sensitivity_EWGSOP2'] if 'int_coef' in r.get('logit', {})]).to_csv(T / 'cells_ewgsop2_grip.csv', index=False)

    # 4. pooled estimates
    P = []
    for key, p in m['pooled'].items():
        o, mk, s = key.split('|')
        P.append(pooled_row(f'by measure and event ({o})', f'{mk}|{s}', p))
    for mk, p in de['pooled_by_marker'].items():
        P.append(pooled_row('by measure, all events (ADL)', mk, p))
    for s, p in de['pooled_capacity_by_shock'].items():
        P.append(pooled_row('capacity measures, by event (ADL)', s, p))
    for c, p in de['pooled_capacity_by_cohort'].items():
        P.append(pooled_row('capacity measures, by cohort (ADL)', c, p))
    P.append(pooled_row('capacity measures, all cells (ADL)', 'capacity', de['pooled_capacity_all']))
    P.append(pooled_row('capacity and frailty index, all cells (ADL)', 'capacity+frail_fi', m['grand_pooled_primary_adl']))
    for link, p in rob['link_robustness'].items():
        P.append(pooled_row('link function, capacity measures', link, p, 'coefficient' if link == 'probit' else 'ratio'))
    for link, p in fi['links_fi'].items():
        P.append(pooled_row('link function, frailty index', link, p, 'coefficient' if link == 'probit' else 'ratio'))
    P.append(pooled_row('EWGSOP2 grip cut-offs', 'low_grip_ew', cal['ewgsop2_pooled']))
    P.append(pooled_row('baseline good self-rated health only, capacity measures', 'capacity', rob['good_health_only']['pooled']))
    P.append(pooled_row('extreme survivor-selection scenario, capacity measures', 'capacity', rob['survivor_bound']['pooled']))
    P.append(pooled_row('extreme survivor-selection scenario, frailty index', 'frail_fi', fi['fi_survivor_bound']))
    P.append(pooled_row('frailty index per 0.1 (continuous)', 'fi', fi['fi_continuous_per_0.1']))
    for s, p in rob['continuous_grip_logit']['pooled'].items():
        P.append(pooled_row('grip per SD lower (continuous), by event', s, p))
    for k in ['long_vs_none_pooled_frail_fi', 'long_vs_none_pooled_low_grip', 'short_vs_none_pooled_frail_fi', 'short_vs_none_pooled_low_grip']:
        if k in sev:
            P.append(pooled_row('cumulative hospital nights', k, sev[k]))
    for k, p in sq['subgroups'].items():
        if k != 'cells' and not k.startswith('difference') and 'RE_coef' in p:
            P.append(pooled_row('subgroup', k, p))
    P.append(pooled_row('complete-case analysis, capacity measures', 'capacity', pc['complete_case']['pooled']))
    P.append(pooled_row('inverse-probability-of-observation weights, capacity measures', 'capacity', aw['capacity']))
    P.append(pooled_row('inverse-probability-of-observation weights, frailty index', 'frail_fi', aw['frailty_index']))
    pd.DataFrame([r for r in P if r]).to_csv(T / 'pooled_estimates.csv', index=False)
    pd.DataFrame([{'cohort': k, **v} for k, v in aw['weights'].items()]).to_csv(T / 'attrition_weights_summary.csv', index=False)
    pd.DataFrame(aw['cells']).to_csv(T / 'cells_attrition_weighted.csv', index=False)
    pd.DataFrame(pc['complete_case']['cells']).to_csv(T / 'cells_complete_case.csv', index=False)
    pd.DataFrame([{'cohort': k, 'covariates_required': ';'.join(v['covariates_required']), 'person_waves_kept': v['person_waves_kept'],
                   'person_waves_all': v['person_waves_all']} for k, v in pc['complete_case']['by_cohort'].items()]).to_csv(T / 'complete_case_summary.csv', index=False)
    g = pc['grip_change_per_SD_lower_grip']
    pd.DataFrame([{'cohort': r['cohort'], 'event': r['shock'], 'n': r['n'], 'n_event': r['n_shock'], 'event_kg_at_mean_grip': r['shock_effect_kg_at_mean']['est'],
                   'event_kg_ci_low': r['shock_effect_kg_at_mean']['lo'], 'event_kg_ci_high': r['shock_effect_kg_at_mean']['hi'],
                   'interaction_kg_per_SD_lower_grip': r['interaction_kg_per_SD_lower_grip']['est'], 'interaction_ci_low': r['interaction_kg_per_SD_lower_grip']['lo'],
                   'interaction_ci_high': r['interaction_kg_per_SD_lower_grip']['hi'], 'interaction_se': r['interaction_kg_per_SD_lower_grip']['se'],
                   'interaction_p': r['interaction_kg_per_SD_lower_grip']['p']} for r in g['cells']]
                 + [{'cohort': 'pooled', 'interaction_kg_per_SD_lower_grip': g['pooled_kg']['kg'], 'interaction_ci_low': g['pooled_kg']['lo'],
                     'interaction_ci_high': g['pooled_kg']['hi']}]).to_csv(T / 'grip_change_per_SD_lower_grip.csv', index=False)
    pd.DataFrame([{'contrast': k, **v} for k, v in sq['subgroups'].items() if k.startswith('difference')]).to_csv(T / 'subgroup_differences.csv', index=False)
    pd.DataFrame(sq['subgroups']['cells']).to_csv(T / 'cells_subgroups.csv', index=False)

    # 5. calibration
    rows = []
    for k, v in [('capacity measures', cal['calibration_capacity']), ('frailty index', cal['calibration_fi']),
                 ('masked balance measures', cal['calibration_masked']), ('capacity measures and frailty index', m['calibration_primary_adl'])]:
        rows.append({'set': k, 'k_cells': v['k'], 'slope': v['slope'], 'slope_ci_low': v['slope_lo'], 'slope_ci_high': v['slope_hi'],
                     'intercept_pp': v['intercept_pp'], 'excess_AI_pp': v['excess_AI_pp_RE']['est'], 'excess_ci_low': v['excess_AI_pp_RE']['lo'],
                     'excess_ci_high': v['excess_AI_pp_RE']['hi'], 'share_observed_above_predicted': v['share_obs_gt_pred']})
    pd.DataFrame(rows).to_csv(T / 'calibration.csv', index=False)

    # 6-7. shield quantification
    rows = []
    for nm in ['capacity', 'frailty_index', 'masked_balance'] + CAPACITY_ORDER:
        v = sq[nm]; a = v['additive_interaction_pp']
        r = {'set': nm, 'k_cells': a['k_cells'], 'AI_observed_pp': a['observed'], 'AI_observed_ci_low': a['observed_lo'], 'AI_observed_ci_high': a['observed_hi'],
             'AI_predicted_distance_pp': a['predicted_distance_k1'], **{f'AI_predicted_shield_k{k}_pp': x for k, x in a['predicted_shield'].items()},
             'implied_k': a['implied_k'], 'implied_k_ci_low': a['implied_k_lo'], 'implied_k_ci_high': a['implied_k_hi']}
        for k in ['1.0', '1.25', '1.5', '2.0']:
            e = a[f'excess_vs_k{k}']; r[f'excess_vs_k{k}_pp'] = e['est']; r[f'excess_vs_k{k}_ci_low'] = e['lo']; r[f'excess_vs_k{k}_ci_high'] = e['hi']
        for link in ['logit', 'probit']:
            z2 = v[f'relative_latent_impact_{link}_from_pooled_coefficients']
            r.update({f'R_{link}_from_pooled_coefficients': z2['R'], f'R_{link}_from_pooled_coefficients_ci_low': z2['lo'],
                      f'R_{link}_from_pooled_coefficients_ci_high': z2['hi'], f'event_coef_pooled_{link}': z2['event_coef_pooled']})
            z = v[f'relative_latent_impact_{link}']
            r.update({f'R_{link}': z['R'], f'R_{link}_ci_low': z['lo'], f'R_{link}_ci_high': z['hi'], f'R_{link}_k_cells': z['k_cells'], f'R_{link}_I2_pct': z['I2_pct']})
        rows.append(r)
    pd.DataFrame(rows).to_csv(T / 'shield_quantification.csv', index=False)
    pd.DataFrame([{'cohort': r['cohort'], 'capacity_measure': r['marker'], 'event': r['shock'], 'n_person_waves': r['n'], 'AI_observed': r['AI_obs'],
                   'AI_observed_se': r['AI_obs_se'], 'AI_predicted_distance': r['AI_pred_distance'], 'AI_predicted_shield_k1.5': r['AI_shield_k1.5'],
                   'AI_predicted_shield_k2': r['AI_shield_k2'], 'R_logit': r['logit']['R'], 'R_logit_se': r['logit']['R_se'],
                   'event_coef_high_capacity_logit': r['logit']['bS'], 'event_coef_high_capacity_logit_se': r['logit']['bS_se'],
                   'R_probit': r['probit']['R'], 'R_probit_se': r['probit']['R_se'],
                   'event_coef_high_capacity_probit': r['probit']['bS'], 'event_coef_high_capacity_probit_se': r['probit']['bS_se']}
                  for r in sq['cells']]).to_csv(T / 'shield_cells.csv', index=False)
    ge = sq['grip_measurement_error']
    pd.DataFrame([{'sample': k, **v} for k, v in ge['test_retest'].items()] +
                 [{'sample': 'interaction per SD lower grip, observed', **ge['ratio_per_SD_observed']},
                  {'sample': f"interaction per SD lower grip, corrected (r = {ge['r_used']:.3f})", **ge['ratio_per_SD_corrected']}]).to_csv(
        T / 'grip_measurement_error.csv', index=False)

    # 8. severity
    rows = []
    for k, v in sev['nights_by_marker'].items():
        c, mk = k.split('|')
        for lvl, x in v.items():
            rows.append({'cohort': c, 'marker': mk, 'marker_level': int(lvl), **x})
    pd.DataFrame(rows).to_csv(T / 'hospital_nights_by_marker.csv', index=False)
    pd.DataFrame([{'contrast': k, **x} for k in ['long_vs_none', 'short_vs_none'] for x in sev[k]] + [{'contrast': 'dose_log1p_nights', **x} for x in sev['dose']]).to_csv(
        T / 'hospital_stay_interactions.csv', index=False)

    # 9-11. grip change, FI exposure, restricted analyses
    pd.DataFrame([{'cohort': r['cohort'], 'event': r['shock'], 'modifier': r['modifier'], 'n': r['n'], 'n_event': r['n_shock'],
                   'n_modifier_with_event': r['n_mod_shock'], 'event_kg_modifier0': r['shock_kg_M0']['est'], 'event_kg_ci_low': r['shock_kg_M0']['lo'],
                   'event_kg_ci_high': r['shock_kg_M0']['hi'], 'interaction_kg': r['interaction_kg']['est'], 'interaction_ci_low': r['interaction_kg']['lo'],
                   'interaction_ci_high': r['interaction_kg']['hi'], 'interaction_se': r['interaction_kg']['se'], 'interaction_p': r['interaction_kg']['p']}
                  for r in gc['cells']]).to_csv(T / 'grip_change_cells.csv', index=False)
    pd.DataFrame([{'modifier': k, **v} for k, v in gc['pooled_interaction_kg'].items()]).to_csv(T / 'grip_change_pooled.csv', index=False)
    pd.DataFrame([{'cohort': k, **v} for k, v in fi['exposure_and_baseline_risk'].items()]).to_csv(T / 'frailty_exposure_baseline_risk.csv', index=False)
    pd.DataFrame([{'analysis': 'good self-rated health', **x} for x in rob['good_health_only']['cells']] +
                 [{'analysis': 'extreme survivor-selection scenario', **x} for x in rob['survivor_bound']['cells']]).to_csv(T / 'cells_restricted_analyses.csv', index=False)
    pd.DataFrame(rob['continuous_grip_logit']['cells']).to_csv(T / 'cells_continuous_grip.csv', index=False)
    print(sorted(p.name for p in T.iterdir()))


if __name__ == '__main__':
    main()
