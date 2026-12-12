"""Appendix tables S22-S24 (long format) from the outputs of s16.

The estimates are written to results/competitive_analyses.json by s16; these CSV files are the source of
appendix tables S13 and S14. Aggregate estimates only.
"""
import json
from pathlib import Path

import pandas as pd
from settings import RESULTS


def build(res, outdir=None):
    """Write review_S22..S24 CSVs; returns the number of rows per table."""
    J = res
    outdir = Path(outdir) if outdir is not None else (RESULTS / 'tables')
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(table, section, row, column, est=None, lo=None, hi=None, k=None, I2=None, display=None, source=''):
        rows.append(dict(table=table, section=section, row=row, column=column, estimate=est, ci_low=lo, ci_high=hi,
                         k=k, I2=I2, display=display, source=source))

    def rtxt(e, lo, hi):
        if e is None:
            return ''
        return f"{e:.2f} ({lo:.2f}–{hi:.2f})".replace('-', '−').replace('.', '·')

    def dtxt(x, n=3):
        return f'{x:.{n}f}'.replace('-', '−').replace('.', '·') if x is not None else ''

    # The input S16 file is produced by step 15. Keep full precision for the
    # two imported quantities instead of transcribing rounded reference values.
    basis = pd.read_csv(outdir / 'review_S16_two_stage_by_cohort.csv', float_precision='round_trip')
    def s16(row, column):
        selected = basis.loc[(basis['row'] == row) & (basis['column'] == column)]
        if len(selected) != 1:
            raise ValueError(f'Expected one step-15 S16 row for {row}, {column}')
        return selected.iloc[0]

    # ---- S22 ----
    C = J['cohort_decomposition']
    sec = 'Cohort comparison (HRS vs CHARLS)'
    for lab, key in [('All cells', 'all'), ('Common events', 'common_events'), ('Low grip strength only', 'low_grip'),
                     ('Low grip, common events', 'low_grip_common'), ('Common events, age-standardised to the HRS age distribution', 'age_std'),
                     ('Event-standardised to equal weights', 'event_std')]:
        for coh in ['HRS', 'CHARLS']:
            v = C[coh][key]
            add('S22', sec, lab, coh, v['R'], v['lo'], v['hi'], v.get('k'), None, rtxt(v['R'], v['lo'], v['hi']), f'decomposition/{key}/{coh}')
        d = C['diff'][key]
        add('S22', sec, lab, 'p for difference', d['diff'], None, None, None, None, f'p={d["p"]:.3f}'.replace('.', '·'), f'decomposition/{key}/p')
    # probit coefficients
    sec2 = 'Probit interaction and baseline event coefficients'
    for coh in ['HRS', 'CHARLS']:
        v = C[coh]['probit_int']
        add('S22', sec2, 'Probit interaction coefficient', coh, v['b'], v['lo'], v['hi'], v['k'], None, rtxt(v['b'], v['lo'], v['hi']), 'decomposition/probit_int')
    d = C['diff']['probit_int']
    add('S22', sec2, 'Probit interaction coefficient', 'p for difference', d['diff'], None, None, None, None, f'p={d["p"]:.3f}'.replace('.', '·'), 'decomposition/probit_int/p')
    # within-cohort probit relative latent impact, full precision (table S16: 1·12 and 0·90)
    for coh in ['HRS', 'CHARLS']:
        rp = s16(coh, 'Relative latent impact, probit')['estimate']
        v = C[coh]['probit_int']; be = v['b'] / (rp - 1)
        add('S22', sec2, 'Implied baseline event coefficient', coh, be, None, None, None, None, dtxt(be), 'derived from S16 relative latent impact')
    # age strata
    sec3 = 'Age-specific and age-standardised estimates'
    for coh in ['HRS', 'CHARLS']:
        for lab in ['age_lt75', 'age_ge75']:
            v = C[coh]['age_std']['strata'][lab]
            add('S22', sec3, 'Age <75 years' if lab == 'age_lt75' else 'Age ≥75 years', coh, v['R'], v['lo'], v['hi'], v.get('k'), None, rtxt(v['R'], v['lo'], v['hi']), f'age_std/{lab}')

    # ---- independent validation ----
    V = J.get('independent_validation')
    if V:
        add('S22', 'Independent validation', 'Four cohorts excluding HRS and CHARLS', 'Ratio of odds ratios',
            V['R'], V['lo'], V['hi'], V['k'], V['I2'], rtxt(V['R'], V['lo'], V['hi']), 'independent_validation')

    # ---- S23 ----
    M = J['multilevel']
    sec = 'Pooled ratio of odds ratios'
    for lab, key in [('Two-level model, without MHAS', 'two_level_noMHAS')]:
        v = M[key]
        add('S23', sec, lab, 'Estimate', v['R'], v['lo'], v['hi'], v.get('k'), None, rtxt(v['R'], v['lo'], v['hi']), 'multilevel/' + key)
    ref = s16('Without MHAS', 'Ratio of odds ratios')
    add('S23', sec, 'Two-stage model, without MHAS (reference)', 'Estimate', ref['estimate'],
        ref['ci_low'], ref['ci_high'], ref['k'], ref['I2'], f"{ref['display']}; I² {ref['I2']:.0f}%",
        'review S16 without MHAS')
    v = M['PI_noMHAS']
    add('S23', sec, '95% prediction interval for a new cohort (without MHAS)', 'Estimate', None, v['lo'], v['hi'], v['k'], None, f'{v["lo"]:.2f}–{v["hi"]:.2f}'.replace('-', '−').replace('.', '·'), 'multilevel/PI_noMHAS')
    v2 = M['two_level_noMHAS']
    sec = 'Variance components (two-level model, without MHAS)'
    for lab, key in [('Between cohorts', 'tau2_cohort'), ('Between event types', 'tau2_event')]:
        disp = '<0·0001' if v2[key] < 1e-4 else f'{v2[key]:.4f}'.replace('.', '·')
        add('S23', sec, lab, 'Variance', v2[key], None, None, None, None, disp, 'multilevel/noMHAS/' + key)
    # ---- S24 ----
    CL = J['clinical']; P = J['clinical_pooled']
    sec = 'Risk of new ADL difficulty after hospital admission by grip percentile'
    for coh, v in CL.items():
        if coh == 'MHAS':
            continue
        grid = v['grid']; k10, k90 = str(round(grid[0], 3)), str(round(grid[4], 3))
        add('S24', sec, coh, 'Risk without admission, 10th percentile', None, None, None, v['n'], None, dtxt(100*v['risk_no_event'][k10], 1) + '%', coh + '/risk0_10')
        add('S24', sec, coh, 'Risk with admission, 10th percentile', None, None, None, None, None, dtxt(100*v['risk_event'][k10], 1) + '%', coh + '/risk1_10')
        add('S24', sec, coh, 'Absolute difference, 10th percentile (pp)', 100*v['ard'][k10], None, None, None, None, dtxt(100*v['ard'][k10], 1) + ' (' + dtxt(100*v['ard_se'][k10], 1) + ')', coh + '/ard10')
        add('S24', sec, coh, 'Risk without admission, 90th percentile', None, None, None, None, None, dtxt(100*v['risk_no_event'][k90], 1) + '%', coh + '/risk0_90')
        add('S24', sec, coh, 'Risk with admission, 90th percentile', None, None, None, None, None, dtxt(100*v['risk_event'][k90], 1) + '%', coh + '/risk1_90')
        add('S24', sec, coh, 'Absolute difference, 90th percentile (pp)', 100*v['ard'][k90], None, None, None, None, dtxt(100*v['ard'][k90], 1) + ' (' + dtxt(100*v['ard_se'][k90], 1) + ')', coh + '/ard90')
        add('S24', sec, coh, 'Risk ratio, 10th percentile', v['rr'][k10], None, None, None, None, dtxt(v['rr'][k10], 2), coh + '/rr10')
        add('S24', sec, coh, 'Risk ratio, 90th percentile', v['rr'][k90], None, None, None, None, dtxt(v['rr'][k90], 2), coh + '/rr90')
        add('S24', sec, coh, 'AUC, covariates only', v['auc_base'], None, None, None, None, dtxt(v['auc_base'], 3), coh + '/auc_base')
        add('S24', sec, coh, 'AUC, covariates plus grip', v['auc_grip'], None, None, None, None, dtxt(v['auc_grip'], 3), coh + '/auc_grip')
    add('S24', sec, 'Pooled (HRS, CHARLS, SHARE)', 'Absolute difference, 10th percentile (pp)', 100*P['ard'], None, None, None, None,
        dtxt(100*P['ard'], 1) + ' (' + dtxt(100*P['ard_se'], 1) + ')', 'pooled/ard10')
    add('S24', sec, 'Pooled (HRS, CHARLS, SHARE)', 'Risk ratio, 10th percentile', P['rr'], P['rr_lo'], P['rr_hi'], None, None,
        rtxt(P['rr'], P['rr_lo'], P['rr_hi']), 'pooled/rr10')

    df = pd.DataFrame(rows)
    names = {22: 'cohort_decomposition', 23: 'multilevel', 24: 'clinical_value'}
    counts = {}
    for n, nm in names.items():
        d = df[df.table == f'S{n}']
        d.to_csv(outdir / f'review_S{n}_{nm}.csv', index=False)
        counts[f'S{n}'] = int(len(d))
    return counts


if __name__ == '__main__':
    res = json.loads((RESULTS / 'competitive_analyses.json').read_text())
    print(build(res))
