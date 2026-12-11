"""HRS analytic person-waves: self-respondents aged >=65 living in the community with gait measured, with balance
markers, next-wave outcomes and interval shocks (hospitalisation, new major disease, injurious fall)."""
import numpy as np
import pandas as pd
from settings import CACHE


def prepare():
    p = pd.read_pickle(CACHE / 'hrs_panel.pkl')
    p = p[(p.age >= 65) & (p.proxy == 0) & (p.nh == 0) & p.gait.notna()].copy()
    # balance ladder
    p['passer'] = (p.semi_done == 1).astype(int)
    p['C10'] = np.where(p.passer == 1, (p.semi_comp == 1).astype(float), np.nan)
    p.loc[(p.passer == 1) & p.semi_comp.isna(), 'C10'] = np.nan
    ft = p.ft_time
    p['FTcat'] = np.select([ft < 10, (ft >= 10) & (ft < 30), ft >= 30], ['lt10', '10to30', 'ge30'], default='na')
    p.loc[p.passer != 1, 'FTcat'] = 'na'
    p['FT_lt30'] = np.where(p.FTcat.isin(['lt10', '10to30', 'ge30']), p.FTcat.isin(['lt10', '10to30']).astype(float), np.nan)
    p['FT_masked'] = np.where(p.FTcat.isin(['10to30', 'ge30']), (p.FTcat == '10to30').astype(float), np.nan)
    p['gripz'] = p.groupby('female')['grip'].transform(lambda x: (x - x.mean()) / x.std())
    for c in ['bmi', 'pef', 'conde', 'cesd', 'cogtot', 'educ', 'mobila', 'iadl5a', 'hosp', 'smoken', 'vgactx', 'gripz']:
        p[c + '_m'] = p[c].isna().astype(int)
        p[c + '_i'] = p[c].fillna(p[c].median())
    p['iadl_any'] = (p.iadl5a_i > 0).astype(int)
    p['pef100'] = p.pef_i / 100
    # outcomes
    p['died2'] = (p.f1_iwstat == 5).astype(float)
    p['died4'] = ((p.f1_iwstat == 5) | (p.f2_iwstat == 5)).astype(float)
    p.loc[p.f1_iwstat.isna(), 'died2'] = np.nan
    p.loc[p.f2_iwstat.isna() & (p.f1_iwstat != 5), 'died4'] = np.nan
    p['adl2'] = np.where(p.f1_iwstat == 1, (p.f1_adl5a > 0).astype(float), np.nan)
    p.loc[p.f1_adl5a.isna(), 'adl2'] = np.nan
    p['adl4'] = np.where(p.f2_iwstat == 1, (p.f2_adl5a > 0).astype(float), np.nan)
    p.loc[p.f2_adl5a.isna(), 'adl4'] = np.nan
    # shocks in the interval (reported at w+1)
    p['S_hosp'] = np.where(p.f1_iwstat == 1, p.f1_hosp, np.nan)
    newdx = np.zeros(len(p))
    known = np.zeros(len(p), bool)
    for c in ['hearte', 'stroke', 'cancre', 'lunge']:
        a, b = p[c].values, p['f1_' + c].values
        newdx = np.maximum(newdx, ((a == 0) & (b == 1)).astype(float))
        known |= ~np.isnan(b)
    p['S_newdx'] = np.where((p.f1_iwstat == 1) & known, newdx, np.nan)
    p['S_fallinj'] = np.where(p.f1_iwstat == 1, (p.f1_fallinj == 1).astype(float), np.nan)
    p.loc[p.f1_fall.isna(), 'S_fallinj'] = np.nan
    return p
