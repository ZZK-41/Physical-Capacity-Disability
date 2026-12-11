"""CHARLS analytic person-waves (Harmonized CHARLS D; physical-measure waves 1-3 = 2011, 2013, 2015; outcomes to
wave 4 = 2018): respondents aged >=60 with gait measured, with balance and chair-rise markers, next-wave outcomes and
interval shocks."""
import numpy as np
import pandas as pd
from settings import CACHE


def num(s):
    return pd.to_numeric(s, errors='coerce')


def build():
    df = pd.read_pickle(CACHE / 'hcharls.pkl')
    g = lambda c: num(df[c]) if c in df.columns else pd.Series(np.nan, index=df.index)
    rows = []
    for w in (1, 2, 3):
        d = pd.DataFrame({'pid': df['ID'].astype(str), 'wave': w})
        d['iwstat'] = g(f'r{w}iwstat').values
        d['age'] = g(f'r{w}agey').values
        d['female'] = (g('ragender') == 2).astype(float).values
        d['educ'] = g('raeduc_c').values
        d['rural'] = g('h1rural').values
        wt = g(f'r{w}wspeed').values
        d['gait'] = np.where(wt > 0, 2.5 / wt, np.nan)
        d.loc[d.gait > 3, 'gait'] = np.nan
        d['grip'] = g(f'r{w}gripsum').values
        d.loc[(d.grip <= 0) | (d.grip > 90), 'grip'] = np.nan
        d['pef'] = g(f'r{w}puff').values
        d.loc[(d.pef <= 0) | (d.pef > 900), 'pef'] = np.nan
        d['bmi'] = g(f'r{w}mbmi').values
        d.loc[(d.bmi < 12) | (d.bmi > 60), 'bmi'] = np.nan
        d['chair5'] = g(f'r{w}chr5sec').values
        d.loc[(d.chair5 <= 0) | (d.chair5 > 60), 'chair5'] = np.nan
        d['semi_done'] = g(f'r{w}semidone').values
        d['semi_comp'] = g(f'r{w}semitanc').values
        d['ft_time'] = g(f'r{w}fulltan').values
        d['adl5a'] = g(f'r{w}adlab_c').values          # six-item ADL scale, any difficulty
        d['mobila'] = g(f'r{w}mobilsev').values
        d['iadl5a'] = g(f'r{w}iadlza').values if f'r{w}iadlza' in df.columns else np.nan
        conds = ['hearte', 'stroke', 'cancre', 'lunge', 'diabe', 'hibpe', 'arthre']
        d['conde'] = np.nansum(np.column_stack([g(f'r{w}{c}').values for c in conds]), axis=1)
        for c in conds:
            d[c] = g(f'r{w}{c}').values
        d['cesd'] = g(f'r{w}cesd10').values
        d['cogtot'] = g(f'r{w}tr20').values
        d['smoken'] = g(f'r{w}smoken').values
        d['vgactx'] = g(f'r{w}vgact_c').values
        d['hosp'] = g(f'r{w}hosp1y').values
        for k in (1, 2):
            v = w + k
            if v > 4:
                continue
            p = f'f{k}_'
            d[p + 'iwstat'] = g(f'r{v}iwstat').values
            d[p + 'adl5a'] = g(f'r{v}adlab_c').values
            d[p + 'hosp'] = g(f'r{v}hosp1y').values
            for c in ['hearte', 'stroke', 'cancre', 'lunge']:
                d[p + c] = g(f'r{v}{c}').values
            if v <= 3:
                d[p + 'semi_done'] = g(f'r{v}semidone').values
                d[p + 'inw_pm'] = g(f'r{v}semidone').notna().astype(float).values
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def prepare():
    p = build()
    p = p[(p.iwstat == 1) & (p.age >= 60) & p.gait.notna()].copy()
    p['passer'] = (p.semi_done == 1).astype(int)
    p['C10'] = np.where((p.passer == 1) & p.semi_comp.isin([0, 1]), (p.semi_comp == 1).astype(float), np.nan)
    ft = p.ft_time
    p['FTcat'] = np.select([ft < 10, (ft >= 10) & (ft < 30), ft >= 30], ['lt10', '10to30', 'ge30'], default='na')
    p.loc[p.passer != 1, 'FTcat'] = 'na'
    p['FT_lt30'] = np.where(p.FTcat != 'na', p.FTcat.isin(['lt10', '10to30']).astype(float), np.nan)
    p['FT_masked'] = np.where(p.FTcat.isin(['10to30', 'ge30']), (p.FTcat == '10to30').astype(float), np.nan)
    p['gripz'] = p.groupby('female')['grip'].transform(lambda x: (x - x.mean()) / x.std())
    for c in ['bmi', 'pef', 'conde', 'cesd', 'cogtot', 'educ', 'mobila', 'iadl5a', 'hosp', 'smoken', 'vgactx', 'gripz', 'rural']:
        p[c + '_m'] = p[c].isna().astype(int)
        p[c + '_i'] = p[c].fillna(p[c].median() if p[c].notna().any() else 0)
    p['adl2'] = np.where((p.f1_iwstat == 1) & p.f1_adl5a.notna(), (p.f1_adl5a > 0).astype(float), np.nan)
    p['S_hosp'] = np.where(p.f1_iwstat == 1, p.f1_hosp, np.nan)
    newdx = np.zeros(len(p)); known = np.zeros(len(p), bool)
    for c in ['hearte', 'stroke', 'cancre', 'lunge']:
        a, b = p[c].values, p['f1_' + c].values
        newdx = np.maximum(newdx, ((a == 0) & (b == 1)).astype(float)); known |= ~np.isnan(b)
    p['S_newdx'] = np.where((p.f1_iwstat == 1) & known, newdx, np.nan)
    return p
