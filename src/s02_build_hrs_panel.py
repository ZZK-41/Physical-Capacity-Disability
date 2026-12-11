"""Step 2. HRS person-wave panel: one row per person and physical-measure wave (waves 8-14, 2006-2018), with
follow-up variables from waves w+1 and w+2.

Inputs : cache/hhrs_pm.pkl (Gateway Harmonized HRS), cache/rand_core.pkl (RAND HRS Longitudinal File).
Output : cache/hrs_panel.pkl (individual level; keep local).
"""
import numpy as np
import pandas as pd
from settings import CACHE


def num(s):
    return pd.to_numeric(s, errors='coerce')


def col(df, name):
    return num(df[name]) if name in df.columns else pd.Series(np.nan, index=df.index)


def build():
    pm = pd.read_pickle(CACHE / 'hhrs_pm.pkl').set_index('hhidpn')
    rd = pd.read_pickle(CACHE / 'rand_core.pkl').set_index('hhidpn')
    rd = rd.reindex(pm.index.union(rd.index))
    pm = pm.reindex(rd.index)
    rows = []
    for w in range(8, 15):
        d = pd.DataFrame(index=rd.index)
        d['wave'] = w
        d['year'] = 1990 + 2 * w
        d['inw_pm'] = col(pm, f'inw{w}pm')
        d['iwstat'] = col(rd, f'r{w}iwstat')
        d['age'] = col(rd, f'r{w}agey_b')
        d['female'] = (col(rd, 'ragender') == 2).astype(float)
        race = col(rd, 'raracem'); hisp = col(rd, 'rahispan')
        d['race_black'] = ((race == 2) & (hisp != 1)).astype(float)
        d['race_other'] = ((race == 3) & (hisp != 1)).astype(float)
        d['hispanic'] = (hisp == 1).astype(float)
        d['educ'] = col(rd, 'raedyrs')
        d['proxy'] = col(rd, f'r{w}proxy')
        d['nh'] = col(rd, f'r{w}nhmliv')
        d['wtresp'] = col(rd, f'r{w}wtresp')
        wt = col(pm, f'r{w}wspeed')
        d['gait'] = np.where(wt > 0, 2.5 / wt, np.nan)          # m/s over the 2.5 m (98.5 inch) course
        d.loc[d['gait'] > 3, 'gait'] = np.nan
        d['walkaid'] = col(pm, f'r{w}walkaid')
        d['grip'] = col(pm, f'r{w}gripsum')                      # kg, harmonised summary value
        d.loc[(d['grip'] <= 0) | (d['grip'] > 100), 'grip'] = np.nan
        d['pef'] = col(pm, f'r{w}puff')
        d.loc[(d['pef'] <= 0) | (d['pef'] > 900), 'pef'] = np.nan
        d['bmi'] = col(rd, f'r{w}pmbmi')
        d.loc[(d['bmi'] < 12) | (d['bmi'] > 70), 'bmi'] = np.nan
        d['semi_done'] = col(pm, f'r{w}semidone')                # 1 = semi-tandem held 10 s
        d['semi_time'] = col(pm, f'r{w}semitan')
        d['semi_comp'] = col(pm, f'r{w}semitanc')                # 1 = compensatory movement observed
        d['ft_time'] = col(pm, f'r{w}fulltan')
        d['ft_done'] = col(pm, f'r{w}fulldone')
        d['ft_comp'] = col(pm, f'r{w}fulltanc')
        d['sbs_done'] = col(pm, f'r{w}sbsdone')
        d['bal_unsafe'] = col(pm, f'r{w}balsft')
        d['bal_score'] = col(pm, f'r{w}balance')
        for s in ['adl5a', 'iadl5a', 'mobila', 'lgmusa', 'conde', 'cesd', 'cogtot', 'shlt', 'smoken',
                  'vgactx', 'hosp', 'hspnit', 'hearte', 'stroke', 'cancre', 'lunge', 'diabe', 'hibpe',
                  'arthre', 'psyche']:
            d[s] = col(rd, f'r{w}{s}')
        d['fall'] = col(pm, f'r{w}fall')
        d['hipe'] = col(pm, f'r{w}hipe')
        d['iwendy'] = col(rd, f'r{w}iwendy'); d['iwendm'] = col(rd, f'r{w}iwendm')
        for k in (1, 2):
            v = w + k
            if v > 15:
                continue
            p = f'f{k}_'
            d[p + 'iwstat'] = col(rd, f'r{v}iwstat')
            for s in ['adl5a', 'iadl5a', 'mobila', 'lgmusa', 'hosp', 'hspnit', 'conde', 'hearte', 'stroke',
                      'cancre', 'lunge', 'diabe', 'nhmliv', 'proxy', 'shlt']:
                d[p + s] = col(rd, f'r{v}{s}')
            d[p + 'fall'] = col(pm, f'r{v}fall') if f'r{v}fall' in pm.columns else np.nan
            d[p + 'fallinj'] = col(pm, f'r{v}fallinj') if f'r{v}fallinj' in pm.columns else np.nan
            d[p + 'hipe'] = col(pm, f'r{v}hipe') if f'r{v}hipe' in pm.columns else np.nan
            if v <= 14:
                d[p + 'semi_done'] = col(pm, f'r{v}semidone')
                d[p + 'semi_comp'] = col(pm, f'r{v}semitanc')
                d[p + 'ft_time'] = col(pm, f'r{v}fulltan')
                wt2 = col(pm, f'r{v}wspeed')
                d[p + 'gait'] = np.where(wt2 > 0, 2.5 / wt2, np.nan)
                d[p + 'inw_pm'] = col(pm, f'inw{v}pm')
        d['raddate'] = col(rd, 'raddate')
        d['radyear'] = col(rd, 'radyear')
        rows.append(d.reset_index())
    panel = pd.concat(rows, ignore_index=True)
    panel = panel[panel['inw_pm'] == 1].copy()
    panel.to_pickle(CACHE / 'hrs_panel.pkl')
    return panel


if __name__ == '__main__':
    p = build()
    print(p.shape)
    print(p.groupby('wave').size())
