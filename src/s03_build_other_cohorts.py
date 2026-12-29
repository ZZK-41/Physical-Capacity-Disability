"""Step 3. Person-wave panels for SHARE, KLoSA, MHAS and ELSA from the Gateway harmonised files: baseline capacity
(grip; gait speed in ELSA, SHARE waves 1-2 [measured from age 75-76 years] and MHAS [subsample]; balance and chair rise where measured),
covariates, frailty-index items, events between baseline and the next wave, and next-wave outcomes.

Inputs : Harmonized SHARE (F.2), Harmonized KLoSA (E.2), Harmonized MHAS (C.2), Harmonized ELSA (G.3).
Outputs: cache/{share,klosa,mhas,elsa}_A.pkl (individual level; keep local) and
         results/sample_flow_other_cohorts.json (aggregate counts at each selection step).
Run    : python s03_build_other_cohorts.py [SHARE KLoSA MHAS ELSA]   (SHARE takes about 10 minutes)
"""
import json
import sys
import numpy as np
import pandas as pd
import pyreadstat
from settings import CACHE, RESULTS, raw

CONDS = ['hearte', 'stroke', 'cancre', 'lunge', 'diabe', 'hibpe', 'arthre', 'psyche']
FI_ITEMS = ['walk100a', 'walk1a', 'walksa', 'climsa', 'clim1a', 'chaira', 'stoopa', 'lifta', 'dimea', 'armsa', 'pusha',
            'moneya', 'medsa', 'shopa', 'mealsa', 'phonea', 'mapa']

SPEC = {
    'SHARE': dict(file='share_gateway', id='mergeid', pairs={1: 2, 2: 4, 4: 5, 5: 6, 6: 7, 7: 8}, adl='adla', dep='eurod', bmi='bmi',
                  hosp='hosp1y', nights='hspnit1y', hip_new='hip', fallinj=None, chair='chr5sec', gait='wspeed', course=2.5, semi=None),
    'KLoSA': dict(file='klosa_gateway', id='pid', pairs={w: w + 1 for w in range(1, 8)}, adl='adlfiveb', dep=('cesd10a', 'cesd10b'),
                  bmi='bmi', hosp=None, hip_ever='hipe_k', fallinj='fallinj', chair=None, gait=None, semi=None),
    'MHAS': dict(file='mhas_gateway', id='unhhidnp', pairs={3: 4}, adl='adla', dep='cesd_m', bmi='mbmi', hosp='hosp1y', nights='hspnit1y',
                 fx_new='hip_m', fallinj='fallinj', chair=None, gait='wspeed', course=3.0, semi=None),
    'ELSA': dict(file='elsa_gateway', id='idauniq', pairs={2: 3, 4: 5, 6: 7, 8: 9}, adl='adla', dep='cesd', bmi='mbmi', hosp=None,
                 hip_new='hips', fallinj='fallinj', chair='chr5sec', gait='wspeed', course=2.44, semi='semitan'),
}


def num(s):
    return pd.to_numeric(s, errors='coerce')


def fi_core(g, w, cols_present):
    """Deficit count and number of non-missing deficits from conditions, mobility, IADL and self-rated health."""
    mats = []
    for c in CONDS + FI_ITEMS:
        if f'r{w}{c}' in cols_present:
            x = g(f'r{w}{c}').values; mats.append(np.where(np.isnan(x), np.nan, (x >= 1).astype(float)))
    if f'r{w}shlt' in cols_present:
        x = g(f'r{w}shlt').values; mats.append(np.where(np.isnan(x), np.nan, (x >= 4).astype(float)))
    M = np.column_stack(mats)
    return np.nansum(M, axis=1), np.sum(~np.isnan(M), axis=1)


def build(name):
    sp = SPEC[name]
    src = raw(sp['file'])
    _, meta = pyreadstat.read_dta(str(src), metadataonly=True)
    cols = set(meta.column_names)
    stems = ['iwstat', 'agey', 'proxy', 'nhmliv', 'gripsum', sp['adl'], 'smoken', 'tr20', 'shlt', 'bmi', 'mbmi'] + CONDS + FI_ITEMS
    for k in ['hosp', 'nights', 'hip_new', 'hip_ever', 'fx_new', 'fallinj', 'chair', 'gait', 'semi']:
        if sp.get(k):
            stems.append(sp[k])
    if sp.get('fallinj'):
        stems.append('fall')
    deps = sp['dep'] if isinstance(sp['dep'], tuple) else (sp['dep'],)
    stems += list(deps)
    waves = sorted(set(sp['pairs']) | set(sp['pairs'].values()))
    use = [sp['id'], 'ragender', 'raeducl'] + [f'r{w}{s}' for w in waves for s in stems if f'r{w}{s}' in cols]
    use = list(dict.fromkeys(c for c in use if c in cols))
    if name == 'SHARE':
        assert 'r3iwstat' in cols
        use = list(dict.fromkeys(use + ['r3iwstat']))
    df, _ = pyreadstat.read_dta(str(src), usecols=use, apply_value_formats=False)
    g = lambda c: num(df[c]) if c in df.columns else pd.Series(np.nan, index=df.index)
    rows = []
    for w, v in sp['pairs'].items():
        d = pd.DataFrame({'pid': df[sp['id']].astype(str).values, 'wave': w})
        d['cohort'] = name
        d['iwstat'] = g(f'r{w}iwstat').values; d['age'] = g(f'r{w}agey').values
        d['female'] = (g('ragender') == 2).astype(float).values; d['educ'] = g('raeducl').values
        d['proxy'] = g(f'r{w}proxy').values; d['nh'] = g(f'r{w}nhmliv').values
        d['grip'] = g(f'r{w}gripsum').values
        d.loc[(d.grip <= 0) | (d.grip > 100), 'grip'] = np.nan
        d['adl_base'] = g(f'r{w}{sp["adl"]}').values
        bm = g(f'r{w}{sp["bmi"]}') if f'r{w}{sp["bmi"]}' in df.columns else g(f'r{w}bmi')
        d['bmi'] = bm.values; d.loc[(d.bmi < 12) | (d.bmi > 70), 'bmi'] = np.nan
        cm = np.column_stack([g(f'r{w}{c}').values for c in CONDS])
        d['conde'] = np.where(np.isnan(cm).all(1), np.nan, np.nansum(cm == 1, axis=1))
        d['smoken'] = g(f'r{w}smoken').values
        dep = np.full(len(d), np.nan)
        for dd in deps:
            x = g(f'r{w}{dd}').values; dep = np.where(np.isnan(dep), x, dep)
        d['dep'] = dep; d['recall'] = g(f'r{w}tr20').values; d['shlt'] = g(f'r{w}shlt').values
        d['fi_sum'], d['fi_n'] = fi_core(g, w, set(df.columns))
        d['fi_sum'] = d['fi_sum'] + ((d.bmi < 18.5) | (d.bmi >= 35)).astype(float).where(d.bmi.notna(), 0)
        d['fi_n'] = d['fi_n'] + d.bmi.notna().astype(int)
        if sp.get('gait'):
            t = g(f'r{w}{sp["gait"]}').values
            d['gait'] = np.where(t > 0, sp['course'] / t, np.nan)   # metres per second (SHARE 2.5 m, MHAS 3 m, ELSA 2.44 m)
            d.loc[d.gait > 3, 'gait'] = np.nan
        if sp.get('semi'):
            s = g(f'r{w}{sp["semi"]}').values
            d['semi_fail'] = np.where(~np.isnan(s), (s < 10).astype(float), np.nan)
        if sp.get('chair'):
            t = g(f'r{w}{sp["chair"]}').values
            d['chair_slow'] = np.where(t > 0, (t > 15).astype(float), np.nan)
        # next wave
        d['n_wave'] = v; d['n_iwstat'] = g(f'r{v}iwstat').values
        d['intervening_death'] = False
        if name == 'SHARE' and (w, v) == (2, 4):
            # Wave 3 was skipped for ADL, not for mortality ascertainment.
            d['intervening_death'] = g('r3iwstat').eq(5).to_numpy()
        d['n_adl'] = g(f'r{v}{sp["adl"]}').values; d['n_grip'] = g(f'r{v}gripsum').values
        d.loc[(d.n_grip <= 0) | (d.n_grip > 100), 'n_grip'] = np.nan
        alive = d.n_iwstat == 1
        if sp.get('hosp'):
            d['S_hosp'] = np.where(alive & g(f'r{v}{sp["hosp"]}').notna().values, (g(f'r{v}{sp["hosp"]}') == 1).astype(float).values, np.nan)
        if sp.get('nights'):
            d['n_nights'] = np.where(alive, g(f'r{v}{sp["nights"]}').values, np.nan)
        newdx = np.zeros(len(d)); known = np.zeros(len(d), bool)
        for c in ['hearte', 'stroke', 'cancre', 'lunge']:
            a, b = g(f'r{w}{c}').values, g(f'r{v}{c}').values
            newdx = np.maximum(newdx, ((a == 0) & (b == 1)).astype(float)); known |= ~np.isnan(b)
        d['S_newdx'] = np.where(alive & known, newdx, np.nan)
        for c, nm in [('stroke', 'S_stroke'), ('cancre', 'S_cancer')]:
            a0, b0 = g(f'r{w}{c}').values, g(f'r{v}{c}').values
            d[nm] = np.where(alive & (a0 == 0) & ~np.isnan(b0), (b0 == 1).astype(float), np.nan)
        if sp.get('hip_new'):
            x = g(f'r{v}{sp["hip_new"]}').values
            d['S_hipfx'] = np.where(alive & ~np.isnan(x), (x == 1).astype(float), np.nan)
        if sp.get('hip_ever'):
            a, b = g(f'r{w}{sp["hip_ever"]}').values, g(f'r{v}{sp["hip_ever"]}').values
            d['S_hipfx'] = np.where(alive & (a == 0) & ~np.isnan(b), (b == 1).astype(float), np.nan)
        if sp.get('fx_new'):
            x = g(f'r{v}{sp["fx_new"]}').values
            d['S_fx'] = np.where(alive & ~np.isnan(x), (x == 1).astype(float), np.nan)
        if sp.get('fallinj'):
            fl, x = g(f'r{v}fall').values, g(f'r{v}{sp["fallinj"]}').values
            inj = np.where(fl == 0, 0.0, np.where((fl == 1) & ~np.isnan(x), (x == 1).astype(float), np.nan))
            d['S_fallinj'] = np.where(alive, inj, np.nan)     # injurious fall; non-fallers coded 0
        rows.append(d)
    p = pd.concat(rows, ignore_index=True)
    # The exclusions below remove code 1 only. Missing values and SHARE
    # proxy code 2 are retained. Step labels are historical abbreviations.
    steps = [('interviewed at baseline wave', p.iwstat == 1), ('aged 60 years or older', p.age >= 60),
             ('self-respondent', p.proxy != 1), ('living in the community', p.nh != 1),
             ('grip strength measured', p.grip.notna()), ('no ADL difficulty at baseline', p.adl_base == 0)]
    keep = pd.Series(True, index=p.index); flow = []
    for label, cond in steps:
        keep &= cond.fillna(False)
        flow.append({'step': label, 'person_waves': int(keep.sum()), 'persons': int(p.loc[keep, 'pid'].nunique())})
    p = p[keep].copy()
    p['died_next'] = np.where(p.n_iwstat.isin([1, 4, 5, 6, 7]), (p.n_iwstat == 5).astype(float), np.nan)
    if name == 'SHARE':
        flag = p.wave.eq(2) & p.n_wave.eq(4) & p.intervening_death
        assert flag.equals(p.n_iwstat.eq(6))
        assert p.loc[flag, 'pid'].is_unique
        p.loc[flag, 'died_next'] = 1.0
    p = p.drop(columns='intervening_death')
    p['adl_next'] = np.where((p.n_iwstat == 1) & p.n_adl.notna(), (p.n_adl > 0).astype(float), np.nan)
    p.to_pickle(CACHE / f'{name.lower()}_A.pkl')
    return p, flow


if __name__ == '__main__':
    names = sys.argv[1:] or ['KLoSA', 'MHAS', 'ELSA', 'SHARE']
    fpath = RESULTS / 'sample_flow_other_cohorts.json'
    flows = json.loads(fpath.read_text()) if fpath.exists() else {}
    for nm in names:
        p, flow = build(nm)
        flows[nm] = flow
        fpath.write_text(json.dumps(flows, indent=1))
        sh = {c: (int(p[c].notna().sum()), round(float(p[c].mean()), 3)) for c in
              ['adl_next', 'died_next', 'S_hosp', 'S_newdx', 'S_hipfx', 'S_fx', 'S_fallinj'] if c in p}
        print(nm, len(p), p.pid.nunique(), sh, flush=True)
