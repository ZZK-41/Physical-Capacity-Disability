"""Risk-set definitions of the composite and single-disease events, by cohort. Aggregate output only.
usage: risk_sets_by_condition.py CONFIG CACHE OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
cfg = json.load(open(sys.argv[1])); cache = Path(sys.argv[2]); out = Path(sys.argv[3])
D = pd.read_pickle(cache / 'analytic_cohorts.pkl')
src = {'HRS': 'hrs_gateway', 'CHARLS': 'charls_gateway', 'ELSA': 'elsa_gateway', 'SHARE': 'share_gateway', 'KLoSA': 'klosa_gateway', 'MHAS': 'mhas_gateway'}
key = {'HRS': 'hhidpn', 'CHARLS': 'ID', 'ELSA': 'idauniq', 'SHARE': 'mergeid', 'KLoSA': 'pid', 'MHAS': 'unhhidnp'}
COND = ['hearte', 'stroke', 'cancre', 'lunge']
rows = []
for c, d in D.items():
    y = d.adl_next.notna()
    if c == 'HRS':
        # HRS conditions come from the RAND file, not the Gateway file: audit through the composite itself
        e = y & d.S_newdx.notna()
        rows.append([c, 'S_newdx', int(e.sum()), int(d.loc[e, 'S_newdx'].sum()), np.nan, np.nan, np.nan,
                     'composite from RAND heart disease, stroke, cancer, lung disease'])
        continue
    cols = pyreadstat.read_dta(cfg['raw_files'][src[c]], metadataonly=True)[1].column_names
    waves = sorted(map(int, d.wave.unique()))
    # The intervening SHARE wave 3 supplies death status only.
    followup = {w: (4 if c == 'SHARE' and w == 2 else w + 1) for w in waves}
    need = [f'r{w}{k}' for w in waves + list(followup.values()) for k in COND]
    use = [z for z in need if z in cols]
    raw = pyreadstat.read_dta(cfg['raw_files'][src[c]], usecols=[key[c]] + use)[0].set_index(key[c].upper() if c == 'CHARLS' else key[c])
    raw.index = raw.index.astype(str)
    for w in waves:
        ind = y & (d.wave == w)
        m = raw.reindex(d.loc[ind, 'pid'].astype(str))
        e = d.loc[ind, 'S_newdx']
        for k in COND:
            a = m[f'r{w}{k}'] if f'r{w}{k}' in m.columns else pd.Series(np.nan, index=m.index)
            b = m[f'r{followup[w]}{k}'] if f'r{followup[w]}{k}' in m.columns else pd.Series(np.nan, index=m.index)
            rows.append([c, k, int(e.notna().sum()), int(e.sum()),
                         int((a == 0).sum()), int(((a == 0) & (b == 1)).sum()), int((b == 1).sum()),
                         f'wave {w}->{followup[w]}'])
t = pd.DataFrame(rows, columns=['cohort', 'condition', 'n_composite_known', 'n_composite_events', 'n_free_at_baseline', 'n_new', 'n_prevalent_at_followup', 'note'])
t.to_csv(out / 'risk_sets_by_condition.csv', index=False)
pd.set_option('display.width', 220)
print(t.groupby(['cohort', 'condition'])[['n_free_at_baseline', 'n_new', 'n_prevalent_at_followup']].sum().to_string())
