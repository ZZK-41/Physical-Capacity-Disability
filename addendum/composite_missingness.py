"""How the composite 'new major disease' is coded when follow-up conditions are missing, by cohort.
Aggregate output only. usage: composite_missingness.py CONFIG CACHE OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
cfg = json.load(open(sys.argv[1])); cache = Path(sys.argv[2]); out = Path(sys.argv[3])
D = pd.read_pickle(cache / 'analytic_cohorts.pkl')
src = {'CHARLS': 'charls_gateway', 'ELSA': 'elsa_gateway', 'SHARE': 'share_gateway', 'KLoSA': 'klosa_gateway', 'MHAS': 'mhas_gateway'}
key = {'CHARLS': 'ID', 'ELSA': 'idauniq', 'SHARE': 'mergeid', 'KLoSA': 'pid', 'MHAS': 'unhhidnp'}
COND = ['hearte', 'stroke', 'cancre', 'lunge']
rows = []
for c, d in D.items():
    d = d.reset_index(drop=True)
    e = (d.adl_next.notna() & d.S_newdx.notna()).to_numpy()
    if c == 'HRS':
        rows.append([c, int(e.sum()), np.nan, np.nan, np.nan, np.nan, int(d.loc[e, 'S_newdx'].sum()), np.nan]); continue
    cols = pyreadstat.read_dta(cfg['raw_files'][src[c]], metadataonly=True)[1].column_names
    waves = sorted(map(int, d.wave.unique()))
    # The intervening SHARE wave 3 supplies death status only.
    followup = {w: (4 if c == 'SHARE' and w == 2 else w + 1) for w in waves}
    use = [f'r{w}{k}' for w in waves + list(followup.values()) for k in COND if f'r{w}{k}' in cols]
    raw = pyreadstat.read_dta(cfg['raw_files'][src[c]], usecols=[key[c]] + use)[0]
    raw[key[c]] = raw[key[c]].astype(str); raw = raw.set_index(key[c])
    nm = np.zeros(len(d), int); nb = np.zeros(len(d), int); nfol = np.zeros(len(d), int)
    for w in waves:
        ind = np.where(e & (d.wave.to_numpy() == w))[0]
        m = raw.reindex(d.loc[ind, 'pid'].astype(str).to_numpy())
        fol = [k for k in COND if f'r{followup[w]}{k}' in m.columns]
        if len(ind) and not fol:
            raise ValueError(f'No follow-up fields available for {c} wave {w}')
        nfol[ind] = len(fol)
        nm[ind] = m[[f'r{followup[w]}{k}' for k in fol]].isna().sum(axis=1).to_numpy()
        nb[ind] = sum((f'r{w}{k}' not in m.columns) for k in fol)
    ev = d.S_newdx.to_numpy()
    rows.append([c, int(e.sum()), int((e & (nm == 0)).sum()), int((e & (nm > 0)).sum()), int((e & (nb > 0)).sum()),
                 int((e & (nm > 0) & (ev == 1)).sum()), int(ev[e].sum()), int(nfol[e].max())])
t = pd.DataFrame(rows, columns=['cohort', 'composite_known', 'all_followup_conditions_known', 'some_followup_missing', 'baseline_field_absent',
                                'events_among_some_missing', 'composite_events', 'conditions_asked_at_followup'])
t.to_csv(out / 'composite_missingness.csv', index=False)
print(t.to_string(index=False))
