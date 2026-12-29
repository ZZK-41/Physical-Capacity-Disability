"""Aggregate audit of event, outcome and risk-set definitions by cohort, from the analytic cache
and the harmonised file metadata. No participant-level output.
usage: event_definition_audit.py CONFIG CACHE OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
cfg = json.load(open(sys.argv[1])); cache = Path(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
D = pd.read_pickle(cache / 'analytic_cohorts.pkl')
EV = ['S_hosp', 'S_newdx', 'S_stroke', 'S_cancer', 'S_hipfx', 'S_fallinj']
COND = ['hearte', 'stroke', 'cancre', 'lunge']
rows = []
for c, d in D.items():
    y = d.adl_next.notna()
    for e in EV:
        if e not in d.columns:
            rows.append([c, e, 'not analysed', np.nan, np.nan, np.nan, np.nan, 'event indicator absent from analytic file']); continue
        k = y & d[e].notna()
        rows.append([c, e, 'yes', int(k.sum()), int(d.loc[k, e].sum()), round(100 * int(d.loc[k, e].sum()) / int(k.sum()), 1) if k.any() else np.nan,
                     int(d.loc[k, 'pid'].nunique()), ''])
t = pd.DataFrame(rows, columns=['cohort', 'event', 'present', 'n_known_with_followup', 'n_events', 'rate_pct', 'persons', 'note'])
t.to_csv(out / 'event_rates_by_cohort.csv', index=False)
pd.set_option('display.width', 200)
print(t.pivot(index='cohort', columns='event', values='rate_pct').to_string())
print()
# MHAS: is the composite exactly stroke-or-cancer?
m = D['MHAS']; y = m.adl_next.notna() & m.S_newdx.notna()
both = np.maximum(m.S_stroke.fillna(0), m.S_cancer.fillna(0))
print('MHAS S_newdx known', int(y.sum()), 'events', int(m.loc[y, 'S_newdx'].sum()),
      '| stroke', int(m.loc[y, 'S_stroke'].sum()), 'cancer', int(m.loc[y, 'S_cancer'].sum()),
      '| discordant rows vs max(stroke,cancer)', int((m.loc[y, 'S_newdx'] != both[y]).sum()),
      '| stroke or cancer missing among known newdx', int((m.loc[y, ['S_stroke', 'S_cancer']].isna().any(axis=1)).sum()))
# baseline disease status in MHAS is not in the cache; field availability from the file metadata
cols = pyreadstat.read_dta(cfg['raw_files']['mhas_gateway'], metadataonly=True)[1].column_names
print('MHAS wave-3 fields:', {k: f'r3{k}' in cols for k in COND}, '| wave-4:', {k: f'r4{k}' in cols for k in COND})
for c, key in [('CHARLS', 'charls_gateway'), ('ELSA', 'elsa_gateway'), ('SHARE', 'share_gateway'), ('KLoSA', 'klosa_gateway'), ('HRS', 'hrs_gateway')]:
    cols = pyreadstat.read_dta(cfg['raw_files'][key], metadataonly=True)[1].column_names
    ws = sorted(D[c].wave.unique())
    have = {k: sum(f'r{w}{k}' in cols for w in ws) for k in COND}
    print(c, 'baseline waves', ws, '| waves with each condition field:', have)
