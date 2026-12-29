"""MHAS: which disease fields exist in the harmonised file and what the composite 'new major disease'
actually contains in the analytic cache. Aggregate output only.
usage: mhas_field_availability.py CONFIG CACHE
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat
cfg = json.load(open(sys.argv[1])); cache = Path(sys.argv[2])
d = pd.read_pickle(cache / 'analytic_cohorts.pkl')['MHAS']
print('MHAS rows', len(d), 'waves', sorted(d.wave.unique()))
for src in ['mhas_gateway']:
    path = cfg['raw_files'][src]
    cols = pyreadstat.read_dta(path, metadataonly=True)[1].column_names
    print(src, 'n columns', len(cols))
    for c in ['hearte', 'hrtatte', 'respe', 'stroke', 'cancre', 'lunge', 'diabe', 'hibpe', 'arthre', 'psyche', 'hosp1y', 'hip_m', 'fallinj', 'adla']:
        print('  ', c, {w: (f'r{w}{c}' in cols) for w in range(1, 7)})
    other = [x for x in cols if any(k in x for k in ['heart', 'lung', 'copd', 'emph', 'asth', 'cancre', 'cancer', 'stroke', 'diabe'])]
    print('   related columns:', other[:60])
