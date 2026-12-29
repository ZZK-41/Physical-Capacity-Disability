"""Use only the harmonized identifier and country label to verify prior mapping."""
import sys,json,pyreadstat,pandas as pd
from pathlib import Path
conf=json.load(open(sys.argv[1]));out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
d=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl')['SHARE']
k=json.load(open(Path(__file__).with_name('country.json')))
raw,meta=pyreadstat.read_dta(conf['raw_files']['share_gateway'],usecols=['mergeid','country'])
assert raw.mergeid.is_unique
label=meta.variable_value_labels['country']
q=d[d.adl_or_death.notna()].copy()
q['source']=q.pid.map(raw.set_index('mergeid').country).map(label)
q['classified']=q.pid.str[:2].map(k)
def norm(s):return s.astype(str).str.strip().str.lower().str.replace('the ','',regex=False).str.replace('czechia','czech republic',regex=False)
q['agreement']=norm(q.source)==norm(q.classified)
qc=q.groupby(['source','classified','agreement'],dropna=False).agg(waves=('pid','size'),people=('pid','nunique')).reset_index()
qc.to_csv(out/'country_check.csv',index=False)
if not q.agreement.all(): raise ValueError("Country labels differ from the reference mapping")
print(len(qc),q.agreement.value_counts().to_dict());print(qc[~qc.agreement].to_string(index=False))
