"""Check the two prediction intervals and the scale of the probit comparison.
Run after extracting both archives into the same directory, from that directory,
with Python, NumPy and SciPy: python -B Research_Code/verify_intervals.py
"""
import csv,io,json,zipfile
from pathlib import Path
import numpy as np
from scipy.stats import t
if not __debug__:
    raise RuntimeError("Run with assertions enabled (omit -O).")
_HERE = Path(__file__).resolve().parent
_DATA = _HERE.parent/'Research_Data'
if _DATA.is_dir():
    def _read(name):
        return (_DATA/name).read_bytes()
else:
    _arc = zipfile.ZipFile(_HERE.parent/'Research_Data.zip')
    def _read(name):
        return _arc.read('Research_Data/'+name)
targets=json.loads(_read('verification_targets.json'))
reference=json.loads(_read('json/competitive_analyses.json'))['multilevel']
scale=list(csv.DictReader(io.StringIO(_read('tables/cell_dependence.csv').decode('utf-8-sig'))))
ratios=list(csv.DictReader(io.StringIO(_read('evidence/Deficits/pools.csv').decode('utf-8-sig'))))
for label,excluded in [('PI_all',set()),('PI_noMHAS',{'MHAS'})]:
    rows=[v for cohort,v in reference['cohort_estimates'].items() if cohort not in excluded]
    k=len(rows)
    x=np.array([row['logR'] for row in rows])
    v=np.square([row['se'] for row in rows])
    weights=1/v
    q=np.sum(weights*(x-np.average(x,weights=weights))**2)
    tau=max(0.,(q-(k-1))/(weights.sum()-np.sum(weights**2)/weights.sum()))
    w=1/(v+tau)
    halfwidth=t.ppf(.975,k-1)*np.sqrt(tau+1/w.sum())
    out=np.exp(np.average(x,weights=w)+np.array([-1,1])*halfwidth)
    assert k==reference[label]['k']
    np.testing.assert_allclose(out,[reference[label]['lo'],reference[label]['hi']],rtol=1e-10)
    print('Cohorts',k,'95% prediction interval',out)
a=next(row for row in scale if row['analysis']=='relative_latent_impact_probit' and row['group']=='capacity')
assert [round(float(a[s]),2)for s in ('est','ci_low_dependence','ci_high_dependence','ci_low','ci_high')]==targets['probit']
for m,g,vals in targets['index_contrasts']:
    a=next(r for r in ratios if r['method']==m and r['group']==g and r['marker']=='reduced_over_full')
    assert [round(float(a[x]),2) for x in ['estimate','low','high','t_low','t_high'][:len(vals)]]==vals
print('Probit limits and index comparisons passed.')
