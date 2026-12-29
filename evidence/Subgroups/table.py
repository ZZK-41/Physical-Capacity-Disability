"""Export matched subgroup estimates and check joint variances from aggregate arrays."""
import sys
from pathlib import Path
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
def export(root):
    V=np.load(root/'covariance.npz',allow_pickle=False)['V']
    z=pd.read_csv(root/'all_cells.csv');x=pd.read_csv(root/'primary.csv');pairs=pd.read_csv(root/'matched_pairs.csv')
    names={'women':'Women','men':'Men','age_lt75':'Aged <75 years','age_ge75':'Aged ≥75 years'}
    rows=[]
    for r in x.itertuples():
        d=pairs[(pairs.kind==r.kind)&(pairs.groupA==r.groupA)]
        l=np.zeros(len(z));l[d.A_id]=d.weight;l[d.B_id]=-d.weight
        assert abs(np.exp(l@z.coef)-r.ratio)<1e-8
        assert abs(l@V@l+r.tau2*(d.weight@d.weight)-r.se**2)<1e-10
        assert d.cohort.nunique()==r.cohorts
        assert len(d)==r.matched and r.people_A+r.people_B-r.both==r.people
        for label,k,m,lo,hi in [(r.groupA,r.k_A,r.ROR_A,r.ROR_A_lo,r.ROR_A_hi),(r.groupB,r.k_B,r.ROR_B,r.ROR_B_lo,r.ROR_B_hi)]:
            rows.append(dict(table='S6' if r.kind=='capacity' else 'S8',analysis=names[label],original_cells=k,matched_cells=int(r.matched),matched_cohorts=int(r.cohorts),ROR_95CI=f'{m:.3f} ({lo:.3f}–{hi:.3f})'))
    pd.DataFrame(rows).sort_values('table',kind='stable').to_csv(root/'candidate_rows.csv',index=False)
if __name__=='__main__':export(Path(sys.argv[1]) if len(sys.argv)>1 else here/'Results')
