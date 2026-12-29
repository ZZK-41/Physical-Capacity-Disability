"""Validation on aggregate inputs plus paired D and F comparisons, using D-derived weights."""
import numpy as np,pandas as pd
from pathlib import Path
import json

def dl(b,v):
    w=1/v
    tau=max(0.,(np.dot(w,(b-np.average(b,weights=w))**2)-len(w)+1)/(w.sum()-w@w/w.sum()))
    x=1/(v+tau)
    return x/x.sum(),tau

def paired(out,z,V):
    rows=[]
    for label,a in z.groupby('analysis'):
        for scope,sel in [('all',a),('test',a[~a.cohort.isin(['HRS','CHARLS'])]),('without_SHARE',a[a.cohort!='SHARE'])]:
            by=['cohort','marker','event']
            x=sel[sel.design=='D'].sort_values(by)
            y=sel[sel.design=='F'].sort_values(by)
            assert x[by].reset_index(drop=True).equals(y[by].reset_index(drop=True))
            ii=x.id.to_numpy();jj=y.id.to_numpy()
            for v,term in zip(V,['log','observed_pp','expected_pp','gap_pp']):
                D=x[term].to_numpy();F=y[term].to_numpy()
                if term in ['log','observed_pp']:
                    w,_=dl(D,np.diag(v)[ii])
                # exact paired covariance at fixed weights, diagonal heterogeneity of the changes
                S=v[np.ix_(jj,jj)]+v[np.ix_(ii,ii)]-v[np.ix_(jj,ii)]-v[np.ix_(ii,jj)]
                assert np.linalg.eigvalsh(S).min()>-1.e-8 and (np.diag(S)>0).all()
                _,tau=dl(F-D,np.diag(S))
                change=w@(F-D)
                se=np.sqrt(w@S@w+tau*(w@w))
                trans=np.exp if term=='log' else float
                rows.append(dict(analysis=label,scope=scope,cells=len(ii),metric=('ROR_ratio' if term=='log' else term),D=trans(w@D),F_same_weights=trans(w@F),change=trans(change),lo=trans(change-1.96*se),hi=trans(change+1.96*se),tau2_log_or_pp=tau))
    return pd.DataFrame(rows)

def verify(out,write=False):
    def read(s):return pd.read_csv(out/(s+'.csv'))
    a=read('source_flow');b=read('matched_cells');e=read('proxy_flow');f=read('proxy_fits')
    assert len(a)==72 and len(b)==223 and len(e)==25 and len(f)==40
    assert not a.delta.abs().max() and not b.largest_count_error.max() and b.would_pass_scheduled_filter.all()
    assert not e.delta.abs().max() and f.max_error.max()<1.e-4
    z=read('common_coverage');t=z.groupby(['design','analysis']).sum(numeric_only=True)
    assert (z.target==z.observed+z.unresolved).all() and (z.target==z.before_support-z.excluded_support).all()
    assert t.loc[('F','death_fixed'),'target']-t.loc[('D','weighted'),'target']==t.loc[('F','death_fixed'),'deaths']
    checks={}
    for name,n,k in [('',216,12),('Death_fixed/',54,6)]:
        z=read(name+'cells');p=read(name+'pools')
        V=np.load(out/name/'weighted_covariance.npz',allow_pickle=False)['V']
        assert len(z)==n and len(p)==n//6 and np.array_equal(z.id,np.arange(n))
        assert z.verified.sum()==k and z.verification_error.abs().max()<2.e-5
        assert V.shape==(4,n,n)
        for term,v in zip(['log','observed_pp','expected_pp','gap_pp'],V):
            assert np.allclose(v,v.T) and np.linalg.eigvalsh(v).min()>-1.e-8
            assert np.allclose(np.sqrt(np.diag(v)),z[term+'_se'])
        for q in (z,p):assert np.allclose(q.observed_pp-q.expected_pp,q.gap_pp)
        assert np.allclose(np.exp(z.log),z.ROR) and (z.ESS<=z.observed+1.e-6).all()
        if not name:
            assert z.archive_error.max()<.0001
            r=paired(out,z,V)
            if write:r.to_csv(out/'paired_DF.csv',index=False)
            pd.testing.assert_frame_equal(r,read('paired_DF'),rtol=1.e-8,atol=1.e-8)
        checks[name or 'principal']=dict(fitted=len(z),perturbations=k,max_error=float(z.verification_error.max()),min_eigenvalue=float(min(np.linalg.eigvalsh(v).min() for v in V)))
    checks['proxy']=dict(fitted=len(f),max_error=float(f.max_error.max()))
    if write:(out/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)
if __name__ == '__main__':
    import sys
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else Path('../Research_Data/evidence/Selection'))
