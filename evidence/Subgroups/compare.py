"""Contrast existing sex and age subgroup interactions. No record-level inputs."""
from pathlib import Path
import json,sys,os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import norm,t
here=Path(__file__).resolve().parent
def weights(y,V,dep=False):
    v=np.diag(V);w=1/v
    H=np.diag(w)-np.outer(w,w)/w.sum()
    tr=np.sum(H*V) if dep else len(y)-1
    tau=max(0,(y@H@y-tr)/np.trace(H))
    w=1/(v+tau)
    return w/w.sum(),tau
def result(base,method,etaA,etaB,se,dof=0,**extra):
    delta=etaA-etaB
    q=t.ppf(.975,dof) if dof else norm.ppf(.975)
    p=2*(t.sf(abs(delta)/se,dof) if dof else norm.sf(abs(delta)/se))
    return dict(**base,method=method,ROR_A=np.exp(etaA),ROR_B=np.exp(etaB),ratio=np.exp(delta),lo=np.exp(delta-q*se),hi=np.exp(delta+q*se),p=p,se=se,**extra)
def run(out,write=False):
    cfg=json.loads((here/'inputs.local.json').read_text())
    tables=Path(cfg['tables'])
    ref=pd.read_csv(tables/'subgroup_differences.csv').set_index('contrast')
    ref0=pd.read_csv(tables/'pooled_estimates.csv').query("analysis=='subgroup'").set_index('group')
    z=pd.read_csv(out/'all_cells.csv');O=pd.read_csv(out/'overlap.csv')
    V=np.load(out/'covariance.npz',allow_pickle=False)['V']
    assert len(z)==303 and np.array_equal(z.id,np.arange(len(z)))
    assert z.error_log.abs().max()<1e-8 and z.error_se.abs().max()<1e-8
    assert np.linalg.eigvalsh(V).min()>-1e-8 and np.allclose(V.diagonal(),z.se_recomputed**2)
    rows=[];pairs=[];checks=[]
    for a,b in [('women','men'),('age_lt75','age_ge75')]:
        for typ in ['capacity','frailty_index']:
            x=z[(z.subgroup==a)&(z.kind==typ)];y=z[(z.subgroup==b)&(z.kind==typ)]
            oo=O[(O.groupA==a)&(O.kind==typ)].sum(numeric_only=True)
            na,nb=len(x),len(y)
            base=dict(groupA=a,groupB=b,kind=typ,k_A=na,k_B=nb)
            original=[];oldw=[];oldtau=[];oldse=[]
            for g in [x,y]:
                ind=g.id.to_numpy()
                B=g.log_ROR.to_numpy();w,tau=weights(B,V[np.ix_(ind,ind)])
                se=np.sqrt((w*w)@(g.se_recomputed**2+tau))
                r=ref0.loc[g.subgroup.iloc[0]+'|'+typ]
                assert max(abs(w@B-r.pooled_coefficient),abs(se-r.pooled_se))<1e-8
                original.append(w@B);oldw.append(w);oldtau.append(tau);oldse.append(se)
            r=result(base,'archive',*original,np.linalg.norm(oldse))
            v=ref.loc['difference_'+a+'_vs_'+b+'|'+typ]
            checks.append(dict(**base,ratio_error=abs(v.ratio_of_ratios-r['ratio']),p_error=abs(v.p-r['p'])))
            rows.append(r)
            l=np.zeros(len(z));l[x.id]=oldw[0];l[y.id]=-oldw[1]
            var=l@V@l+sum(tau*(w@w) for w,tau in zip(oldw,oldtau))
            rows.append(result(base,'archive_weights_joint_cov',*original,np.sqrt(var)))
            keys=['cohort','marker','shock']
            x=x[x.matched].sort_values(keys);y=y[y.matched].sort_values(keys)
            assert x[keys].reset_index(drop=True).equals(y[keys].reset_index(drop=True))
            base.update(matched=len(x),cohorts=x.cohort.nunique(),people_A=int(oo.people_A),people_B=int(oo.people_B),both=int(oo.shared),people=int(oo.union),waves_A=int(oo.waves_A),waves_B=int(oo.waves_B))
            i=x.id.to_numpy();j=y.id.to_numpy()
            A=x.log_ROR.to_numpy();B=y.log_ROR.to_numpy();d=A-B
            CA=V[np.ix_(i,i)];CB=V[np.ix_(j,j)];K=V[np.ix_(i,j)]
            S=CA+CB-K-K.T
            assert np.linalg.eigvalsh(S).min()>-1e-8
            if a=='women':assert np.max(abs(K))==0 and oo.shared==0
            else:assert oo.shared>0
            w,tau=weights(d,S)
            for k,g in enumerate(x.itertuples()):
                pairs.append(dict(groupA=a,groupB=b,kind=typ,cohort=g.cohort,marker=g.marker,shock=g.shock,A_id=i[k],B_id=j[k],log_difference=d[k],var=S[k,k],cross_cov=K[k,k],weight=w[k]))
            for method in ['matched_joint','same_weights_ignore_AB_cov','same_weights_ignore_offdiagonal','trace_adjusted','equal_cohort']:
                w,tau=weights(d,S,dep=(method=='trace_adjusted'))
                V0=S;df=0
                if method=='same_weights_ignore_AB_cov':V0=CA+CB
                if method=='same_weights_ignore_offdiagonal':V0=np.diag(np.diag(S))
                if method=='equal_cohort':
                    w=1/x.groupby('cohort').cohort.transform('size').to_numpy(float)
                    w/=w.sum();tau=0.;df=x.cohort.nunique()-1
                se=np.sqrt(w@V0@w+tau*(w@w))
                if method=='equal_cohort':se=max(se,pd.Series(d,index=x.cohort).groupby(level=0).mean().sem())
                # Marginal intervals are ancillary, each with its own heterogeneity term.
                # The comparison above uses the heterogeneity of paired log contrasts directly.
                extra=dict(cross_cov=w@K@w,tau2=tau,df=df)
                for key,beta,cov in [('A',A,CA),('B',B,CB)]:
                    _,vt=weights(beta,cov,dep=(method=='trace_adjusted'))
                    marginal=np.sqrt(w@cov@w+vt*(w@w))
                    if method=='equal_cohort':
                        marginal=max(np.sqrt(w@cov@w),pd.Series(beta,index=x.cohort).groupby(level=0).mean().sem())
                    q=t.ppf(.975,df) if df else norm.ppf(.975)
                    extra['ROR_'+key+'_lo']=np.exp(w@beta-q*marginal);extra['ROR_'+key+'_hi']=np.exp(w@beta+q*marginal)
                rows.append(result(base,method,w@A,w@B,se,df,**extra))
    checks=pd.DataFrame(checks)
    assert checks[['ratio_error','p_error']].max().max()<1e-8
    tab=pd.DataFrame(rows);pc=pd.DataFrame(pairs)
    primary=tab[tab.method=='matched_joint']
    assert primary.matched.tolist()[::2]==[54,48]
    assert np.allclose(pc.groupby(['groupA','kind']).weight.sum(),1.)
    for name,q in [('verification',checks),('comparisons',tab),('matched_pairs',pc),('primary',primary)]:
        path=out/(name+'.csv')
        if write:q.to_csv(path,index=False)
        pd.testing.assert_frame_equal(q.reset_index(drop=True),pd.read_csv(path),rtol=1e-8,atol=1e-9)
    print(primary.round(5).to_string(index=False))
    print(tab[tab.kind=='capacity'][['groupA','method','ratio','lo','hi','p','se','cross_cov','tau2']].round(6).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else here/'Results','--write' in sys.argv)
