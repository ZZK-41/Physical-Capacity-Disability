"""Subgroup refit, adapted design and solver from sibling Models/audit_models.py.
No person-level file is created. Use a trusted local pickle only.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.linalg import qr,pinvh
from patsy import dmatrix
def design(d,mode):
    # Recreate spline span without using the original formula or its QR logic.
    s=dmatrix('cr(x,df=4)-1',{'x':d.age.to_numpy()})
    parts=[np.ones(len(d)),d.M,d.S,s[:,:3],d.female]
    cats=[d.educ_c,d.wave]
    if mode=='country':cats+=[d.nation]
    if mode=='strata':cats=[d.educ_c,d.nation+'_'+d.wave.astype(str)]
    parts+=[pd.get_dummies(g,drop_first=True,dtype=float).values for g in cats]
    parts.append(d[['bmi_i','bmi_m','conde_i','smoken_i','smoken_m','dep_z','dep_m','recall_z','recall_m']])
    Z=np.column_stack(parts).astype('float64')
    Z=Z[:,np.r_[True, Z[:,1:].std(axis=0)>1e-11]]
    Z[:,3:]=(Z[:,3:]-Z[:,3:].mean(axis=0))/np.maximum(Z[:,3:].std(axis=0),0.01)
    if np.linalg.eigvalsh(Z.T@Z)[0]<1e-8:
        _,r,ix=qr(Z,pivoting=True,mode='economic')
        keep=sorted(ix[np.abs(np.diag(r))>1e-7])
        assert keep[:3]==[0,1,2]
        Z=Z[:,keep]
    assert np.allclose(Z[:,1],d.M) and np.allclose(Z[:,2],d.S)
    return np.ascontiguousarray(Z)
def fit(X,y,ridge=0.0):
    n,k=X.shape;b=np.zeros(k);b[0]=np.log(y.mean()/(1-y.mean()))
    penalty=np.full(k,ridge);penalty[:3]=0
    for it in range(55):
        eta=X@b;p=expit(eta);score=X.T@(y-p)-penalty*b
        H=(X.T*(p*(1-p)))@X+np.diag(penalty)
        if max(abs(score))<3e-8:break
        step=pinvh(H,rtol=1e-14)@score
        lim=np.max(np.abs(X@step))
        b+=step*min(1,5/max(1,lim))
    if np.max(abs(score))>2e-5:raise ValueError('score='+str(np.max(abs(score))))
    return b,y-p,pinvh(H,rtol=1e-14),float(max(abs(score))),it
def sub(d,m,e):
    x=d[d[m].notna() & d[e].notna() & d.adl_next.notna()].copy()
    x['M']=x[m].astype(float);x['S']=x[e].astype(float)
    assert set(x.S.unique())=={0.,1.} and set(x.M.unique())=={0.,1.} and not x.duplicated(['pid','wave']).any()
    return x
comparisons=[('women','men'),('age_lt75','age_ge75')]
def run(cache,tables,out):
    data=pd.read_pickle(cache/'analytic_cohorts.pkl')
    ref=pd.read_csv(tables/'cells_subgroups.csv')
    ref['kind']=np.where(ref.marker=='frail_fi','frailty_index','capacity')
    ref['id']=np.arange(len(ref))
    keys=['cohort','marker','shock']
    assert len(ref)==303 and not ref.duplicated(keys+['subgroup']).any()
    ref['matched']=False
    for a,b in comparisons:
        mask=ref.subgroup.isin([a,b])
        ref.loc[mask,'matched']=ref[mask].duplicated(keys,keep=False)
    V=np.zeros((len(ref),len(ref))); overlap=[];results=[]
    for cohort,r in ref.groupby('cohort'):
        d=data[cohort]
        dd={'women':d[d.female==1],'men':d[d.female==0],'age_lt75':d[d.age<75],'age_ge75':d[d.age>=75]}
        influence={};people={};records={}
        for row in r.itertuples():
            z=sub(dd[row.subgroup],row.marker,row.shock)
            assert len(z)==row.n
            X=design(z,'original')
            X=np.column_stack([X,X[:,1]*X[:,2]])
            beta,u,inv,score,nit=fit(X,z.adl_next.to_numpy(dtype=float))
            code,ids=pd.factorize(z.pid)
            g=len(ids);n=len(z)
            h=np.bincount(code,weights=(X@inv[:,-1])*u)*np.sqrt((g/(g-1))*((n-1)/(n-X.shape[1])))
            influence[row.id]=pd.Series(h,index=ids)
            if row.matched:
                key=(row.subgroup,row.kind)
                people.setdefault(key,set()).update(ids)
                records.setdefault(key,set()).update(z.index)
            results.append(dict(id=row.id,log_ROR=beta[-1],se_recomputed=np.linalg.norm(h),people=g,score=score,iterations=nit))
        A=pd.concat(influence,axis=1).fillna(0.)
        V[np.ix_(A.columns,A.columns)]=A.values.T@A.values
        for a,b in comparisons:
            for kind in ['capacity','frailty_index']:
                p=people.get((a,kind),set());q=people.get((b,kind),set())
                if not p and not q:continue
                overlap.append(dict(cohort=cohort,groupA=a,groupB=b,kind=kind,people_A=len(p),people_B=len(q),shared=len(p&q),union=len(p|q),waves_A=len(records[(a,kind)]),waves_B=len(records[(b,kind)])))
        print(cohort,len(results),flush=True)
    x=ref.merge(pd.DataFrame(results),on='id',validate='1:1').sort_values('id').reset_index(drop=True)
    x['error_log']=x.log_ROR-x.coef;x['error_se']=x.se_recomputed-x.se
    print(x[['error_log','error_se','score']].abs().max())
    np.savez_compressed(out/'covariance.npz',V=V)
    x.to_csv(out/'all_cells.csv',index=False)
    pd.DataFrame(overlap).to_csv(out/'overlap.csv',index=False)
    assert x.error_log.abs().max()<1e-5 and x.error_se.abs().max()<1e-5
    assert np.allclose(V.diagonal(),x.se_recomputed**2)
if __name__=='__main__':
    cfg=json.loads((Path(__file__).resolve().parent/'inputs.local.json').read_text())
    cache,tables=Path(cfg['cache']),Path(cfg['tables'])
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    run(cache,tables,out)
