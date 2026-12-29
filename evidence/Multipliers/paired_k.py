import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Models'))
from audit_models import *
from scipy.optimize import brentq
def tau(y,se):
 w=se**(-2)
 return max(0,(w@((y-np.average(y,weights=w))**2)-len(w)+1)/(w.sum()-w@w/w.sum()))
def one(x):
 X=design(x,'original');y=x.adl_next.to_numpy(float);n=len(x);codes,ppl=pd.factorize(x.pid);g=len(ppl)
 b,r,H,_,_=fit(X,y);npar=X.shape[1];fac=np.sqrt(g/(g-1)*(n-1)/(n-npar-1));Z=X.copy();Z[:,1:3]=0
 eta=Z@b
 def delta(k):
    p=expit(eta+b[1]+b[2]*k);w=p*(1-p)
    grad=Z.T@w/n;grad[1:3]=[w.mean(),w.mean()*k]
    return p.mean(),grad,b[2]*w.mean()
 p0,g0,_=delta(1)
 a,u=calc(x,'original')
 def F(k,with_u):
    if not with_u:return (a['diff']+p0)-expit(eta+b[1]+b[2]*k).mean()
    v,grad,d=delta(k)
    du=np.bincount(codes,r*(X@(H@(grad-g0))),minlength=g)*fac
    return a['diff']+p0-v,d,pd.Series(u['diff'].values-du,index=ppl)
 return F
def main(cache,tab,m,out):
 frames=pd.read_pickle(cache/'analytic_cohorts.pkl');v=pd.read_csv(m/'original_cells.csv').query("marker!='frail_fi'").reset_index(drop=True)
 old=pd.read_csv(tab/'shield_cells.csv').set_index(['cohort','capacity_measure','event'])
 funcs=[one(sub(frames[r.cohort],r.marker,r.event)) for r in v.itertuples()]
 checks=[];sums=[];detail=[];cov={}
 def evaluate(k,name,ids):
    vv=[funcs[i](k,True) for i in ids];g=v.loc[ids].reset_index(drop=True)
    q=np.array([t[0] for t in vv]);d=np.array([t[1] for t in vv]);S=np.zeros((len(g),len(g)))
    for c,f in g.groupby('cohort'):
        U=pd.concat([vv[i][2] for i in f.index],axis=1).fillna(0).to_numpy()
        S[np.ix_(f.index,f.index)]=U.T@U
    if name=='all' and k in [1,1.25,1.50,2]:
        for i,r in enumerate(g.itertuples()):
            est=r.obs-q[i]
            detail.append([r.cohort,r.marker,r.event,k,r.obs,est,q[i],np.sqrt(S[i,i])])
            if k!=1.25:
                z=old.loc[(r.cohort,r.marker,r.event),{1:'AI_predicted_distance',1.5:'AI_predicted_shield_k1.5',2:'AI_predicted_shield_k2'}[k]]
                checks.append([r.cohort,r.marker,r.event,k,est-z])
        if k==1:
            sel=np.where(pd.read_csv(m/'original_cells.csv').marker!='frail_fi')[0]
            np.testing.assert_allclose(S,np.load(m/'original_cov.npz')['diff'][np.ix_(sel,sel)],atol=1e-10)
        cov[str(k)]=S
    return q,d,S
 for name,g in [('all',v),('test',v[~v.cohort.isin(['HRS','CHARLS'])]),('no_SHARE',v[v.cohort!='SHARE']),('test_no_SHARE',v[~v.cohort.isin(['HRS','CHARLS','SHARE'])])]:
    t0=tau(g.obs.to_numpy(),g.obs_se.to_numpy());w=1/(g.obs_se.to_numpy()**2+t0);w/=w.sum()
    def eq(k):return w@np.array([funcs[i](k,False) for i in g.index])
    root=brentq(eq,0,2.5);assert np.all(np.diff([eq(k) for k in np.arange(0,2.51,.25)])<0)
    for k in (1,1.25,1.5,2,root):
        q,d,S=evaluate(k,name,g.index);m0=w@q;der=w@d
        h=1.96*np.sqrt(w@S@w+tau(q,np.sqrt(S.diagonal()))*(w@w))
        if k==root:np.testing.assert_allclose(der,(eq(k-1e-5)-eq(k+1e-5))/2e-5,atol=1e-9)
        sums.append(dict(group=name,cells=len(w),type='implied' if k==root else 'fixed',k=k,observed_pp=100*(w@g.obs.values),expected_pp=100*(w@g.obs.values-m0),gap_pp=m0*100,gap_lo=(m0-h)*100 if k!=root else None,gap_hi=(m0+h)*100 if k!=root else None,k_lo=k-h/der if k==root else None,k_hi=k+h/der if k==root else None))
 ch=pd.DataFrame(checks,columns=['cohort','marker','event','k','difference'])
 assert len(ch)==204 and ch.difference.abs().max()<1e-5
 ch.to_csv(out/'checks.csv',index=False)
 pd.DataFrame(detail,columns=['cohort','marker','event','k','obs','exp','gap','gap_se']).to_csv(out/'cells.csv',index=False)
 y=pd.DataFrame(sums);y.to_csv(out/'scenarios.csv',index=False);np.savez_compressed(out/'gap_cov.npz',**cov)
 print(y.iloc[:10].round(4).to_string(index=False))
if __name__=='__main__':
 cache,tab,m,out=map(Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True);main(cache,tab,m,out)
