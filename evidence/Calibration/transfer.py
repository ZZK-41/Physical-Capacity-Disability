"""Independent group calibration via simultaneous estimating equations.
Invoke with paths to local config, prior calibration.csv, empty output directory."""
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Korea'))
from facility import get
def vector(d,intx):
 a=(d.age.values-70)/10;g=(d.grip.values-25)/5;h=d.S_hosp.values
 return np.column_stack([a,a*a,d.female,g,h]+([h*g] if intx else [])).astype(float)
def score(d,Y):
 return pd.DataFrame(Y).groupby(d.pid.values).sum().to_numpy()
def check(train,c,t,j,updated,local=False):
 m=len(train);l=m+5+j+int(local)
 def Q(d):
    x=vector(d,j)
    if local:x=np.column_stack((x,np.zeros(len(d))))
    return x
 Z=[np.column_stack((np.tile(np.eye(m)[i],(len(d),1)),Q(d))) for i,d in enumerate(train)]
 X=np.vstack(Z);y=np.hstack([d.adl_next for d in train])
 w=np.repeat(1./np.array([len(d) for d in train]),[len(d) for d in train])
 b=np.zeros(X.shape[1])
 for _ in range(30):
    p=expit(X@b);U=X.T@(w*(y-p))
    H=(X.T*(w*p*(1-p)))@X
    if abs(U).max()<1e-12:break
    b+=np.linalg.solve(H,U)
 assert abs(U).max()<1e-10
 R=[]
 for d,x in zip(train,Z):
    z=x*((d.adl_next.to_numpy()-expit(x@b))/len(d))[:,None]
    R.append(score(d,z-z.mean(0)))
 C=Q(c);T=Q(t);yc=c.adl_next.to_numpy(float)
 offset=C@b[m:]
 a=brentq(lambda q:expit(offset+q).sum()-yc.sum(),-80,80) if updated else b[:m].mean()
 pc=expit(offset+a);pt=expit(T@b[m:]+a)
 wc=pc*(1-pc);result=[]
 for h,g in [(1,1),(1,0),(0,1),(0,0)]:
    ix=(t.S_hosp.values==h)&(t.weak.values==g)
    u=t[ix];e=pt[ix]-u.adl_next.to_numpy(float)
    if not len(e):continue
    # Negative Jacobian for source scores, update equation and mean error equation
    J=np.zeros((l+2,l+2));J[:l,:l]=H;J[-2,-2]=1;J[-1,-1]=1
    if updated:
        J[-2,-2]=wc.mean();J[-2,m:l]=wc@C/len(c)
    else:J[-2,:m]=-1/m
    wt=pt[ix]*(1-pt[ix]);J[-1,m:l]=-(wt@T[ix])/len(u);J[-1,-2]=-wt.mean()
    direction=np.linalg.solve(J.T,np.eye(l+2)[-1])
    rv=[q@direction[:l] for q in R]
    rv.append(score(c,(yc-pc)/len(c)).ravel()*direction[-2]*updated)
    rv.append(score(u,(e-e.mean())/len(u)).ravel())
    var=[v@v*len(v)/(len(v)-1) for v in rv];se=np.sqrt(sum(var))
    result.append(dict(admission=h,low=g,model='M'+str(j),n=len(e),people=u.pid.nunique(),cases=u.adl_next.sum(),observed=u.adl_next.mean()*100,predicted=100*pt[ix].mean(),error=e.mean()*100,lo=100*(e.mean()-1.96*se),hi=100*(e.mean()+1.96*se),se_source=100*np.sqrt(sum(var[:m])),se_update=100*np.sqrt(var[m]),se_evaluation=100*np.sqrt(var[m+1]),brier=(e@e)/len(e)))
 return result,pt
def run(conf,prior,out):
 raw=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl')
 k=get(conf,raw);k['S_hosp']=k.facility;raw['KLoSA']=k
 orig=['HRS','CHARLS','SHARE']
 D={}
 for key in orig+['KLoSA']:
    d=raw[key][['pid','wave','age','female','grip','S_hosp','adl_next']].dropna().reset_index(drop=True)
    d.pid=d.pid.astype(str);d['weak']=d.grip<np.where(d.female==1,16,27)
    D[key]=d
 rows=[];more=[]
 for key,d in D.items():
    mask=d.pid.map(lambda v:int.from_bytes(hashlib.sha256(f'TLHL19|{key}|{v}'.encode()).digest(),'big')%3==0)
    c=d[mask];t=d[~mask]
    assert set(c.pid).isdisjoint(t.pid)
    train=[D[n] for n in orig if n!=key]
    for mode in ('direct','updated'):
        pair=[]
        for j in (0,1):
            r,pred=check(train,c,t,j,mode=='updated')
            rows.extend(dict(target=key,mode=mode,**v) for v in r)
            pair.append((pred-t.adl_next.values)**2)
        for which,ix in [('total',np.ones(len(t),bool)),('admitted',(t.S_hosp==1).values),('admitted_weak',((t.S_hosp==1)&t.weak).values)]:
            h=t[ix];e=(pair[1]-pair[0])[ix];v=score(h,e-e.mean()).ravel();se=np.linalg.norm(v)/len(e)*np.sqrt(len(v)/(len(v)-1))
            more.append(dict(target=key,mode=mode,group=which,cal_n=len(c),eval_n=len(e),people=len(v),delta=e.mean(),lo=e.mean()-1.96*se,hi=e.mean()+1.96*se))
 r=pd.DataFrame(rows);r.to_csv(out/'group_errors.csv',index=False)
 pd.DataFrame(more).to_csv(out/'brier_conditional.csv',index=False)
 key=['target','mode','model','low','admission']
 z=r.merge(pd.read_csv(prior),on=key,suffixes=['','_old'])
 assert len(z)==48
 for name in r:
    if name in key+['brier']:continue
    d=z[name]-z.pop(name+'_old');assert abs(d).max()<1e-6;z[name]=d
 z.drop(columns=['derivative_max_error','brier']).to_csv(out/'maxcheck_bycell.csv',index=False)
 print(r.query('admission==low==1 and mode=="updated"').round(3).to_string(index=False))
if __name__=='__main__':
 cfg,prior,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True);run(json.load(open(cfg)),prior,out)
