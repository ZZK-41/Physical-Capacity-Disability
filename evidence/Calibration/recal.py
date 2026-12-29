"""Projection test. Shared source, target calibration and evaluation influence vectors."""
from transfer import *
from audit_models import countries
def solve(x,y,offset=0,wt=1):
 b=np.zeros(x.shape[1])
 for i in range(60):
    p=expit(offset+x@b);s=(y-p)*wt;v=p*(1-p)*wt
    B=np.linalg.inv((x.T*v)@x)
    if abs(x.T@s).max()<1e-9:return b,B,s,v,p
    step=B@(x.T@s);b+=step*min(1,4/np.max(abs(x@step)))
 raise ValueError('separation')
def block(df,u):
 z=score(df,u)
 return z*np.sqrt(len(z)/(len(z)-1))
def test(train,c,t,j,key):
 N=len(train)
 z=[np.column_stack((np.tile(np.eye(N)[i],(len(d),1)),vector(d,j))) for i,d in enumerate(train)]
 n=[len(d) for d in train];X=np.vstack(z)
 b,B,s,_,_=solve(X,np.hstack([d.adl_next for d in train]),0,np.repeat(1/np.array(n),n))
 Us=np.vstack([block(d,g-g.mean(0)) for d,g in zip(train,np.split(s[:,None]*X,np.cumsum(n)[:-1]))])@B[:,N:]
 ac=vector(c,j);at=vector(t,j)
 co=ac@b[N:];to=at@b[N:]
 tr=[]
 for mode in ['all','other','weak','three']+(['country'] if key=='SHARE' else []):
    w=np.ones(len(c)) if mode=='all' else 1.-(c.weak*c.S_hosp).values
    both=pd.concat([c,t]);cols=[np.ones(len(both))]
    if mode in ('weak','three','country'):cols.append(both.weak)
    if mode in ('three','country'):cols.append(both.S_hosp)
    if mode=='country':
        nat=both.pid.str[:2].map(countries);assert nat.notna().all()
        ok=nat.iloc[:len(c)][w==1].value_counts()
        cat=nat.where(nat.isin(ok[ok>=150].index),'other')
        assert set(cat)==set(cat.iloc[:len(c)][w==1])
        cols.append(pd.get_dummies(cat,drop_first=True,dtype=float))
    x=np.column_stack(cols).astype(float);xc=x[:len(c)];xt=x[len(c):]
    a,H,r,v,pc=solve(xc,c.adl_next.values,co,w)
    p=expit(to+xt@a);y=t.adl_next.values;e=p-y
    V=(xt.T*0).T
    direction=H@(xc.T*v)@ac
    adj=at-xt@direction
    Uc=block(c,xc*r[:,None])@H
    index=2*t.S_hosp.values+t.weak.to_numpy(dtype=int)
    def err(I):
        a=I/I.sum();d=a*p*(1-p)
        return a@e,np.r_[Us@(d@adj),Uc@(d@xt),block(t,a*(e-a@e)).ravel()]
    errors=[err((index==i).astype(float)) for i in range(4)]
    q=np.array([x[0] for x in errors]);u=np.column_stack([x[1] for x in errors])
    iv=(index==3)
    if mode=='all':b0=q[3];u0=u[:,3];p0=p
    def save(tag,m,r):
        h=np.linalg.norm(r)*196
        tr.append(dict(target=key,model='M'+str(j),update=mode,quantity=tag,value_pp=100*m,lo=100*m-h,hi=100*m+h,cal_n=int(w.sum()),n=int(iv.sum()),obs_pct=y[iv].mean()*100,pred_pct=p[iv].mean()*100,brier_joint=np.mean(e[iv]**2),brier_overall=np.mean(e**2),coef_max_abs=max(abs(a))))
    save('weak_admitted',q[3],u[:,3]);save('change_vs_all',q[3]-b0,u[:,3]-u0)
    save('weak_nonadmitted',q[1],u[:,1])
    contrast=np.array([1,-1,-1,1])
    save('contrast',q@contrast,u@contrast)
    # Check derivative with refitting the target equation
    def F(beta):
        upd=solve(xc,c.adl_next.values,ac@beta,w)[0]
        return expit(at[iv]@beta+xt[iv]@upd).mean()
    dx=np.eye(ac.shape[1])*1e-5
    numeric=np.array([(F(b[N:]+v)-F(b[N:]-v))/2e-5 for v in dx])
    np.testing.assert_allclose(numeric,np.mean((p*(1-p))[iv,None]*adj[iv],axis=0),atol=1e-7)
 return tr
def run(conf,out):
 raw=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl');k=get(conf,raw);k['S_hosp']=k.facility;raw['KLoSA']=k
 orig=['HRS','CHARLS','SHARE'];D={};rows=[]
 for key in orig+['KLoSA']:
    d=raw[key][['pid','wave','age','female','grip','S_hosp','adl_next']].dropna().reset_index(drop=True)
    d.pid=d.pid.astype(str);d['weak']=d.grip<np.where(d.female==1,16,27)
    D[key]=d
 for key,d in D.items():
    mask=d.pid.map(lambda v:int.from_bytes(hashlib.sha256(f'TLHL19|{key}|{v}'.encode()).digest(),'big')%3==0)
    train=[D[n] for n in orig if n!=key]
    for j in (0,1):rows+=test(train,d[mask],d[~mask],j,key)
 a=pd.DataFrame(rows)
 b=pd.read_csv(out/'group_errors.csv').query("mode=='updated' and low==1 and admission==1")
 z=a.query("update=='all' and quantity=='weak_admitted'").merge(b,on=['target','model'])
 assert len(z)==8
 np.testing.assert_allclose(z.value_pp,z.error,atol=1e-6)
 # Earlier group-specific finite-sample adjustment uses only the subjects in the stratum
 assert (z.lo_x-z.lo_y).abs().max()<.025
 a.to_csv(out/'updates.csv',index=False)
 print(a.query("model=='M0' and ((quantity=='contrast' and update=='all') or (quantity=='weak_admitted' and update!='other'))").iloc[:,:7].round(2).to_string(index=False))
if __name__=='__main__':run(json.load(open(sys.argv[1])),Path(sys.argv[2]))
