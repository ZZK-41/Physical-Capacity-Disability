"""Independent computations. Python 3.13, see requirements; no original fitting code imported.
python audit_models.py CACHE Research_Data/tables NEWOUTPUT
Run on a trusted local pickle only. Aggregate export exclusively."""
from pathlib import Path
import json,sys,os
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.linalg import qr, pinvh
from patsy import dmatrix
from scipy.stats import t
HERE=Path(__file__).resolve().parent
countries=json.load(open(HERE/'country.json'))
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
def calc(d,mode):
    z=design(d,mode);y=d.adl_next.to_numpy(float)
    ids,people=pd.factorize(d.pid,sort=False)
    N=len(d);g=len(people)
    fac=np.sqrt(g/(g-1)*(N-1)/(N-z.shape[1]-1))
    vals={};u={};avg={}
    for full,key in [(False,'exp'),(True,'obs')]:
        X=np.column_stack((z,z[:,1]*z[:,2])) if full else z
        b,r,I,score,it=fit(X,y)
        vals[key+'_score']=score;vals[key+'_iterations']=it
        def collapse(q):
            return np.bincount(ids,weights=q,minlength=g)*fac
        if full:
            vals['log']=b[-1];u['log']=collapse((X@I[:,-1])*r)
        a=0;grad=0
        for m,s,sgn in [(0,0,1),(0,1,-1),(1,0,-1),(1,1,1)]:
            beta=b.copy();beta[1:3]=0
            if full:beta[-1]=0
            pp=expit(X@beta+b[1]*m+b[2]*s+(b[-1]*m*s if full else 0))
            vals[key+str(m)+str(s)]=pp.mean()
            q=pp*(1-pp);der=X.T@q/N;der[1:3]=[m*q.mean(),s*q.mean()]
            if full:der[-1]=m*s*q.mean()
            grad+=sgn*der;a+=sgn*pp
        vals[key]=a.mean();avg[key]=(a-a.mean())/N
        u[key]=collapse((X@(I@grad))*r)
    vals['diff']=vals['diff_full']=vals['obs']-vals['exp']
    u['diff']=u['obs']-u['exp']
    u['diff_full']=u['diff']+collapse(avg['obs']-avg['exp'])
    vals.update({key+'_se':np.linalg.norm(x) for key,x in u.items()})
    return vals,pd.DataFrame(u,index=people)
def pool(d,V,method='DL'):
    ans={'k':len(d),'cohorts':d.cohort.nunique()}
    for k in ['log','obs','exp','diff','diff_full']:
        y=d[k].to_numpy();s=d[k+'_se'].to_numpy();inv=1/s**2
        tau=max(0,(inv@((y-np.average(y,weights=inv))**2)-(len(y)-1))/(inv.sum()-inv@inv/inv.sum())) if len(y)>1 else 0
        if k in ['log','obs']:
            w=1/(s**2+tau) if method=='DL' else 1/d.groupby('cohort').cohort.transform('size').values
            w/=w.sum()
        cov=V[k][np.ix_(d.index,d.index)]
        theta=w@y;var=w@cov@w+(tau*(w@w) if method=='DL' else 0)
        q=1.959963984540054*np.sqrt(var)
        if method!='DL':q=t.ppf(.975,d.cohort.nunique()-1)*max(np.sqrt(var),d.groupby('cohort')[k].mean().sem())
        for a,f in [('',theta),('_lo',theta-q),('_hi',theta+q)]:ans[k+a]=np.exp(f) if k=='log' else 100*f
    return ans
def run(cache,tables,out):
    data=pd.read_pickle(cache/'analytic_cohorts.pkl')
    base=pd.read_csv(tables/'interaction_cells.csv').query("outcome=='adl_next'")
    ref=pd.read_csv(tables/'observed_expected_cells.csv')
    filt=['low_grip','slow_gait','semi_fail','chair_slow','frail_fi']
    e=['S_hosp','S_newdx','S_stroke','S_cancer','S_hipfx','S_fallinj']
    base=base[base.capacity_measure.isin(filt)&base.event.isin(e)].reset_index(drop=True)
    assert len(base)==89 and len(ref)==68
    counts=[];pick=set()
    for c,d in data.items():
        x=d[d.adl_or_death.notna()];ct=pd.read_csv(tables/'cohort_characteristics.csv').set_index('cohort').loc[c]
        row=[len(x),x.pid.nunique(),int((d.died_next==1).sum()),d.adl_next.count(),int(d.adl_next.sum())]
        assert row[0]==ct.person_waves and row[1]==ct.persons and row[0]==row[2]+row[3]
        assert d.age.min()>=(65 if c=='HRS' else 60)
        counts.append([c,*row])
        if c=='SHARE':
            d['nation']=d.pid.str[:2].map(countries);assert d.nation.notna().all()
        grip=d.groupby('female').grip.transform('quantile',q=1/3)
        assert ((d.grip<=grip)==d.low_grip.eq(1)).all()
        for m in filt:
            if m not in d or d[m].count()<500:continue
            for ev in e:
                if ev not in d or d[ev].count()<500:continue
                a=d[[m,ev,'adl_next']].dropna()
                if a.sum().min()>=30 and a.loc[(a[m]==1)&(a[ev]==1)].shape[0]>=15:pick.add((c,m,ev))
    assert pick==set(zip(base.cohort,base.capacity_measure,base.event))
    counts=pd.DataFrame(counts,columns=['cohort','eligible','people','deaths','followed','new_difficulty'])
    # Check model denominators against the cohort summary for the same run.
    reference=pd.read_csv(tables/'cohort_characteristics.csv').set_index('cohort')
    expected=reference.loc[counts.cohort, ['person_waves','persons','died_next_n','adl_next_known_n','adl_next_n']]
    if not np.array_equal(counts.iloc[:,1:].to_numpy(),expected.to_numpy()):
        raise ValueError('Rebuilt counts differ from cohort_characteristics.csv. Check cache and sources.')
    counts.to_csv(out/'denominators.csv',index=False)
    stored={};comparison=[];pools=[];covs={}
    for mode in ['original','country']:
        values=[];U={}
        for j,s in base.iterrows():
            c,m,h=s.cohort,s.capacity_measure,s.event;key=(c,m,h)
            if mode=='country' and c!='SHARE':res,u=stored[key]
            else:
                x=sub(data[c],m,h)
                assert [len(x),x.pid.nunique(),int(x.S.sum()),int(x.adl_next.sum()),int(x.M.sum()),int(x.M@x.S)]==[s.n_person_waves,s.n_persons,s.n_event,s.n_outcome,s.n_low_capacity,s.n_low_capacity_with_event]
                res,u=calc(x,mode)
                if mode=='original':
                    stored[key]=(res,u)
                    matches=[('log',s.logit_interaction_coef),('log_se',s.logit_interaction_se),('obs',s.AI_observed),('exp',s.AI_predicted_distance),('obs_se',s.AI_observed_se)]
                    matches.extend([('obs'+a+b,s['std_risk_M'+a+'S'+b]) for a in '01' for b in '01'])
                    if m!='frail_fi':
                        f=ref[(ref.cohort==c)&(ref.capacity_measure==m)&(ref.event==h)].iloc[0]
                        matches.extend([('diff',f.difference),('diff_se',f.se_difference),('diff_full_se',f.se_difference_covariate_averaging)])
                    for k,original in matches:comparison.append([c,m,h,k,original,res[k],res[k]-original])
            values.append(dict(cohort=c,marker=m,event=h,**res))
            U.setdefault(c,[]).append((j,u))
            if j%10==0:print(mode,j,c,flush=True)
        v=pd.DataFrame(values)
        v.to_csv(out/(mode+'_cells.csv'),index=False)
        V={q:np.zeros((len(base),len(base))) for q in ['log','obs','exp','diff','diff_full']}
        for c,blocks in U.items():
            ii=[k for k,_ in blocks]
            for q in V:
                z=pd.concat([u[q] for j,u in blocks],axis=1).fillna(0).to_numpy()
                V[q][np.ix_(ii,ii)]=z.T@z
        for q in V:np.testing.assert_allclose(V[q].diagonal(),v[q+'_se']**2,atol=1e-9)
        np.savez_compressed(out/(mode+'_cov.npz'),**V)
        phys=v[v.marker!='frail_fi']
        groups={'six cohorts':phys,'HRS and CHARLS':phys[phys.cohort.isin(['HRS','CHARLS'])],'four other cohorts':phys[~phys.cohort.isin(['HRS','CHARLS'])],'four other cohorts without SHARE':phys[~phys.cohort.isin(['HRS','CHARLS','SHARE'])],'six cohorts without SHARE':phys[phys.cohort!='SHARE'],'index':v[v.marker=='frail_fi'],'SHARE':phys[phys.cohort=='SHARE']}
        for col in ('marker','event','cohort'):
            for k,g in phys.groupby(col):
                if col=='cohort':groups['omit '+k]=phys[phys.cohort!=k]
                else:groups[k]=g
        for events in [['S_newdx'],['S_hosp'],['S_newdx','S_hosp']]:groups['omit '+'+'.join(events)]=phys[~phys.event.isin(events)]
        for group,g in groups.items():
            for method in (['DL','equal_cohorts'] if group in list(groups)[:5] else ['DL']):
                pools.append(dict(mode=mode,group=group,method=method,**pool(g,V,method)))
        del U
    pd.DataFrame(comparison,columns=['cohort','marker','event','field','source','recomputed','delta']).to_csv(out/'checks.csv',index=False)
    pp=pd.DataFrame(pools);pp.to_csv(out/'pools.csv',index=False)
    q=data['SHARE'];sens,_=calc(sub(q,'low_grip','S_hosp'),'strata')
    pd.DataFrame([sens]).to_csv(out/'share_country_wave.csv',index=False)
    print('Finished')
if __name__=='__main__':
    c,tb,o=map(Path,sys.argv[1:4]);o.mkdir(exist_ok=True,parents=True)
    run(c,tb,o)
