"""Independent weighted score equations, paired covariance and analysis of the third visit."""
import pandas as pd,numpy as np
from scipy.special import expit
from scipy.linalg import solve
import patsy
COV='cr(age, df=4) + female + C(educ_c) + C(wave) + bmi_i + bmi_m + conde_i + smoken_i + smoken_m + dep_z + dep_m + recall_z + recall_m'
def design(form,z):
    X=patsy.dmatrix(form,z,return_type='dataframe',NA_action='raise')
    X=X.loc[:,[c for c in X if c=='Intercept' or X[c].nunique()>1]]
    diag=np.abs(np.diag(np.linalg.qr(X.to_numpy(),mode='r')))
    X=X.loc[:,diag>diag.max()*1.e-8]
    return np.ascontiguousarray(X.values),list(X.columns)
def fit(X,y,w,pen,b0=None):
    b=np.zeros(X.shape[1]) if b0 is None else b0.copy()
    ll=lambda v:np.dot(y*(X@v)-np.logaddexp(0,X@v),w)-.5*np.dot(v*v,pen)
    for j in range(80):
        pr=expit(X@b)
        H=(X.T*(w*pr*(1-pr)))@X+np.diag(pen)
        f=(y-pr)*w
        step=solve(H,X.T@f-pen*b,assume_a='pos')
        if np.max(abs(step))<1.e-7:return b,pr,f,H
        if np.max(abs(step))>.5:
            l=ll(b)
            while ll(b+step)<l-1e-8:step*=.5
        b+=step
    raise ValueError('No convergence')
def ai(X,names,b):
    a=np.zeros(len(b));est=0.
    ix=[names.index(k) for k in ('M','S','M:S') if k in names]
    base=X@b-X[:,ix]@b[ix]
    for m,s in [(0,0),(0,1),(1,0),(1,1)]:
        v=np.array([m,s,m*s])[:len(ix)]
        p=expit(base+v@b[ix])
        q=p*(1-p);g=q@X;g[ix]=q.sum()*v
        a+=g*((-1)**(m+s));est+=p.mean()*((-1)**(m+s))
    return est,a/len(X)
def cell(z,weighted,verify=False,known_death=False):
    # z contains eligible observations, one row per baseline, with or without follow-up.
    y=z.y.to_numpy();sel=np.isfinite(y);n=sel.sum()
    X,names=design('M*S + '+COV,z)
    # Outcome spline knots are computed in the estimation target; columns constant in held-out
    # slots receive weak stabilisation only. Follow-up status and outcomes are never imputed.
    assert {'M','S','M:S'}<=set(names)
    idx=names.index('M:S')
    g=z.pid.nunique()
    if weighted:
        Z,nn=design('M*S + '+COV+' + C(srh) + C(country)',z)
        # Support and response effects for country groups. Objective penalty in units of log-likelihood.
        pn=np.array([.04 if j!='Intercept' else .0 for j in nn])
    else:Z=None
    keys=[(X,names),(np.delete(X,idx,axis=1),[k for k in names if k!='M:S'])]
    def run(mult,derivative=True):
        if weighted:
            active=(~z.dead.to_numpy()) if known_death else np.ones(len(z),dtype=bool)
            gamma,p,score,Hg=fit(Z,sel.astype(float),mult*active,pn)
            if known_death:
                assert sel[~active].all()
                p[~active]=1.
            W=1/np.maximum(p[sel],.10)
            der=-W*(1-p[sel])*(p[sel]>.1)
        else:W=np.ones(n)
        vals=[];IF=[]
        for j,(A,anames) in enumerate(keys):
            T=A[sel,:]
            pn0=np.array([1.e-7 if a not in ('Intercept','M','S','M:S') else 0. for a in anames])
            beta,pred,s,H=fit(T,y[sel],mult[sel]*W,pn0)
            est,gradient=ai(A,anames,beta)
            if not j:vals.extend([beta[idx],est])
            else:vals.append(est)
            if not derivative:continue
            target=(np.column_stack([np.eye(len(beta))[:,idx],gradient]) if not j else gradient[:,None])
            L=solve(H,target,assume_a='pos')
            h=np.zeros((len(z),target.shape[1]))
            h[sel]=(T@L)*s[:,None]
            if weighted:
                adjust=Z[sel].T@((T@L)*(der*(y[sel]-pred))[:,None])
                h+=(Z@solve(Hg,adjust,assume_a='pos'))*score[:,None]
            IF.append(h)
        if not derivative:return np.array(vals)
        return np.array(vals),np.column_stack(IF),W
    v,h,w=run(np.ones(len(z)))
    err=0.
    if verify:
        direction=np.random.default_rng(20261217).choice([-1.,1.],size=g)[pd.factorize(z.pid)[0]]
        eps=1.e-4
        d=(run(1+eps*direction,False)-run(1-eps*direction,False))/(2*eps)
        err=np.max(np.abs(d-direction@h))
        assert err<2e-5,(d,direction@h,err)
    # Finite-cluster adjustment. Covariate distribution and knots held fixed.
    h*=np.sqrt(g/(g-1)*(n-1)/(n-X.shape[1]))
    v=np.r_[v,v[1]-v[2]];h=np.column_stack([h,h[:,1]-h[:,2]])
    h=pd.DataFrame(h,index=z.pid.to_numpy()).groupby(level=0).sum()
    v[1:]*=100;h.iloc[:,1:]*=100
    se=np.linalg.norm(h.to_numpy(),axis=0)
    o=dict(eligible=len(z),observed=n,respondents=z.loc[sel,'pid'].nunique(),eligible_people=g,obs_rate=n/len(z),min_weight=w.min(),p99_weight=np.percentile(w,99),max_weight=w.max(),capped=(w>=10).sum(),ESS=w.sum()**2/(w@w),verification_error=err,verified=verify)
    for i,k in enumerate(['log','observed_pp','expected_pp','gap_pp']):
        o[k]=v[i];o[k+'_se']=se[i]
    o.update(ROR=np.exp(v[0]),ROR_lo=np.exp(v[0]-1.96*se[0]),ROR_hi=np.exp(v[0]+1.96*se[0]))
    return o,h
def pool(x,mat):
    ans={}
    for j,k in enumerate(['log','observed_pp','expected_pp','gap_pp']):
        v=mat[j][np.ix_(x.index,x.index)]
        b=x[k].values;w=1/np.diag(v)
        Q=np.dot(w,(b-np.average(b,weights=w))**2)
        tau=max(0.,(Q-len(b)+1)/(w.sum()-w@w/w.sum())) if len(b)>1 else 0.
        if j<2:w=1/(np.diag(v)+tau);w=w/w.sum();fixed=w
        else:w=fixed
        se=np.sqrt(w@v@w+tau*(w@w))
        term='ROR' if j==0 else k
        for lab,mult in [('',0),('_lo',-1.96),('_hi',1.96)]:
            val=w@b+mult*se
            ans[term+lab]=np.exp(val) if j==0 else val
    assert abs(ans['observed_pp']-ans['expected_pp']-ans['gap_pp'])<1e-8
    return ans
def combine(rows,inf,out):
    tab=pd.DataFrame(rows)
    K=len(tab);mat=np.zeros((4,K,K))
    for c,g in tab.groupby('cohort'):
        for j in range(4):
            U=pd.concat([inf[i][j] for i in g.index],axis=1).fillna(0.).values
            mat[j][np.ix_(g.index,g.index)]=U.T@U
    np.savez_compressed(out/'weighted_covariance.npz',V=mat)
    pools=[]
    for (des,adj),g in tab.groupby(['design','analysis']):
        for lab,group in [('all',g),('test',g[~g.cohort.isin(['HRS','CHARLS'])]),('without_SHARE',g[g.cohort!='SHARE'])]+list(g.groupby('cohort')):
            pools.append(dict(design=des,analysis=adj,scope=lab,cells=len(group),cohorts=group.cohort.nunique(),**pool(group,mat)))
    result=pd.DataFrame(pools);result.to_csv(out/'pools.csv',index=False)
    print(result[result.scope=='all'].round(4).to_string(index=False))
def principal(records,root,out):
    orig=pd.read_csv(root/'Timing/cells.csv')
    orig=orig[(orig.category=='physical')&orig.common&orig.design.isin(['D','F'])]
    assert len(orig)==108
    rows=[];infs={};seen=set()
    for c,g in orig.groupby('cohort',sort=False):
        for t in g.itertuples():
            z=records[c].copy()
            if t.design=='D':z=z.loc[~z.dead].copy()
            z['y']=z.Y2 if t.design=='D' else z.YF
            z['M']=z[t.marker];z['S']=z[t.event]
            z=z.dropna(subset=['M','S'])
            z['srh']=z.srh.fillna(-1)
            z['supported']=z.groupby(['wave','country']).y.transform('count').gt(0)
            omitted=int((~z.supported).sum())
            assert z.y.count()==t.n
            for label in ['complete','weighted']:
                x=(z.dropna(subset='y') if label=='complete' else z[z.supported]).copy()
                verify=(c,t.design) not in seen and label=='weighted'
                r,h=cell(x,label=='weighted',verify)
                ck=0.
                if label=='complete':
                    ck=max(abs(r['log']-t.log_ROR),abs(r['observed_pp']-t.obs_pp),abs(r['expected_pp']-t.exp_pp),abs(r['gap_pp']-t.gap_pp))
                    assert ck<.0001,(c,t.marker,t.event,t.design,ck)
                if verify:seen.add((c,t.design))
                i=len(rows);rows.append(dict(id=i,design=t.design,analysis=label,cohort=c,marker=t.marker,event=t.event,archive_id=t.cell_id,unsupported=omitted,archive_error=ck,**r))
                infs[i]=h
            if len(rows)%8==0:print(c,t.design,t.marker,t.event,len(rows),flush=True)
            pd.DataFrame(rows).to_csv(out/'cells.csv',index=False)
    combine(rows,infs,out)

def additional(records,root,out):
    # Added post hoc in response to country-periods in SHARE with known deaths but no observed ADL.
    # Standardise to landmark-eligible units with both marker and event and any ADL support.
    out=out/'Death_fixed'
    out.mkdir(exist_ok=True)
    orig=pd.read_csv(root/'Timing/cells.csv')
    orig=orig[(orig.category=='physical')&orig.common&orig.design.eq('F')]
    assert len(orig)==54
    rows=[];infs={};seen=set()
    for c,g in orig.groupby('cohort',sort=False):
        for t in g.itertuples():
            z=records[c].copy()
            z['y']=z.YF
            z['M']=z[t.marker];z['S']=z[t.event]
            z=z.dropna(subset=['M','S'])
            z['srh']=z.srh.fillna(-1)
            z['supported']=z.groupby(['wave','country']).Y2.transform('count').gt(0)
            omitted=int((~z.supported).sum())
            deaths_omitted=int((~z.supported&z.dead).sum())
            assert z.y.count()==t.n
            x=z[z.supported].copy()
            check=c not in seen
            r,h=cell(x,True,check,known_death=True)
            seen.add(c)
            i=len(rows);rows.append(dict(id=i,design='F',analysis='death_fixed',cohort=c,marker=t.marker,event=t.event,archive_id=t.cell_id,unsupported=omitted,known_deaths_excluded=deaths_omitted,**r))
            infs[i]=h
            if len(rows)%10==0:print('F supports',len(rows),flush=True)
    pd.DataFrame(rows).to_csv(out/'cells.csv',index=False)
    combine(rows,infs,out)
def coverage(records,root,out):
    reduced=pd.read_csv(out/'cells.csv').query("analysis=='weighted'").copy()
    fixed=pd.read_csv(out/'Death_fixed/cells.csv')
    table=pd.concat([reduced,fixed],ignore_index=True)
    res=[]
    for (c,des,analysis),g in table.groupby(['cohort','design','analysis']):
        z=records[c].copy()
        if des=='D':z=z[~z.dead]
        raw=set();target=set()
        for r in g.itertuples():
            x=z.dropna(subset=[r.marker,r.event]).copy()
            raw.update(x.index)
            var='YF' if des=='F' and analysis=='weighted' else 'Y2'
            sel=x.groupby(['wave','country'])[var].transform('count').gt(0)
            x=x[sel]
            assert len(x)==r.eligible and x.YF.count()==r.observed
            target.update(x.index)
        a=z.loc[sorted(raw)];t=z.loc[sorted(target)];u=t[t.YF.notna()]
        res.append(dict(cohort=c,design=des,analysis=analysis,common_cells=len(g),before_support=len(a),excluded_support=len(a)-len(t),excluded_deaths=int(a.dead.sum()-t.dead.sum()),target=len(t),target_people=t.pid.nunique(),SRH_missing=t.srh.isna().sum(),observed=len(u),observed_people=u.pid.nunique(),deaths=int(u.dead.sum()),outcome=int(u.YF.sum()),unresolved=t.YF.isna().sum()))
    pd.DataFrame(res).to_csv(out/'common_coverage.csv',index=False)

def run(records,root,out):
    principal(records,root,out)
    additional(records,root,out)
    coverage(records,root,out)
