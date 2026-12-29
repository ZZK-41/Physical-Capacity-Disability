"""Exploratory, conditional landmark analysis. No participant-level writes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[key]='1'
import argparse, zipfile, json, platform, hashlib, warnings
from pathlib import Path
import numpy as np, pandas as pd, patsy, pyreadstat, scipy, statsmodels.api as sm
from scipy.special import expit
from importlib.metadata import version
COV='cr(age, df=4) + female + C(educ_c) + C(wave) + bmi_i + bmi_m + conde_i + smoken_i + smoken_m + dep_z + dep_m + recall_z + recall_m'
SOURCES={'HRS':('hhidpn','adl5a',list(range(8,16))),'CHARLS':('ID','adlab_c',[1,2,3,4]),'ELSA':('idauniq','adla',list(range(2,10))),'SHARE':('mergeid','adla',[1,2,4,5,6,7,8]),'KLoSA':('pid','adlfiveb',list(range(1,9))),'MHAS':('unhhidnp','adla',[3,4,5])}
MARKERS=['low_grip','slow_gait','semi_fail','chair_slow','frail_fi']
EVENTS=['S_hosp','S_newdx','S_stroke','S_cancer','S_hipfx','S_fallinj']
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def normid(s):
    assert not s.isna().any()
    return s.astype(str).str.replace(r'\.0$','',regex=True)

def link(nm,base,cfg,cache):
    idcol,adl,waves=SOURCES[nm]
    d=base.reset_index(drop=True).copy()
    assert not d.duplicated(['pid','wave']).any()
    d['scheduled']=d.wave.isin(waves[:-2])
    assert d.wave.isin(waves[:-1]).all()
    if nm=='HRS':
        p=pd.read_pickle(cache/'hrs_panel.pkl')[['hhidpn','wave','f1_iwstat','f1_adl5a','f2_iwstat','f2_adl5a']].copy()
        p['pid']=p.hhidpn.astype(str)
        d=d.merge(p.drop(columns='hhidpn'),on=['pid','wave'],how='left',validate='one_to_one',indicator=True)
        assert d['_merge'].eq('both').all()
        d=d.rename(columns={'f1_adl5a':'f1_adl','f2_adl5a':'f2_adl'})
    else:
        cols=[idcol]+[f'r{w}{s}' for w in waves[1:] for s in ['iwstat',adl]]
        if nm=='CHARLS':
            p=pd.read_pickle(cache/'hcharls.pkl')[cols].copy()
        else:
            p,meta=pyreadstat.read_dta(cfg['raw_files'][nm.lower()+'_gateway'],usecols=cols,apply_value_formats=False)
            assert set(cols)==set(p)
            assert 5 in meta.variable_value_labels[f'r{waves[-1]}iwstat']
        p.index=normid(p[idcol])
        ids=normid(d.pid)
        assert p.index.is_unique and ids.isin(p.index).all(), nm
        for lag in (1,2):
            for var,field in [(adl,'adl'),('iwstat','iwstat')]:
                v=np.full(len(d),np.nan)
                for w in d.wave.unique():
                    j=waves.index(w)+lag
                    if j>=len(waves):continue
                    idx=np.where(d.wave==w)[0]
                    v[idx]=pd.to_numeric(p[f'r{waves[j]}{var}'],errors='coerce').reindex(ids.iloc[idx]).to_numpy()
                d[f'f{lag}_{field}']=v
    for lag in (1,2):
        a=d[f'f{lag}_adl'];status=d[f'f{lag}_iwstat']
        assert not (a<0).any()
        d[f'out{lag}']=np.where(status.eq(1)&a.notna(),a.gt(0).astype(float),np.nan)
    assert np.allclose(d.out1,d.adl_next,equal_nan=True),nm
    assert not d.out2[~d.scheduled].notna().any()
    d['death']=d.f2_iwstat.isin([5,6])
    d['composite']=np.where(d.death,1.,d.out2)
    t1=d.out1.notna();c=t1&d.scheduled;land=c&d.out1.eq(0);f=land&d.composite.notna();observed=land&d.out2.notna()
    print(nm,'landmark waves',int(land.sum()),flush=True)
    masks={'baseline':d.wave.notna(),'t1_known':t1,'t1_known_t2_scheduled':c,'C_observed':c&d.out2.notna(),'C_positive':c&d.out2.eq(1),'t1_free_t2_scheduled':land,'D_observed':observed,'D_positive':land&d.out2.eq(1),'deaths':land&d.death,'F_observed':f,'F_positive':land&d.composite.eq(1),'lost_unknown':land&d.composite.isna()}
    out={'cohort':nm,'t1_disagreements':int((d.adl_next.fillna(-1)!=d.out1.fillna(-1)).sum())}
    for k,mask in masks.items():
        out[k]=int(mask.sum());out[k+'_persons']=d.loc[mask,'pid'].nunique()
    assert out['F_observed']==out['D_observed']+out['deaths']==out['t1_free_t2_scheduled']-out['lost_unknown']
    return d,out

def fit(z,full,check):
    y,X=patsy.dmatrices('y ~ '+('M*S' if full else 'M + S')+' + '+COV,z,return_type='dataframe',NA_action='drop')
    assert len(X)==len(z)
    X=X[[j for j in X if j=='Intercept' or X[j].std()>0]]
    _,r=np.linalg.qr(X.values);diag=np.abs(np.diag(r))
    X=X.loc[:,diag>1e-8*diag.max()]
    names=list(X); X=np.ascontiguousarray(X.values); y=y.values.ravel()
    pid=z.pid.to_numpy()
    with warnings.catch_warnings(record=True) as warn:
        warnings.simplefilter('always')
        model=sm.GLM(y,X,family=sm.families.Binomial())
        res=model.fit(cov_type='cluster',cov_kwds={'groups':pid})
    b=res.params
    n,k=X.shape;g=z.pid.nunique()
    correction=(g/(g-1)*(n-1)/(n-k))**0.5
    B=-np.linalg.inv(model.hessian(b))
    influence=model.score_obs(b)@B
    main=names.index('M');event=names.index('S');ix=names.index('M:S') if full else None
    def values(beta,grad=False):
        base=X@beta-X[:,main]*beta[main]-X[:,event]*beta[event]
        if full:base-=X[:,ix]*beta[ix]
        risks=[];gr=np.zeros(k)
        for m,s,sign in [(0,0,1),(0,1,-1),(1,0,-1),(1,1,1)]:
            p=expit(base+m*beta[main]+s*beta[event]+(m*s*beta[ix] if full else 0))
            risks.append(p.mean())
            if grad:
                wt=(p*(1-p))/n
                q=wt@X
                q[main]=m*wt.sum();q[event]=s*wt.sum()
                if full:q[ix]=m*s*wt.sum()
                gr+=sign*q
        return np.dot([1,-1,-1,1],risks), gr, risks
    ai,grad,risks=values(b,True)
    ag=0.
    if check:
        step=np.eye(k)*1e-5
        numeric=np.array([(values(b+h)[0]-values(b-h)[0])/(2e-5) for h in step])
        ag=float(np.max(np.abs(grad-numeric)));assert ag<1e-7
    return dict(b=b,ix=ix,converged=res.converged,warning_count=len(warn),ai=ai,risks=risks,ainf=influence@grad,binf=influence[:,ix] if full else None,ai_se=(grad@res.cov_params()@grad)**.5,log_se=res.bse[ix] if full else None,cor=correction,X=X,y=y,values=values,grad_err=ag,largest_beta=np.max(abs(b)))

def one(z,check=False,boot=False):
    a=fit(z,True,check);r=fit(z,False,check)
    pis=np.column_stack((a['binf']*a['cor'],a['ainf']*a['cor'],r['ainf']*r['cor'],(a['ainf']-r['ainf'])*a['cor']))
    cluster=pd.DataFrame(pis,index=z.pid.to_numpy(),columns=['log','obs','exp','gap']).groupby(level=0,sort=False).sum()
    se=np.linalg.norm(cluster.values,axis=0)
    assert np.allclose(se[:3],[a['log_se'],a['ai_se'],r['ai_se']],rtol=1e-5,atol=1e-9)
    log=a['b'][a['ix']]
    result=dict(log_ROR=log,log_se=se[0],ROR=np.exp(log),obs_pp=a['ai']*100,obs_se_pp=se[1]*100,exp_pp=r['ai']*100,exp_se_pp=se[2]*100,gap_pp=100*(a['ai']-r['ai']),gap_se_pp=100*se[3],converged=a['converged'] and r['converged'],warnings=a['warning_count']+r['warning_count'],max_abs_coef=max(a['largest_beta'],r['largest_beta']))
    for prefix,model in [('obs',a),('exp',r)]:
        result.update({f'{prefix}_p{label}':v for label,v in zip(('00','01','10','11'),model['risks'])})
    if check:result['gradient_max_error']=max(a['grad_err'],r['grad_err'])
    return result,cluster,(a,r,z.pid.to_numpy()) if boot else None

def dl(b,v):
    w=1/v;q=np.sum(w*(b-np.average(b,weights=w))**2);df=len(b)-1
    tau=max(0.,(q-df)/(w.sum()-w@w/w.sum())) if df else 0.
    w=1/(v+tau)
    return w/w.sum(),tau
def combine(g,V):
    ans={'cells':len(g),'cohorts':g.cohort.nunique()}
    ix=g.index.to_numpy()
    for field,term in [('log','log_ROR'),('obs','obs_pp'),('exp','exp_pp'),('gap','gap_pp')]:
        mult=1 if field=='log' else 100
        v=V[field][np.ix_(ix,ix)]*mult**2
        b=g[term].to_numpy()
        w,tau=dl(b,np.diag(v))
        if field=='obs':fixed=w
        if field in ('exp','gap'):w=fixed
        est=w@b
        se=(w@v@w+tau*(w@w))**.5
        ind=(w**2@(np.diag(v)+tau))**.5
        scale=np.exp if field=='log' else lambda a:a
        key='ROR' if field=='log' else field+'_pp'
        ans.update({key:scale(est),key+'_L':scale(est-1.96*se),key+'_U':scale(est+1.96*se),key+'_L_ind':scale(est-1.96*ind),key+'_U_ind':scale(est+1.96*ind),field+'_tau2':tau})
    assert np.isclose(ans['obs_pp']-ans['exp_pp'],ans['gap_pp'])
    return ans

def resample(obj,seed,reps):
    a,r,pid=obj
    codes,ids=pd.factorize(pid,sort=False)
    rng=np.random.default_rng(seed)
    def refit(mod,wt):
        x,y,b=mod['X'],mod['y'],mod['b'].copy()
        for it in range(25):
            p=expit(x@b)
            step=np.linalg.solve((x.T*(wt*p*(1-p)))@x,x.T@(wt*(y-p)))
            b+=step
            if max(abs(step))<1e-8:return b
        raise ArithmeticError()
    checks=[]
    for j in range(reps):
        wt=np.bincount(rng.integers(0,len(ids),size=len(ids)),minlength=len(ids))[codes]
        try:
            b1=refit(a,wt);b0=refit(r,wt)
            obs=a['values'](b1)[0]*100;exp=r['values'](b0)[0]*100
            checks.append([b1[a['ix']],obs,exp,obs-exp])
        except (ArithmeticError,np.linalg.LinAlgError):continue
    return len(checks),np.std(checks,axis=0,ddof=1) if len(checks)>1 else np.full(4,np.nan)

def run(args):
    out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
    cfg=json.load(open(args.config));cache=Path(cfg['cache_dir'])
    zf=zipfile.ZipFile(args.data)
    release=pd.read_csv(zf.open('Research_Data/tables/interaction_cells.csv'))
    release=release.loc[release.outcome.eq('adl_next')&release.capacity_measure.isin(MARKERS)&release.event.isin(EVENTS)].copy()
    assert len(release)==89 and release.capacity_measure.eq('frail_fi').sum()==21
    base=pd.read_pickle(cache/'analytic_cohorts.pkl')
    checks=[];flow=[];status=[];rows=[];infs={};boots={};coverage=[];benchmarks=[]
    metadata=dict(python=platform.python_version(),packages={s:version(s) for s in ['numpy','pandas','scipy','statsmodels','patsy','pyreadstat']},cache_sha256={n:digest(cache/n) for n in ('analytic_cohorts.pkl','hrs_panel.pkl','hcharls.pkl')},data_sha256=digest(args.data),source_sizes_bytes={k:Path(v).stat().st_size for k,v in cfg['raw_files'].items() if k in [nm.lower()+'_gateway' for nm in list(SOURCES)[2:]]},script_sha256=digest(Path(__file__)))
    (out/'versions.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for nm in SOURCES:
        print('Starting',nm,flush=True)
        d,counts=link(nm,base[nm],cfg,cache);flow.append(counts)
        if nm=='SHARE':
            e=d[d.out1.eq(0)&d.scheduled&d.f2_iwstat.eq(6)]
            pd.DataFrame([dict(cohort=nm,code6_at_landmark=len(e),wave2_to4=(e.wave==1).sum(),other_steps=(e.wave!=1).sum())]).to_csv(out/'checks_death.csv',index=False)
        rel=release[release.cohort.eq(nm)]
        t=rel.sort_values('n_low_capacity_with_event',ascending=False).iloc[0]
        z=d.assign(y=d.adl_next,M=d[t.capacity_measure],S=d[t.event]).dropna(subset=['M','S','y'])
        got,_,_=one(z,True)
        for var,ref,factor in [('log_ROR','logit_interaction_coef',1),('log_se','logit_interaction_se',1),('obs_pp','AI_observed',100),('exp_pp','AI_predicted_distance',100),('obs_se_pp','AI_observed_se',100)]:
            err=abs(got[var]-t[ref]*factor)
            assert err<(1e-4 if var=='obs_se_pp' else 1e-6),(nm,var,err)
            checks.append({'cohort':nm,'marker':t.capacity_measure,'event':t.event,'quantity':var,'source':t[ref]*factor,'computed':got[var],'abs_diff':err})
        checks.append({'cohort':nm,'marker':t.capacity_measure,'event':t.event,'quantity':'max_gradient_error','source':0,'computed':got['gradient_max_error'],'abs_diff':got['gradient_max_error']})
        for des in ('D','C','F'):
            subset=d[d.out1.notna() if des=='C' else d.out1.eq(0)]
            targ='composite' if des=='F' else 'out2'
            active={'physical':set(),'frailty':set()}
            for t in rel.itertuples():
                m,s=t.capacity_measure,t.event
                category='frailty' if m=='frail_fi' else 'physical'
                label=dict(design=des,cohort=nm,category=category,marker=m,event=s)
                status.append(label)
                if min(subset[m].count(),subset[s].count())<500:
                    label['status']='screened_out';continue
                z=subset.dropna(subset=[m,s,targ]).copy()
                z['y']=z[targ];z['M']=z[m];z['S']=z[s]
                n11=(z.M*z.S).sum()
                if min(z.S.sum(),z.M.sum(),z.y.sum())<30 or n11<15:
                    label['status']='below_counts';continue
                if (z.y+2*z.S+4*z.M).nunique()!=8:
                    label['status']='empty_stratum';continue
                group='HRS' if nm=='HRS' else ('test' if nm not in ('HRS','CHARLS') else None)
                boot=des=='D' and m=='low_grip' and group is not None and group not in boots
                try:
                    vals,inf,bobj=one(z,boot,boot)
                except (ValueError,KeyError,np.linalg.LinAlgError) as exc:
                    label['status']='failure_'+type(exc).__name__;continue
                if not vals['converged'] or not np.isfinite(list(vals.values())).all():
                    label['status']='unstable';continue
                if boot:boots[group]=(nm,m,s,bobj,vals)
                i=len(rows)
                label['status']='used'
                rows.append(dict(cell_id=i,**label,n=len(z),persons=z.pid.nunique(),n_outcome=int(z.y.sum()),n_event=int(z.S.sum()),n_marker=int(z.M.sum()),n_joint=int(n11),**vals))
                infs[i]=inf
                active[category].update(z.index)
            for cat,idx in active.items():
                x=subset.loc[sorted(idx)]
                coverage.append(dict(design=des,cohort=nm,category=cat,n=len(x),persons=x.pid.nunique(),n_outcome=int(x[targ].sum()),deaths=int(x.death.sum())))
            print(nm,des,'total models paired',len(rows),flush=True)
            pd.DataFrame(rows).to_csv(out/'cells.csv',index=False);pd.DataFrame(status).to_csv(out/'eligibility.csv',index=False)
            pd.DataFrame(flow).to_csv(out/'flow.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
            pd.DataFrame(checks).to_csv(out/'checks_primary.csv',index=False)
    r=pd.DataFrame(rows);assert len(status)==267 and r.cell_id.tolist()==r.index.tolist()
    matrices={key:np.zeros((len(r),len(r))) for key in ('log','obs','exp','gap')}
    for nm,block in r.groupby('cohort',sort=False):
        ids=block.index.to_list()
        for key,V in matrices.items():
            X=pd.concat([infs[i][key] for i in ids],axis=1).fillna(0).to_numpy()
            V[np.ix_(ids,ids)]=X.T@X
    np.savez_compressed(out/'covariance.npz',**matrices)
    for key,V in matrices.items():
        v=r['log_se'].to_numpy() if key=='log' else r[key+'_se_pp'].to_numpy()/100
        assert np.allclose(np.diag(V),v*v,atol=1e-12)
        assert np.linalg.eigvalsh(V).min()>-1.e-8
    pools=[]
    r['common']=r.groupby(['cohort','marker','event']).design.transform('nunique')==3
    scopes={'all':list(SOURCES),'HRS_CHARLS':['HRS','CHARLS'],'test':list(SOURCES)[2:],'without_SHARE':[nm for nm in SOURCES if nm!='SHARE']}
    scopes.update({nm:[nm] for nm in SOURCES})
    for (des,category),df in r.groupby(['design','category']):
        for restrict in ('available','common'):
            for scope,names in scopes.items():
                g=df.loc[df.cohort.isin(names)&(df.common if restrict=='common' else True)]
                pool=dict(design=des,category=category,restriction=restrict,scope=scope)
                if len(g):pool.update(combine(g,matrices))
                else:pool.update({'cells':0,'cohorts':0})
                pools.append(pool)
    r.to_csv(out/'cells.csv',index=False)
    p=pd.DataFrame(pools);p.to_csv(out/'pools.csv',index=False)
    q=p[(p.restriction=='available')&(p.scope.isin(('all','test','HRS_CHARLS','without_SHARE')))]
    print(q[['design','category','scope','cells','ROR','ROR_L','ROR_U','obs_pp','exp_pp','gap_pp','gap_pp_L','gap_pp_U']].round(4).to_string(index=False),flush=True)
    old=pd.read_csv(zf.open('Research_Data/tables/review_S14_temporal_order.csv'))
    for cat,title in [('physical','Capacity measures'),('frailty','Frailty index')]:
        target=old[(old.row=='HRS + CHARLS: design D')&(old.column==title)].iloc[0]
        actual=q[(q.scope=='HRS_CHARLS')&(q.category==cat)&(q.design=='D')].iloc[0]
        for vr,ref in [('cells','k'),('ROR','estimate'),('ROR_L_ind','ci_low'),('ROR_U_ind','ci_high')]:
            benchmarks.append(dict(check='S14',target=cat,quantity=vr,expected=target[ref],actual=actual[vr],abs_diff=abs(actual[vr]-target[ref])))
    if args.archive:
        old=pd.read_csv(args.archive)
        old=old[old.design.eq('D_lag_free')]
        actual=r[(r.design=='D')&r.cohort.isin(['HRS','CHARLS'])]
        merged=old.merge(actual,on=['cohort','marker','event'],validate='one_to_one')
        benchmarks.append(dict(check='R05',target='all',quantity='matched_cells',expected=len(old),actual=len(merged),abs_diff=abs(len(merged)-len(old))))
        for vr,ref in [('n','n_x'),('log_ROR','logit_bMS'),('log_se','logit_bMS_se')]:
            err=np.max(np.abs(merged[vr if vr!='n' else 'n_y']-merged[ref]))
            benchmarks.append(dict(check='R05',target='all',quantity='max_error_'+vr,expected=0.,actual=err,abs_diff=err))
    pd.DataFrame(benchmarks).to_csv(out/'checks_legacy.csv',index=False)
    print('Maximum discrepancy old',max(k['abs_diff'] for k in benchmarks),flush=True)
    summary=[]
    for j,(group,(nm,m,s,obj,vals)) in enumerate(boots.items()):
        seed=20261217+j
        print('Bootstrap',nm,m,s,flush=True)
        count,sd=resample(obj,seed,args.reps)
        for key,b in zip(['log_se','obs_se_pp','exp_se_pp','gap_se_pp'],sd):
            summary.append(dict(cohort=nm,marker=m,event=s,seed=seed,attempts=args.reps,successful=count,quantity=key,bootstrap_se=b,analytic_se=vals[key],se_ratio=b/vals[key],gradient_max_error=vals['gradient_max_error']))
    pd.DataFrame(summary).to_csv(out/'checks_bootstrap.csv',index=False)
    assert max(k['abs_diff'] for k in benchmarks)<1e-6
    print('Complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',required=True,help='Local JSON as in the study source package with cache_dir and raw_files')
    ap.add_argument('--data',required=True,help='Original Research_Data.zip')
    ap.add_argument('--archive',help='Optional source r05_amplification_bound_cells.csv')
    ap.add_argument('--out',required=True)
    ap.add_argument('--reps',type=int,default=200)
    run(ap.parse_args())
