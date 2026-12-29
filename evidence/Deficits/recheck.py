from pathlib import Path
import sys,os,json,pyreadstat
import numpy as np,pandas as pd
from scipy.stats import t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Models'))
from audit_models import design,fit
conf,prior,out=map(Path,sys.argv[1:4]);conf=json.load(open(conf))
out.mkdir(exist_ok=True,parents=True)
frames=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl')
ref=pd.read_csv(prior/'cells.csv')
base='hearte stroke cancre lunge diabe hibpe arthre psyche shlt'.split()
function='walk100a walk1a walksa climsa clim1a chaira stoopa lifta dimea armsa pusha moneya medsa shopa mealsa phonea mapa'.split()
checks=[];cells=[];groups=[];va=[]
for c,idcol in [('CHARLS','ID'),('ELSA','idauniq'),('MHAS','unhhidnp'),('HRS','hhidpn'),('SHARE','mergeid')]:
    print(c,flush=True)
    d=frames[c].copy().reset_index(drop=True)
    if c=='HRS':f=pd.read_pickle(Path(conf['cache_dir'])/'rand_core.pkl')
    else:
        file=conf['raw_files'][c.lower()+'_gateway']
        cols=set(pyreadstat.read_dta(file,metadataonly=True)[1].column_names)
        use=[idcol]+[f'r{int(t)}{v}' for t in d.wave.unique() for v in base+function if f'r{int(t)}{v}' in cols]
        f=pyreadstat.read_dta(file,usecols=use)[0]
    f.index=f[idcol].astype(str);assert f.index.is_unique
    assert d.pid.astype(str).isin(f.index).all()
    full=np.full(len(d),np.nan);red=full.copy()
    for wave,g in d.groupby('wave'):
        prefix=f'r{int(wave)}'
        z=pd.DataFrame(index=g.index)
        for key in base+function:
            if prefix+key in f:
                a=pd.to_numeric(f[prefix+key].loc[g.pid.astype(str)],errors="coerce").to_numpy(dtype=float)
                z[key]=np.where(pd.isna(a),np.nan,(a>=(4 if key=='shlt' else 1)).astype(float))
        for name,bl in [('bmi',(g.bmi<18.5)|(g.bmi>=35)),('dep',g.dep>=d.dep.quantile(.8)),('recall',g.recall<=d.recall.quantile(.2))]:
            z[name]=bl.astype(float).where(g[name].notna())
        for arr,u,mi in [(full,z,15),(red,z.drop(columns=function,errors='ignore'),9)]:
            arr[g.index]=u.mean(axis=1).where(u.count(axis=1)>=mi)
    np.testing.assert_allclose(full,d.fi,atol=1e-12,equal_nan=True)
    keep=np.isfinite(full+red)
    item={'cohort':c,'measured':len(d),'paired':int(keep.sum()),'full_discrepancy':float(np.nanmax(abs(full-d.fi)))}
    if not any(keep):va.append(item);continue
    cutoff=np.nanquantile(red,1-(full[np.isfinite(full)]>=.25).mean())
    item['threshold']=cutoff
    va.append(item)
    d['f']=full;d['r']=red;d=d.loc[keep].copy()
    d['rankF']=d.f.rank(pct=True,method='average')*2;d['rankR']=d.r.rank(pct=True,method='average')*2
    for lab,dem in [('reduced',False),('fixed',False),('rank',False),('rank_demo',True)]:
        mats=[];bb=[]
        for ev in ref.loc[ref.cohort==c,'event'].unique():
            g=d.dropna(subset=[ev,'adl_next']).copy();g['S']=g[ev]
            A=[];B=[]
            for L in [0,1]:
                g['M']=g[['rankF','rankR'][L]] if 'rank' in lab else ((g.f>=.25) if not L else (g.r>=(.25 if lab=='fixed' else cutoff))).astype(float)
                if dem:
                    for u in ['bmi_i','bmi_m','conde_i','smoken_i','smoken_m','dep_z','dep_m','recall_z','recall_m']:g[u]=0.
                X=np.column_stack([design(g,'original'),g.S*g.M])
                b,res,H,score,nit=fit(X,g.adl_next.to_numpy(float))
                w=pd.Series((X@H[:,-1])*res,index=g.pid).groupby(level=0).sum()
                n,k=X.shape;l=len(w)
                A.append(w*np.sqrt(l/(l-1)*(n-1)/(n-k)));B.append(b[-1])
            V=pd.DataFrame({'full':A[0],'reduced':A[1],'reduced_over_full':A[1]-A[0]})
            z=np.r_[B,B[1]-B[0]];mats.append(V);bb.append(z)
            row=dict(cohort=c,event=ev,method=lab,n=len(g))
            for name,q in zip(V.columns,z):
                se=np.linalg.norm(V[name]);row[name]=np.exp(q);row[name+'_se']=se
                if 'rank' not in lab:
                    old=ref[(ref.cohort==c)&(ref.threshold==lab)&(ref.event==ev)].iloc[0]
                    assert old.rows==len(g)
                    checks.append([c,ev,lab,name,q-old[name+'_log'],se-old[name+'_se']])
            cells.append(row)
        u=pd.concat(mats).groupby(level=0).sum()/len(mats)
        for name,q in zip(V.columns,np.mean(bb,axis=0)):
            groups.append(dict(cohort=c,method=lab,metric=name,log=q,se=np.linalg.norm(u[name])))
    pd.DataFrame(cells).to_csv(out/'estimates.csv',index=False)
pd.DataFrame(va).to_csv(out/'rebuilt.csv',index=False)
ch=pd.DataFrame(checks,columns='cohort event method metric diff_log diff_se'.split())
ch.to_csv(out/'checks.csv',index=False)
co=pd.DataFrame(groups);co.to_csv(out/'cohorts.csv',index=False)
pools=[]
for (lab,key),g in co.groupby(['method','metric']):
    for subset,u in [('all',g),('outside_HRS',g[g.cohort!='HRS']),('test',g[g.cohort.isin(['SHARE','ELSA'])])]:
        n=len(u);mu=u.log.mean();se=np.linalg.norm(u.se)/n
        h=t.ppf(.975,n-1)*max(se,u.log.sem())
        pools.append(dict(method=lab,group=subset,marker=key,estimate=np.exp(mu),low=np.exp(mu-1.96*se),high=np.exp(mu+1.96*se),t_low=np.exp(mu-h),t_high=np.exp(mu+h)))
a=pd.DataFrame(pools);a.to_csv(out/'pools.csv',index=False)
q=a.merge(pd.read_csv(prior/'summary.csv').rename(columns={'threshold':'method'}),on=['method','group','marker'],suffixes=['','_old'])
assert len(q)==18
for n in ['estimate','low','high','t_low','t_high']:np.testing.assert_allclose(q[n],q[n+'_old'],rtol=1e-5)
print(ch[['diff_log','diff_se']].abs().max())
print(a[a.group=='all'].round(3).to_string(index=False))
