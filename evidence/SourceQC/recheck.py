"""Raw source files read locally, selected columns only, participant records never written."""
import os, sys, json,re,time
from pathlib import Path
import pyreadstat as rs,pandas as pd,numpy as np
conf=json.load(open(sys.argv[1]))
orig=Path(sys.argv[2])
out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
spec={'HRS':('hhidpn','adl5a',range(8,15)),'CHARLS':('ID','adlab_c',[1,2,3]),'ELSA':('idauniq','adla',[2,4,6,8]),'KLoSA':('pid','adlfiveb',range(1,8)),'MHAS':('unhhidnp','adla',[3]),'SHARE':('mergeid','adla',[1,2,4,5,6,7])}
data=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl')
frames={};meta=[]
for k in ['SHARE','HRS','CHARLS','ELSA','KLoSA','MHAS']:
    idv,adl,waves=spec[k]
    keys=['hrs_rand','hrs_gateway'] if k=='HRS' else [k.lower()+'_gateway']
    dfs=[]
    for src in keys:
        path=conf['raw_files'][src]
        print('Reading',src,flush=True)
        metadata=rs.read_dta(path,metadataonly=True)[1]
        stems='iwstat agey agey_b proxy nhmliv gripsum wspeed semidone semitan chr5sec hosp hosp1y fall fallinj hip hips hipe cancre stroke lunge hearte walkra dressa batha eata beda toilta urina adlfive adlfivem adlam adlabm_c adlfivebm adltot6m dressb bathb eatb toiltb bedb_k urinb'.split()+[adl]
        use=[s for s in metadata.column_names if s in [idv,'ragender'] or re.fullmatch('inw[0-9]+pm',s) or re.fullmatch('r[0-9]+('+'|'.join(stems)+')',s)]
        df=rs.read_dta(path,usecols=use,user_missing=False,apply_value_formats=False)[0]
        if k=='HRS' and src=='hrs_gateway':df=df[[c for c in df if c==idv or c not in dfs[0].columns]]
        for v in df.columns:
            if v!=idv:meta.append(dict(cohort=k,file=src,variable=v,label=metadata.column_names_to_labels[v],coding=str({a:b for a,b in metadata.variable_value_labels.get(v,{}).items() if isinstance(a,(int,float))})))
        df.index=df.pop(idv).astype(str);assert df.index.is_unique
        dfs.append(df)
    frames[k]=pd.concat(dfs,axis=1)
    print(k,frames[k].shape,len(data[k]),data[k].pid.astype(str).isin(frames[k].index).sum(),flush=True)
pd.DataFrame(meta).to_csv(out/'field_catalogue.csv',index=False)
print('Ready',flush=True)
recon=[];flow=[];check=[];diag=[]
cols={'HRS':'adl5a','CHARLS':'adlab_c','ELSA':'adla','SHARE':'adla','KLoSA':'adlfiveb','MHAS':'adla'}
procs={}
source_vars={}
for k in spec:
    print("Inspect",k,flush=True)
    f=frames[k]
    if k=='KLoSA':core=['dressb','bathb','eatb','bedb_k']
    else:core=['dressa','batha','eata','beda']
    baseline=spec[k][2]
    stages=[]
    for w in baseline:
        v=w+1 if (k,w)!=('SHARE',2) else 4
        x=data[k].query("wave==@w").reset_index(drop=True).copy()
        if len(x)==0:continue
        a=f.reindex(x.pid.astype(str)).reset_index(drop=True)
        assert x.pid.is_unique
        def take(fr,w,stem):
            c=f'r{w}{stem}';return fr[c].to_numpy(float) if c in fr else np.full(len(fr),np.nan)
        def g(m):return take(a,w,m)
        def h(m):return take(a,v,m)
        z=lambda m:take(f,w,m)
        evs=['hearte','stroke','cancre','lunge']
        levels=np.column_stack([g(t) for t in evs]);end=np.column_stack([h(t) for t in evs])
        origstat=g('iwstat');final=h('iwstat')
        recorded_death=final==5
        if (k,w)==('SHARE',2):
            recorded_death=recorded_death | (take(a,3,'iwstat')==5)
        alive=final==1
        yes=alive&np.isfinite(h(cols[k]))
        adj=(h(cols[k])>0).astype(float)
        adj[~yes]=np.nan
        at_risk=levels==0
        seen=np.column_stack([np.logical_or.reduce([take(a,ww,t)==1 for ww in range(1,w)] or [np.zeros(len(x),bool)]) for t in evs])
        known_pair=((levels==0)|(levels==1))&((end==0)|(end==1))
        any_known=alive&np.isfinite(end).any(1)
        pairs=(levels==0)&(end==1)
        broad=pairs.any(1).astype(float);broad[~any_known]=np.nan
        clean_elig=known_pair.all(1)&((levels==0)&(~seen)).any(1)&alive
        strict_new=(pairs&(~seen)).any(1).astype(float);strict_new[~clean_elig]=np.nan
        tmp={'adl_next':adj,'S_newdx':broad,'age':g('agey_b') if k=='HRS' else g('agey'),'female':(a.ragender.to_numpy()==2).astype(float)}
        grip=g('gripsum').copy();grip[(grip<=0)|(grip>(90 if k=='CHARLS' else 100))]=np.nan;tmp['grip']=grip
        if k!='KLoSA':
            dist={'ELSA':2.44,'MHAS':3}.get(k,2.5);tm=g('wspeed');speed=dist/np.where(tm>0,tm,np.nan);speed[speed>3]=np.nan;tmp['gait']=speed
        if k in ('HRS','CHARLS','ELSA'):
            sl=g('semitan') if k=='ELSA' else g('semidone')
            valid=np.isfinite(sl) if k=='ELSA' else np.isin(sl,[0,1])
            tmp['semi_fail']=np.where(valid,(sl<(10 if k=='ELSA' else 1)),np.nan)
        if k in ('CHARLS','ELSA','SHARE'):
            sl=g('chr5sec');tmp['chair_slow']=np.where((sl>0)&((sl<=60)|(k!='CHARLS')),sl>15,np.nan)
        x['strict_S_newdx']=strict_new
        for key,i in [('S_stroke',1),('S_cancer',2)]:
            risk=alive&(levels[:,i]==0)&np.isfinite(end[:,i])
            tmp[key]=np.where(risk,end[:,i]==1,np.nan)
            x['strict_'+key]=np.where(risk&~seen[:,i],end[:,i]==1,np.nan)
        if k in ('HRS','CHARLS','SHARE','MHAS'):
            hosp=h('hosp' if k=='HRS' else 'hosp1y')
            tmp['S_hosp']=np.where(alive&np.isfinite(hosp),hosp==1,np.nan)
        if k in ('HRS','ELSA','SHARE'):
            hp=h({'HRS':'hipe','ELSA':'hips','SHARE':'hip'}[k]);t=alive&np.isfinite(hp)
            if k=='HRS':t&=g('hipe')==0
            tmp['S_hipfx']=np.where(t,hp==1,np.nan)
        if k in ('HRS','ELSA','KLoSA'):
            fall=h('fall');injury=h('fallinj')
            valid=alive&((fall==0)|((fall==1)&np.isin(injury,[0,1])))
            x['strict_S_fallinj']=np.where(valid,((fall==1)&(injury==1)),np.nan)
            if k=='HRS':tmp['S_fallinj']=np.where(alive&np.isfinite(fall),injury==1,np.nan)
            else:tmp['S_fallinj']=x.strict_S_fallinj.to_numpy()
        for name,vals in tmp.items():
            assert name in x
            ok=np.isclose(x[name],vals,equal_nan=True,rtol=1e-10,atol=1e-10)
            check.append(dict(cohort=k,wave=w,variable=name,n=len(x),different=int((~ok).sum()),raw_finite=int(np.isfinite(vals).sum()),cache_finite=int(x[name].notna().sum())))
        # Original baseline re-creation from the entire source, including observations that did not qualify
        age=z('agey_b' if k=='HRS' else 'agey')
        eligible=(age>=(65 if k=='HRS' else 60))&(z(cols[k])==0)
        if k in ('HRS','CHARLS'):
            eligible&=z('wspeed')>=2.5/3
            if k=='HRS':eligible&=(f[f'inw{w}pm'].to_numpy()==1)&(z('proxy')==0)&(z('nhmliv')==0)
            else:eligible&=z('iwstat')==1
        else:eligible&=(z('iwstat')==1)&(z('gripsum')>0)&(z('gripsum')<=100)&(z('nhmliv')!=1)&(z('proxy')!=1)
        rawids=f.index[eligible];cacheids=pd.Index(x.pid.astype(str))
        flow.append(dict(cohort=k,wave=w,nextwave=v,eligible=int(eligible.sum()),cached=len(x),only_raw=len(rawids.difference(cacheids)),only_cache=len(cacheids.difference(rawids)),proxy_unknown=int(np.isnan(g('proxy')).sum()),proxy_positive=int((g('proxy')>=1).sum()),institution_unknown=int(np.isnan(g('nhmliv')).sum()),institution=int((g('nhmliv')==1).sum()),other_iwstat=int((origstat!=1).sum()) if k!='HRS' else 0,raw_adl_known=int(yes.sum()),raw_adl_events=int(np.nansum(adj)),death=int(recorded_death.sum()),iwstat6=int((final==6).sum()),iwstat2or3=int(np.isin(final,[2,3]).sum()),death_mismatch=int(((x.died_next==1)!=recorded_death).sum()),not_known=int(((~yes)&~recorded_death).sum())))
        extra=['toiltb'] if k=='KLoSA' else ['toilta','urina'] if k=='CHARLS' else ['walkra']
        for timing,s,valid in [('base',g,np.ones(len(x),bool)),('followup',h,yes)]:
            mat=np.column_stack([s(c) for c in core+extra])
            numobserved=np.isfinite(mat).sum(1)
            negmissing=(np.nansum(mat,axis=1)==0)&(numobserved<mat.shape[1])
            recalculated=np.nansum(mat==1,axis=1)
            diag.append(dict(cohort=k,wave=w,timing=timing,variables='+'.join(core+extra),n=valid.sum(),incomplete=int(((numobserved<mat.shape[1])&valid).sum()),unobserved=int(((numobserved==0)&valid).sum()),zero_despite_missing=int((valid&negmissing).sum()),adl_count_discrepant=int((valid&(s(cols[k])!=recalculated)).sum()),adl_binary_discrepant=int((valid&((s(cols[k])>0)!=(recalculated>0))).sum()),nonbinary_items=int((~np.isin(mat,[0,1])&np.isfinite(mat)&valid[:,None]).sum())))
        common0=np.column_stack([g(t) for t in core]);common1=np.column_stack([h(t) for t in core])
        commonok=(common0==0).all(1)&np.isin(common1,[0,1]).all(1)&yes
        x['y4']=np.where(commonok,(common1==1).any(1),np.nan)
        x['proxy_nh_flag']=(g('proxy')>=1)|(g('nhmliv')>=1)
        x['strict_S_newdx']=strict_new
        recon.append(dict(cohort=k,wave=w,complete_items=int(commonok.sum()),original_pos_common_rows=int(np.nansum(adj[commonok])),common_pos=int(np.nansum(x.y4)),diagnostic_records=int((yes&any_known).sum()),original_new=int(np.nansum(broad[yes])),strict_records=int((yes&clean_elig).sum()),strict_new=int(np.nansum(strict_new[yes])),no_known_risk=int((yes&any_known&~(at_risk&known_pair).any(1)).sum()),missing_pair_control=int((yes&(broad==0)&~known_pair.all(1)).sum()),missing_pair_case=int((yes&(broad==1)&~known_pair.all(1)).sum()),prior_positives=int((yes&(pairs&seen).any(1)).sum()),all_transitions_previously_positive=int((yes&(broad==1)&~(pairs&~seen).any(1)).sum()),prior_stroke=int((yes&(tmp['S_stroke']==1)&seen[:,1]).sum()),prior_cancer=int((yes&(tmp['S_cancer']==1)&seen[:,2]).sum()),fallers_unknown_injury=int((yes&(h('fall')==1)&~np.isfinite(h('fallinj'))).sum()) if k in ['HRS','ELSA','KLoSA'] else 0))
        stages.append(x)
    procs[k]=pd.concat(stages,ignore_index=True)
for name,v in [('reconstruction',check),('selection',flow),('adl_audit',diag),('sensitivity_denominators',recon)]:
    t=pd.DataFrame(v);t.to_csv(out/(name+'.csv'),index=False)
    if name=='reconstruction':print(t.query('different>0').groupby(['cohort','variable']).different.sum())
    else: print(t.drop(columns=['wave']).groupby('cohort').sum(numeric_only=True).to_string())
import ast
src=Path(__file__).resolve().parents[2]/'src'
tree=ast.parse((src/'s09_descriptives.py').read_text())
ccname=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='SHARE_COUNTRY')
x=procs['SHARE']
i2=x.query('wave==2')
u=frames['SHARE'].reindex(i2.pid)
assert ((u.r3iwstat==5)==(u.r4iwstat==6)).all()
missed=(x.wave==2)&x.pid.isin(u.index[(u.r3iwstat==5)&(u.r4iwstat==6)])
assert missed.sum()==429 and x.loc[missed,'pid'].is_unique and x.loc[missed,'adl_next'].isna().all()
x['missed']=missed
labels=['published_code','death_corrected','also_exclude_flagged']
tab=[];cnt=[];changes=[]
def scen(x,scenario):
    y=x.copy()
    if 'missed' in y:
        # Reconstruct the historical comparator only inside this in-memory copy.
        y.loc[y.missed,'died_next']=0. if scenario==labels[0] else 1.
    if scenario==labels[2]:y=y.loc[~y.proxy_nh_flag].copy()
    return y
def descriptive(q,cohort,scenario):
    assert q.query('died_next==1').pid.is_unique
    assert q.query('died_next==1').adl_next.isna().all()
    d=q.loc[q.died_next.eq(1)|q.adl_next.notna()].copy()
    n=dict(scenario=scenario,cohort=cohort,baseline=len(q),persons_baseline=q.pid.nunique(),person_waves=len(d),participants=d.pid.nunique(),waves_per_person=len(d)/d.pid.nunique(),age_mean=d.age.mean(),age_SD=d.age.std(),frac75_pct=100*d.age.ge(75).mean(),women=d.female.sum(),women_pct=d.female.mean()*100,observed=d.adl_next.count(),observed_persons=d.loc[d.adl_next.notna(),'pid'].nunique(),adl=d.adl_next.sum(),adl_pct=100*d.adl_next.mean(),death=d.died_next.eq(1).sum(),death_pct=d.died_next.eq(1).mean()*100,unknown=len(q)-len(d),unknown_pct=100*(1-len(d)/len(q)))
    for sex in [0,1]:
        a=d.loc[d.female.eq(sex),'grip']
        n.update({f'grip{sex}_mean':a.mean(),f'grip{sex}_SD':a.std(),f'grip{sex}_cutpoint':q.loc[q.female.eq(sex),'grip'].quantile(1/3)})
    for var in ['conde','fi','low_grip','slow_gait','semi_fail','chair_slow','frail_fi','S_hosp','S_newdx','S_stroke','S_cancer','S_hipfx','S_fallinj']:
        if var in d:
            n.update({var+'_known':d[var].count(),var+'_mean':d[var].mean(),var+'_sum':d[var].sum(),var+'_SD':d[var].std()})
    tab.append(n)
    if cohort=='SHARE':
        c=d.pid.str.slice(0,2).map(ccname)
        assert c.notna().all()
        for name,v in d.groupby(c):cnt.append(dict(scenario=scenario,country=name,person_waves=len(v),persons=v.pid.nunique(),new_deaths=v.missed.sum(),observed=v.adl_next.count()))
for scenario in labels:
    group=[]
    for k,t in procs.items():
        q=scen(t,scenario)
        descriptive(q,k,scenario)
        group.append(q.assign(pid=k+'_'+q.pid))
    descriptive(pd.concat(group,ignore_index=True),'ALL',scenario)
ta=pd.DataFrame(tab)
ta.to_csv(out/'table1_flow_S4.csv',index=False)
pd.DataFrame(cnt).to_csv(out/'SHARE_country.csv',index=False)
print(ta.loc[ta.cohort.isin(['ALL','SHARE','CHARLS'])].iloc[:,:20].to_string(),flush=True)
print(ta.loc[ta.cohort.eq('SHARE')].T.to_string(),flush=True)
print(pd.DataFrame(cnt).query('scenario=="death_corrected" and new_deaths>0').to_string())
import timing_engine as pool
ref=pd.read_csv(orig/'tables/interaction_cells.csv')
markers=['low_grip','slow_gait','semi_fail','chair_slow']
events=['S_hosp','S_newdx','S_stroke','S_cancer','S_hipfx','S_fallinj']
ref=ref.query("outcome=='adl_next' and capacity_measure in @markers and event in @events").reset_index(drop=True)
print("Reference",len(ref),flush=True)
assert len(ref)==68
results=[];infs={};skips=[]
for idx,r in ref.iterrows():
    k=r.cohort;m=r.capacity_measure;e=r.event;x=procs[k]
    y=x.adl_next;evt=x[e];strict=x.get('strict_'+e,evt);ok=~x.proxy_nh_flag
    runs=[('original',y,evt),('strict_event',y,strict),('observed_eligibility',y.where(ok),evt),('both',y.where(ok),strict)]
    if k!='KLoSA':
        runs.extend([('complete_original',y.where(x.y4.notna()),evt),('four_items',x.y4,evt),('full_check',x.y4.where(ok),strict)])
    saved=[]
    for scenario,y1,e1 in runs:
        z=x.assign(y=y1,S=e1,M=x[m]).dropna(subset=['S','M','y'])
        info=dict(scenario=scenario,cell=idx,cohort=k,event=e,marker=m,n=len(z),persons=z.pid.nunique(),events=z.S.sum(),cases=z.y.sum(),both=(z.M*z.S).sum())
        if min(z.S.sum(),z.M.sum(),z.y.sum())<30 or info['both']<15:
            skips.append(info);continue
        checkset=z[['M','S','y']]
        for past,res,influ in saved:
            if past.equals(checkset):break
        else:
            res,influ,_=pool.one(z,check=idx in [0,27])
            saved.append((checkset,res,influ))
        if scenario=='original':
            assert np.allclose([res['log_ROR'],res['log_se'],res['obs_pp'],res['exp_pp']],[r.logit_interaction_coef,r.logit_interaction_se,r.AI_observed*100,r.AI_predicted_distance*100],atol=1e-6)
            assert len(z)==r.n_person_waves
        results.append({**info,**res})
        infs[idx,scenario]=influ
    if idx%5==0:print("Checked",idx,flush=True)
cells=pd.DataFrame(results)
cells.to_csv(out/'sensitivity_cells.csv',index=False)
if skips:pd.DataFrame(skips).to_csv(out/'excluded_after_filter.csv',index=False)
print('Threshold omissions',skips,flush=True)
pooled=[]
ids=set.intersection(*[set(g.cell) for _,g in cells.groupby('scenario')])
for scenario,f in cells.groupby('scenario',sort=False):
    f=f.reset_index(drop=True)
    V={ff:np.zeros((len(f),len(f))) for ff in ['log','obs','exp','gap']}
    for k,g in f.groupby('cohort'):
        ii=g.index.to_numpy()
        for ff in V:
            mm=pd.concat([infs[idx,scenario][ff] for idx in g.cell],axis=1).fillna(0.).to_numpy()
            V[ff][np.ix_(ii,ii)]=mm.T@mm
    if scenario in ('complete_original', 'four_items'):
        np.savez_compressed(out/(scenario+'_cov.npz'),**V)
    test=~f.cohort.isin(['HRS','CHARLS']);common=f.cell.isin(ids)
    for tag,g in [('all',f),('test',f[test]),('common',f[common]),('common_test',f[common&test]),('common_no_SHARE',f[common&f.cohort.ne('SHARE')]),*f.groupby('event'),*f.groupby('cohort')]:
        pooled.append(dict(scenario=scenario,group=tag,**pool.combine(g,V)))
pooled=pd.DataFrame(pooled)
pooled.to_csv(out/'sensitivity_pooled.csv',index=False)
print(pooled.query('group in ["all","common","test","common_test","S_newdx"]').loc[:,['scenario','group','cells','ROR','ROR_L','ROR_U','obs_pp','exp_pp','gap_pp','gap_pp_L','gap_pp_U']].to_string(),flush=True)
del infs
os.environ['STUDY_CONFIG']=str(Path(sys.argv[1]).resolve())
sys.path.insert(0,str(src.resolve()))
import analysis_core as A
import s11_attrition_weights as attr
import s05_robustness as rob
dsummary=[];dests=[];dwt=[]
de=pd.read_csv(orig/'tables/cells_restricted_analyses.csv')
de=de[de.analysis.str.startswith('extreme')].copy()
de['coef']=np.log(de.ratio)
de['se']=(np.log(de.hi)-np.log(de.lo))/3.92
ip=pd.read_csv(orig/'tables/cells_attrition_weighted.csv')
for scenario in labels:
    for model,ref0 in [('extreme',de),('weights',ip)]:
        for k in ['SHARE','CHARLS']:
            if k=='CHARLS' and scenario!=labels[2]: continue
            q=scen(procs[k],scenario)
            if model=='weights':
                q['ipw'],wt=attr.observation_weights(q)
                dwt.append(dict(scenario=scenario,cohort=k,**wt))
            else:q=rob.survivor_bound(q)
            for m in A.CAPACITY+(['frail_fi'] if model=='weights' else []):
                if m not in q or q[m].notna().sum()<500:continue
                for e in A.SHOCKS6:
                    if e not in q or q[e].notna().sum()<500:continue
                    if model=='weights':
                        row=attr.weighted_cell(q,k,m,e)
                        if row is None:continue
                        n=row['n'];b=row['coef'];se=row['se']
                    else:
                        z=q.assign(y=q.adl_next,M=q[m],S=q[e]).dropna(subset=['M','S','y'])
                        if min(z.S.sum(),z.y.sum(),z.M.sum())<30 or (z.S*z.M).sum()<15:continue
                        fit,_,_=A.fit('y ~ M*S + '+A.COV,z,'logit')
                        b=fit.params['M:S'];se=fit.bse['M:S'];n=len(z)
                    rr=ref0.query('cohort==@k and marker==@m and shock==@e')
                    if scenario==labels[1]:
                        assert len(rr)==1 and n==rr.n.iloc[0]
                        assert np.allclose([b,se],[rr.coef.iloc[0],rr.se.iloc[0]],atol=1e-7)
                    dests.append(dict(scenario=scenario,model=model,cohort=k,marker=m,shock=e,n=n,coef=b,se=se,ratio=np.exp(b),lo=np.exp(b-1.96*se),hi=np.exp(b+1.96*se),origin='recomputed'))
        gref=ref0.loc[~ref0.cohort.isin(['SHARE','CHARLS'] if scenario==labels[2] else ['SHARE'])]
        for r in gref.itertuples():
            dests.append(dict(scenario=scenario,model=model,cohort=r.cohort,marker=r.marker,shock=r.shock,n=r.n,coef=r.coef,se=r.se,ratio=np.exp(r.coef),lo=np.exp(r.coef-1.96*r.se),hi=np.exp(r.coef+1.96*r.se),origin='unchanged_reference'))
        f=pd.DataFrame(dests)
        f=f.loc[(f.scenario==scenario)&(f.model==model)]
        sel=f[f.marker.isin(A.CAPACITY)]
        for group,g in [('capacity',sel),('frailty_index',f[f.marker=='frail_fi']),*sel.groupby('cohort'),*sel.groupby('shock'),*sel.groupby('marker')]:
            if len(g)==0:continue
            pp=A.pool(g.coef,g.se,g.cohort)
            pp.pop('cohorts')
            dsummary.append(dict(scenario=scenario,model=model,group=group,**pp))
        print("Refitted",scenario,model,len(f),flush=True)
dsummary=pd.DataFrame(dsummary);dsummary.to_csv(out/'death_dependent_pooled.csv',index=False)
pd.DataFrame(dests).to_csv(out/'death_dependent_cells.csv',index=False)
pd.DataFrame(dwt).to_csv(out/'observation_weights.csv',index=False)
print(dsummary.query('group in ["capacity","frailty_index","SHARE","S_cancer","S_hipfx"]').to_string(),flush=True)
import hashlib,platform
from importlib.metadata import version
# Verify all endpoints and death states, then write selected aggregate diagnostics.
ddl=[]
for k,a in procs.items():
    for w,xx in a.groupby('wave'):
        nextw=(4 if k=='SHARE' and w==2 else w+1)
        current=frames[k][f'r{nextw}iwstat']
        wsel=current.reindex(xx.pid)
        known=wsel==5
        if k=='SHARE' and w==2:known=known|frames[k].r3iwstat.reindex(xx.pid).eq(5)
        assert known.sum()==scen(xx,labels[1]).died_next.eq(1).sum()
        ddl.append(dict(cohort=k,baseline=w,followup=nextw,raw_all_reports_thiswave_death=current.eq(5).sum(),raw_all_unknown=current.eq(9).sum(),eligible=len(xx),raw_all_eligible_status9=wsel.eq(9).sum(),eligible_without_adl_or_identified_death=len(xx)-xx.adl_next.count()-known.sum(),eligible_death_corrected=known.sum(),eligible_adl=xx.adl_next.count(),proxy_or_institution=xx.proxy_nh_flag.sum(),flagged_adl=xx.loc[xx.proxy_nh_flag,'adl_next'].count(),flagged_death=known.to_numpy()[xx.proxy_nh_flag].sum()))
pd.DataFrame(ddl).to_csv(out/'deaths_by_wave.csv',index=False)
def hashfile(p):
    with open(p,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
paths=[src/c for c in ['analysis_core.py','s03_build_other_cohorts.py','s09_descriptives.py','s05_robustness.py','s11_attrition_weights.py']]+[orig/'tables'/c for c in ['interaction_cells.csv','cells_restricted_analyses.csv','cells_attrition_weighted.csv']]+[Path(conf['cache_dir'])/'analytic_cohorts.pkl']
for path in conf['raw_files'].values():
    paths.append(Path(path))
pd.DataFrame([dict(file=p.name,size=p.stat().st_size,sha256=hashfile(p) if p.suffix.lower()!='.dta' else 'see existing source manifest') for p in paths]).to_csv(out/'sources.csv',index=False)
(out/'environment.txt').write_text(platform.python_version()+'\n'+'\n'.join([k+'=='+version(k) for k in ['numpy','pandas','statsmodels','patsy','scipy','pyreadstat']])+'\n')
check=pd.DataFrame(check)
assert check.different.sum()==0
assert not pd.DataFrame(flow)[['only_raw','only_cache','death_mismatch']].to_numpy().any()
assert not pd.DataFrame(diag)[['adl_binary_discrepant','adl_count_discrepant']].to_numpy().any()
n5=pd.DataFrame(recon).query('cohort!="KLoSA"')[['complete_items','original_pos_common_rows','common_pos']].sum()
print(n5.to_string())
print(ta.query("cohort=='ALL'").iloc[:,:19].to_string())
print('Matching original, corrected and flagged. All validation checks passed.')
# Split the extra CHARLS activity cases without disclosing survey rows.
ch=procs['CHARLS']
pieces=[]
for w,gp in ch.groupby('wave'):
    cv=frames['CHARLS'].reindex(gp.pid)
    mask=(gp.adl_next==1)&(gp.y4==0)
    toilet=cv[f'r{w+1}toilta'].eq(1).to_numpy()
    cont=cv[f'r{w+1}urina'].eq(1).to_numpy()
    assert (mask&~(toilet|cont)).sum()==0
    pieces.append(dict(wave=w,original_case_outside_core=int(mask.sum()),toileting_alone=int((mask&toilet&~cont).sum()),continence_alone=int((mask&~toilet&cont).sum()),both=int((mask&toilet&cont).sum())))
pd.DataFrame(pieces).to_csv(out/'CHARLS_extra_items.csv',index=False)
print('Additional items',pd.DataFrame(pieces).sum().to_dict())
for k in ['ELSA','MHAS']:
    path=conf['raw_files'][k.lower()+'_gateway']
    if k=='ELSA':
        rad=rs.read_dta(path,usecols=['radyear'])[0]
        assert rad.radyear.max()==2012
        print('Last recorded ELSA death year',rad.radyear.max())
    else:
        m=rs.read_dta(path,metadataonly=True)[1]
        assert {'r3hearte','r3lunge','r4lunge'}.isdisjoint(m.column_names)
        assert set(['r3respe','r4respe','r3hrtatte','r4hrtatte']).issubset(m.column_names)
rows=[];fes=[]
for scenario in labels:
    for k in ['HRS','CHARLS','ELSA','SHARE','MHAS']:
        if scenario!=labels[0] and k not in (['SHARE'] if scenario==labels[1] else ['CHARLS','SHARE']):
            rows.extend([{**r,'scenario':scenario} for r in rows if r['scenario']==labels[0] and r['cohort']==k])
            continue
        q=rob.survivor_bound(scen(procs[k],scenario))
        for e in A.SHOCKS6:
            if e not in q or q[e].notna().sum()<500:continue
            z=q.assign(y=q.adl_next,M=q.frail_fi,S=q[e]).dropna(subset=['M','S','y'])
            if min(z.S.sum(),z.y.sum(),z.M.sum())<30 or (z.S*z.M).sum()<15:continue
            fit,_,_=A.fit('y ~ M*S + '+A.COV,z,'logit')
            rows.append(dict(scenario=scenario,cohort=k,shock=e,n=len(z),coef=fit.params['M:S'],se=fit.bse['M:S']))
    g=pd.DataFrame(rows).query('scenario==@scenario')
    pp=A.pool(g.coef,g.se,g.cohort);pp.pop('cohorts')
    if scenario==labels[1]:
        hist=json.load(open(orig/'json/frailty_index_checks.json'))['fi_survivor_bound']
        assert np.isclose(hist['RE_exp'],pp['RE_exp']) and hist['k']==pp['k']
    fes.append(dict(scenario=scenario,**pp))
print(pd.DataFrame(fes).to_string(),flush=True)
pd.DataFrame(rows).to_csv(out/'death_FI_cells.csv',index=False)
pd.DataFrame(fes).to_csv(out/'death_FI_pooled.csv',index=False)
