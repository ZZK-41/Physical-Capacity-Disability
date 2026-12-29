"""Independent follow-up reconstruction from original source ADL variables.
Run audit_selection.py. No individual-level output."""
import json,os,sys
from pathlib import Path
import pandas as pd, numpy as np,pyreadstat
spec={
'HRS':('hrs_rand','hhidpn','adl5a',range(8,16)),
'CHARLS':('charls_gateway','ID','adlab_c',range(1,5)),
'ELSA':('elsa_gateway','idauniq','adla',range(2,10)),
'KLoSA':('klosa_gateway','pid','adlfiveb',range(1,9)),
'MHAS':('mhas_gateway','unhhidnp','adla',[3,4,5]),
'SHARE':('share_gateway','mergeid','adla',[1,2,4,5,6,7,8])}
def canon(a):
    return a.astype(str).str.replace(r'\.0$','',regex=True)
def load(cfg,root,out):
    cohort=pd.read_pickle(Path(cfg['cache_dir'])/'analytic_cohorts.pkl')
    expected=pd.read_csv(root/'Timing/flow.csv').set_index('cohort')
    inds=pd.read_csv(root/'Timing/cells.csv')
    first=[]; status=[];support=[];cells=[];country_rows=[];coverage=[];records={};screen=[]
    for c in ['SHARE','CHARLS','ELSA','KLoSA','MHAS','HRS']:
        key,uid,ad,w=spec[c];print('Reading',c,flush=True)
        columns=[uid]+['r'+str(j)+k for j in w[1:] for k in ['iwstat',ad]]+['r'+str(j)+'shlt' for j in w[1:-1]]
        if c=='SHARE':columns+=['country','r3iwstat']
        if c=='ELSA':columns[columns.index('r3shlt')]='r3shlta'
        if c=='HRS':columns+=['r'+str(j)+'iwend'+k for j in w[:-1] for k in ('m','y')]
        p,meta=pyreadstat.read_dta(cfg['raw_files'][key],usecols=columns,apply_value_formats=False,user_missing=False)
        assert set(columns)<=set(p),set(columns)-set(p)
        if c=='ELSA':p['r3shlt']=p.r3shlta+10
        p.index=canon(p[uid]);assert p.index.is_unique
        b=cohort[c].copy().reset_index(drop=True)
        b['key']=canon(b.pid)
        assert b.key.isin(p.index).all() and not b.duplicated(['key','wave']).any()
        merged=[]
        for i,v in enumerate(w[:-1]):
            x=b[b.wave==v].copy();ix=x.key
            def rv(j,k):return pd.to_numeric(p.loc[ix,'r'+str(w[j])+k],errors='raise').to_numpy()
            for k in [1,2]:
                j=i+k
                st=rv(j,'iwstat') if j<len(w) else np.full(len(x),np.nan)
                y=rv(j,ad) if j<len(w) else np.full(len(x),np.nan)
                assert not (y<0).any()
                x['status'+str(k)]=st
                x['Y'+str(k)]=np.where((st==1)&np.isfinite(y),1.*(y>0),np.nan)
            x['sched']=i<len(w)-2
            x['srh']=rv(i+1,'shlt') if i<len(w)-2 else np.nan
            x['country']=p.loc[ix,'country'].to_numpy() if c=='SHARE' else 1
            if c=='HRS':
                x['byear']=rv(i,'iwendy');x['bmonth']=rv(i,'iwendm')
            merged.append(x)
        df=pd.concat(merged,ignore_index=True)
        assert len(df)==len(b) and np.allclose(df.Y1,df.adl_next,equal_nan=True)
        s=df.sched&df.Y1.notna()
        a=df[s].copy()
        a['dead']=a.status2.isin([5,6])
        a['YF']=a.Y2.mask(a.dead,1.)
        land=a[a.Y1==0].copy()
        counts={'baseline':len(df),'t1_known':int(df.Y1.notna().sum()),'t1_known_t2_scheduled':len(a),'C_observed':a.Y2.count(),'C_positive':a.Y2.sum(),'t1_free_t2_scheduled':len(land),'D_observed':land.Y2.count(),'D_positive':land.Y2.sum(),'F_observed':land.YF.count(),'F_positive':land.YF.sum(),'deaths':land.dead.sum(),'lost_unknown':land.YF.isna().sum()}
        for key0,n in counts.items():
            first.append(dict(cohort=c,metric=key0,source=int(n),archive=int(expected.loc[c,key0]),delta=n-expected.loc[c,key0]))
        if c=='SHARE':
            assert land.country.notna().all()
            cross=[]
            for v,subset in [(1,land[(land.wave==1)&(land.status2==6)]),(2,df[(df.wave==2)&(df.status1==6)])]:
                st=pd.to_numeric(p.loc[subset.key,'r3iwstat'],errors='raise')
                cross.append(dict(baseline_wave=v,code6_wave4=len(st),code5_wave3=int((st==5).sum()),other_code_wave3=int((st!=5).sum()),kept_in_D=0,kept_in_F_before_marker_filter=len(st) if v==1 else 0))
            pd.DataFrame(cross).to_csv(out/'share_death_check.csv',index=False)
        for v,g in land.groupby('wave'):
            row=dict(cohort=c,wave=v,landmark=len(g),observed=g.Y2.count(),dead=int(g.dead.sum()),unresolved=g.YF.isna().sum(),missing_ADL=int((g.status2.eq(1)&g.Y2.isna()).sum()))
            row.update({'status_'+str(st):int(g.status2.eq(st).sum()) for st in range(10)})
            row['missing_status']=int(g.status2.isna().sum());status.append(row)
        for (country,v),g in land.groupby(['country','wave']):
            support.append(dict(cohort=c,wave=v,n=len(g),D_n=int((~g.dead).sum()),D_obs=g.Y2.count(),F_n=len(g),F_obs=g.YF.count(),D_rate=g.Y2.count()/max(1,(~g.dead).sum()),F_rate=g.YF.count()/len(g)))
        for des in ['D','F','C']:
            u=a if des=='C' else land
            y='YF' if des=='F' else 'Y2'
            for cat in ['physical','frailty']:
                ids=set()
                for row in inds[(inds.cohort==c)&(inds.design==des)&(inds.category==cat)].itertuples():
                    m=row.marker;e=row.event
                    xx=u.dropna(subset=[m,e,y])
                    vals={'n':len(xx),'persons':xx.pid.nunique(),'n_outcome':xx[y].sum(),'n_event':xx[e].sum(),'n_marker':xx[m].sum(),'n_joint':(xx[m]*xx[e]).sum()}
                    dif=max(abs(getattr(row,k)-v) for k,v in vals.items());ids.update(xx.index)
                    cells.append(dict(cohort=c,design=des,category=cat,marker=m,event=e,rank_cell=row.cell_id,largest_count_error=dif,scheduled_measure=u[m].count(),scheduled_event=u[e].count(),would_pass_scheduled_filter=min(u[m].count(),u[e].count())>=500))
                b1=u.loc[list(ids)]
                coverage.append(dict(cohort=c,design=des,category=cat,n=len(b1),persons=b1.pid.nunique(),n_outcome=b1[y].sum(),deaths=b1.dead.sum()))
        records[c]=land
        if c=='HRS':records['HRS_original']=df
        pd.DataFrame(first).to_csv(out/'source_flow.csv',index=False)
        pd.DataFrame(status).to_csv(out/'status_by_wave.csv',index=False)
        pd.DataFrame(cells).to_csv(out/'matched_cells.csv',index=False)
        print(c,counts,flush=True)
    ss=pd.DataFrame(support)
    sr=[]
    for (c,v),g in ss.groupby(['cohort','wave']):
        for design in ('D','F'):
            n=g[design+'_n'];r=g[design+'_rate']
            sr.append(dict(cohort=c,wave=v,design=design,country_strata=len(g),eligible=n.sum(),zero_support_strata=(r==0).sum(),no_support=n[r==0].sum(),under10pct=n[r<.1].sum(),under50pct=n[r<.5].sum(),lowest_rate=r.min(),median_rate=r.median()))
    pd.DataFrame(sr).to_csv(out/'country_support.csv',index=False)
    cc=pd.DataFrame(coverage);cc.to_csv(out/'covered.csv',index=False)
    ref=pd.read_csv(root/'Timing/coverage.csv')
    idx=['cohort','design','category']
    pd.testing.assert_frame_equal(cc.set_index(idx).sort_index().sort_index(axis=1),ref.set_index(idx).sort_index().sort_index(axis=1),check_dtype=False)
    assert not pd.DataFrame(first).delta.abs().max() and not pd.DataFrame(cells).largest_count_error.max()
    return records
