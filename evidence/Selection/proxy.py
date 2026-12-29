"""HRS death interview cross-check. Only aggregated results are written."""
import numpy as np,pandas as pd, pyreadstat, json
from zipfile import ZipFile
from io import BytesIO
from weighted import design,fit,ai,cell,COV

def interviews(file,needed):
    table=[]
    codes='a121 a123 a124 n099 n301 n302 z092 z093'.split()
    with ZipFile(file) as archive:
        for year in range(2008,2021,2):
            zname,=[n for n in archive.namelist() if f'randhrsexit{year}v' in n.lower() and n.lower().endswith('.zip')]
            with ZipFile(BytesIO(archive.read(zname))) as inner:
                dname,=[n for n in inner.namelist() if n.lower().endswith('.dta')]
                with pd.io.stata.StataReader(BytesIO(inner.read(dname)),convert_categoricals=False) as reader:
                    fields={s:s[-4:].lower() for s in reader.variable_labels() if s[-4:].lower() in codes}
                    assert set(fields.values())==set(codes) and len(fields)==len(codes)
                    xi=reader.read(columns=['hhidpn']+list(fields)).rename(columns=fields)
            table.append(xi[xi.hhidpn.isin(needed)].assign(ew=(year-1990)//2))
    r=pd.concat(table,ignore_index=True)
    return len(r),r.dropna(subset=['a124','n099','n301'],how='all')

def fractional(allrows,out):
    # Fractional mass for each unclassified death. One copy per record in standardisation.
    z=allrows.dropna(subset=['low_grip']).copy().reset_index(drop=True)
    z['M']=z.low_grip
    missing=z.S.isna().to_numpy()
    assert z.loc[missing,'D'].all()
    p=z[z.D].groupby('M').S.mean()
    z.S=z.S.fillna(0.)
    X,lab=design('M*S + '+COV,z)
    augment=X[missing].copy();augment[:,lab.index('S')]=1.;augment[:,lab.index('M:S')]=z.loc[missing,'M']
    A=np.vstack([X,augment]);yy=np.r_[z.y,z.y[missing]]
    results=[]
    for l0,l1 in [(1,1),(.5,.5),(2,2),(.5,2),(2,.5),(0,np.inf),(np.inf,0)]:
        def q(l,p):return 1. if np.isinf(l) else l*p/(1-p+l*p)
        q0=q(l0,p[0]);q1=q(l1,p[1])
        pr=np.where(z.loc[missing,'M']==1,q1,q0)
        w=np.ones(len(z));w[missing]=1-pr
        w=np.r_[w,pr]
        assert abs(w.sum()-len(z))<1.e-7
        coeff=[];vals=[]
        for use in (True,False):
            which=[i for i,k in enumerate(lab) if use or k!='M:S']
            names=[lab[i] for i in which]
            pen=np.array([0. if a in ('Intercept','M','S','M:S') else 1.e-7 for a in names])
            b,*_=fit(A[:,which],yy,w,pen)
            vals.append(100*ai(X[:,which],names,b)[0])
            if use:ror=np.exp(b[names.index('M:S')])
        results.append(dict(n=len(z),n_deaths=z.D.sum(),known_higher_grip=z[z.D&z.M.eq(0)].shape[0]-sum(missing&z.M.eq(0)),unknown_higher_grip=sum(missing&z.M.eq(0)),known_low_grip=z[z.D&z.M.eq(1)].shape[0]-sum(missing&z.M.eq(1)),unknown_low_grip=sum(missing&z.M.eq(1)),p_higher=p[0],p_low=p[1],odds_mult_higher=l0,odds_mult_low=l1,assign_higher=q0,assign_low=q1,ROR=ror,observed_pp=vals[0],expected_pp=vals[1],gap_pp=vals[0]-vals[1]))
    return pd.DataFrame(results)
def run(df,cfg,root,out):
    ref=root/'Exit/Results'
    df=df.assign(D=df.status1.eq(5),hhidpn=pd.to_numeric(df.key))
    assert (df.D==df.died_next.eq(1)).all() and df[df.D].hhidpn.is_unique
    ninter,iv=interviews(cfg['raw_files']['exit'],df.loc[df.D,'hhidpn'])
    t=df[df.D].merge(iv,on='hhidpn',how='left',validate='1:1')
    matchyr=t.byear.eq(t.z093)
    aligned=matchyr&t.bmonth.eq(t.z092)&t.bmonth.between(1,12)
    span=(t.a123*12+t.a121)-(t.z093*12+t.z092)
    ok=aligned&t.a123.between(2006,2023)&t.a121.between(1,12)&span.between(0,36)&(t.ew>t.wave)
    hospital=t.a124.eq(1)
    terminal=hospital&t.n301.between(1,97)&(t.n302.isin([2,3,4,5])|(t.n302.eq(1)&(t.n301>=24)))
    short=hospital&t.n301.between(1,23)&t.n302.eq(1)
    proxy=pd.Series(np.nan,index=t.index)
    proxy.loc[ok&t.n099.eq(5)&t.a124.isin([2,3,4,5,7])]=0.
    proxy.loc[ok&(terminal|t.n099.eq(1))]=1.
    t=t.assign(S=proxy,y=1.)
    gateway,_=pyreadstat.read_dta(cfg['raw_files']['eol'],usecols=['hhidpn','ralstcore','raxhosp'])
    h=t[t.wave<=11].merge(gateway,on='hhidpn',how='left',validate='1:1')
    match=h.wave.eq(h.ralstcore);comparable=match&h.S.notna()&h.raxhosp.isin([0,1])
    a=df[df.Y1.notna()&df.S_hosp.isin([0,1])].copy()
    assert not a.D.any()
    a=a.assign(S=a.S_hosp,y=a.Y1)
    truth=json.loads((ref/'linkage.json').read_text())
    qc=dict(HRS_frame=len(df),deaths=len(t),candidate_exit_rows=ninter,rows_after_excluding_uninformative=len(iv),prior_year_match=matchyr.sum(),prior_month_year_match=aligned.sum(),prior_month_year_and_plausible_death=ok.sum(),known_proxy=proxy.count(),positive_proxy=proxy.eq(1).sum(),negative_proxy=proxy.eq(0).sum(),positive_only_from_terminal_stay=(proxy.eq(1)&~t.n099.eq(1)).sum(),unknown_due_to_no_informative_proxy=t.ew.isna().sum(),unknown_due_to_mismatched_previous_interview=(t.ew.notna()&~aligned).sum(),unknown_due_to_death_timing=(aligned&~ok).sum(),unknown_due_to_residual_exposure=(ok&proxy.isna()).sum(),known_from_later_interview=(proxy.notna()&(t.ew>t.wave+1)).sum(),gateway_eligible=len(h),gateway_last_core_matched=match.sum(),gateway_comparable=comparable.sum(),gateway_agreement=(comparable&h.S.eq(h.raxhosp)).sum(),gateway_positive_but_protocol_negative=(comparable&h.S.eq(0)&h.raxhosp.eq(1)).sum(),gateway_negative_but_protocol_positive=(comparable&h.S.eq(1)&h.raxhosp.eq(0)).sum(),survivors_known_ADL_exposure=len(a),survivors_known_ADL_unknown_exposure=(df.Y1.notna()&df.S_hosp.isna()).sum(),unresolved_followup_excluded=(~df.D&df.Y1.isna()).sum())
    q=pd.DataFrame({'source':qc,'archive':truth});q['delta']=q.source-q.archive
    q.to_csv(out/'proxy_flow.csv',index_label='metric');assert q.delta.abs().max()==0 and set(qc)==set(truth)
    merged=pd.concat([a,t],ignore_index=True)
    ext=fractional(merged,out);ext.to_csv(out/'proxy_fractional.csv',index=False)
    archive=pd.read_csv(ref/'estimates.csv')
    rows=[]
    for row in archive.itertuples():
        scen=row.scenario;marker=row.marker
        if scen=='survivors':z=a.copy()
        else:
            assignments={'known':proxy,'next_only':proxy.where(t.ew==t.wave+1),'terminal_any':proxy.mask(ok&hospital,1.),'short_no':proxy.mask(ok&short&t.n099.eq(5),0.),'unknown_0':proxy.fillna(0.),'unknown_1':proxy.fillna(1.),'unknown_low_only':proxy.fillna(t[marker]),'unknown_high_only':proxy.fillna(1-t[marker]),'death_component':proxy}
            z=pd.concat([a,t.assign(S=assignments[scen])],ignore_index=True)
            if scen=='death_component':z['y']=z.D.astype(float)
        z=z.dropna(subset=[marker,'S']).copy()
        z['M']=z[marker]
        assert len(z)==row.n_person_waves and z.pid.nunique()==row.n_persons and z.D.sum()==row.n_deaths and z.y.sum()==row.n_outcome and z.S.sum()==row.n_admission and z.loc[z.D,'S'].sum()==row.n_admission_deaths and z.M.sum()==row.n_low_capacity and (z.M*z.S).sum()==row.n_low_capacity_with_event
        r,_=cell(z,False)
        attrs=dict(log='logit_interaction_coef',log_se='logit_interaction_se',ROR='ratio_of_odds_ratios',observed_pp='AI_observed_pp',observed_pp_se='AI_se_pp',expected_pp='AI_common_OR_pp',expected_pp_se='AI_common_OR_se_pp',gap_pp='AI_gap_pp',gap_pp_se='AI_gap_se_pp')
        err=max(abs(r[k]-getattr(row,v)) for k,v in attrs.items())
        if marker=='low_grip' and scen in ('unknown_low_only','unknown_high_only'):
            endpoint=ext.iloc[-2 if scen=='unknown_low_only' else -1]
            assert max(abs(endpoint[k]-r[k]) for k in ['ROR','observed_pp','expected_pp','gap_pp'])<1.e-6
        rows.append(dict(marker=marker,scenario=scen,deaths=row.n_deaths,max_error=err,**r))
        pd.DataFrame(rows).to_csv(out/'proxy_fits.csv',index=False)
        assert err<1.e-4,(marker,scen,err)
