import sys,pyreadstat
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Models'))
from audit_models import *
def get(conf,frames):
    file=conf['raw_files']['klosa_gateway']
    vnames=['iwstat','adlfiveb','hcfcl2y','hcftim2y','hcfnit2y']
    cols=['pid']+[f'r{w}{x}' for w in range(2,9) for x in vnames]
    a=pyreadstat.read_dta(file,usecols=cols)[0]
    assert len(a.columns)==len(cols)
    a.index=a.pid.astype(str);assert a.index.is_unique
    d=frames['KLoSA'].copy().reset_index(drop=True)
    assert d.pid.astype(str).isin(a.index).all()
    for w,g in d.groupby('wave'):
        p=a.loc[g.pid.astype(str),[f'r{int(w+1)}{s}' for s in vnames]]
        d.loc[g.index,vnames]=p.to_numpy(dtype=float)
    y=np.where((d.iwstat==1)&d.adlfiveb.notna(),(d.adlfiveb>0)*1.,np.nan)
    np.testing.assert_equal(d.adl_next.to_numpy(float),y)
    assert set(d.hcfcl2y.dropna().unique())=={0,1}
    d['facility']=d.hcfcl2y.where(d.iwstat==1)
    d['consistent']=d.facility.where(((d.facility==0)&(d.hcfnit2y==0))|((d.facility==1)&(d.hcfnit2y>0)))
    return d
def run(conf,base,out):
    frames=pd.read_pickle(Path(conf['cache_dir'])/'analytic_cohorts.pkl')
    d=get(conf,frames);qq=[]
    for w,g in d[d.adl_next.notna()].groupby('wave'):
        ok=g.hcftim2y.notna() & g.facility.notna()
        qq.append(dict(baseline_wave=w,adl_n=len(g),known=g.facility.count(),admitted=g.facility.sum(),days_consistent=g.consistent.count(),usable_counts=ok.sum(),count_disagrees=((g.hcftim2y[ok]>0)!=g.facility[ok]).sum()))
    pd.DataFrame(qq).to_csv(out/'qc.csv',index=False)
    ab=[];pools=[]
    for e in ['facility','consistent']:
        x=sub(d,'low_grip',e);vals,u=calc(x,'original')
        x.groupby(['M','S']).agg(n=('pid','size'),persons=('pid','nunique'),cases=('adl_next','sum'),risk=('adl_next','mean')).to_csv(out/(e+'_groups.csv'))
        vals.update(cohort='KLoSA',event=e,marker='low_grip')
        ab.append(dict(**vals,n=len(x),people=x.pid.nunique(),cases=x.adl_next.sum(),events=x.S.sum(),ror=np.exp(vals['log']),ror_low=np.exp(vals['log']-1.96*vals['log_se']),ror_high=np.exp(vals['log']+1.96*vals['log_se'])))
        if e=='consistent':continue
        for mode in ['original','country']:
            v=pd.read_csv(base/(mode+'_cells.csv'))
            V={k:np.pad(z,((0,1),(0,1))) for k,z in np.load(base/(mode+'_cov.npz')).items()}
            ix=v[v.cohort=='KLoSA'].index.tolist()
            assert len(ix)==4
            v.loc[len(v)]=vals
            ix.append(len(v)-1)
            us=[calc(sub(d,v.loc[i,'marker'],v.loc[i,'event']),'original')[1] for i in ix[:-1]]+[u]
            for key in V:
                U=pd.concat([z[key] for z in us],axis=1).fillna(0).values
                A=U.T@U
                np.testing.assert_allclose(A[:-1,:-1],V[key][np.ix_(ix[:-1],ix[:-1])],atol=1e-10)
                V[key][np.ix_(ix,ix)]=A
            s=v[v.marker!='frail_fi']
            for name,g in [('overall',s),('four',s[~s.cohort.isin(['HRS','CHARLS'])]),('admissions_mixed',s[s.event.isin(['S_hosp','facility'])]),('grip',s[s.marker=='low_grip'])]:
                pools.append(dict(mode=mode,group=name,**pool(g,V)))
    pd.DataFrame(ab).to_csv(out/'estimates.csv',index=False)
    pd.DataFrame(pools).to_csv(out/'stress_only.csv',index=False)
if __name__=='__main__':
    conf,base,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True);run(json.load(open(conf)),base,out)
