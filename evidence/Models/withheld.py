"""Hold out entire joint low-capacity + event group. Never export grouped participant data."""
from audit_models import *
def run(cache,base,out):
    data=pd.read_pickle(cache/'analytic_cohorts.pkl')
    ref=pd.read_csv(base/'original_cells.csv').query("marker!='frail_fi'")
    rows=[];checks=[];excluded=[]
    for row in ref.itertuples():
        c,e,m=row.cohort,row.event,row.marker
        z=sub(data[c],m,e)
        d=z.sort_values('wave',kind='stable').drop_duplicates('pid').copy()
        if c=='SHARE':d['nation']=d.pid.str[:2].map(countries)
        primary=m=='low_grip' and e=='S_hosp'
        split=2*d.M+d.S
        mask=(split==3)
        train=d.loc[~mask];test=d.loc[mask]
        assert not set(train.pid)&set(test.pid) and split.nunique()==4
        minima=min(min(int(a.adl_next.sum()),len(a)-int(a.adl_next.sum())) for _,a in train.groupby(2*train.M+train.S))
        ok=len(test)>=100 and minima>=5
        meta=dict(cohort=c,marker=m,event=e,first=len(d),n_train=len(train),n_test=len(test),min_train_arm_count=minima,focus=primary,standard=ok)
        if not ok and not primary:
            excluded.append(dict(**meta,reason='support rule'));continue
        for mode in (['country','original'] if c=='SHARE' else ['original']):
            keys=['wave','educ_c']+(['nation'] if mode=='country' else [])
            support=pd.Series(True,index=test.index)
            for k in keys:support &= test[k].isin(set(train[k]))
            test2=test.loc[support]
            w=pd.concat([train,test2]);X=design(w,mode)
            n=len(train);x=X[:n];v=X[n:];y=train.adl_next.to_numpy(dtype=float);z=test2.adl_next.to_numpy(dtype=float)
            assert np.all(v[:,1:3]==1) and (x[:,1]*x[:,2]).sum()==0
            if np.linalg.matrix_rank(x.T@x)<x.shape[1]:
                excluded.append(dict(**meta,reason=mode+' rank deficient'));continue
            for ridge in [0,.01]:
                b,r,I,score,nit=fit(x,y,ridge)
                for k in [1.,1.25,1.50]:
                    xt=v.copy();xt[:,2]*=k
                    p=expit(xt@b);error=z-p;grad=xt.T@(p*(1-p))/len(v)
                    ua=(x@(I@grad))*r
                    v1=ua@ua*n/(n-len(b));v2=error.var(ddof=1)/len(v)
                    gap=error.mean();se=np.sqrt(v1+v2)
                    rows.append(dict(**meta,mode=mode,ridge=ridge,k=k,n_test_in_support=len(v),n_unsupported=len(test)-len(test2),observed_percent=z.mean()*100,
                                    predicted_percent=p.mean()*100,obs_minus_pred_pp=gap*100,lo_pp=(gap-1.96*se)*100,hi_pp=(gap+1.96*se)*100,train_se_pp=100*np.sqrt(v1),
                                    test_se_pp=100*np.sqrt(v2),event_coef=b[2],train_event_OR=np.exp(b[2]),brier=np.mean(error**2),maxscore=score,it=nit,max_b=max(abs(b))))
                    if primary and ridge==0:
                        def avg(beta):return expit(xt@beta).mean()
                        delta=1.e-5*np.eye(len(b))
                        num=np.array([(avg(b+a)-avg(b-a))/2e-5 for a in delta])
                        checks.append(dict(cohort=c,mode=mode,k=k,max_abs_gradient_error=max(abs(num-grad)),disjoint=True))
                        np.testing.assert_allclose(grad,num,atol=1e-7)
    r=pd.DataFrame(rows);r.to_csv(out/'masked_cells.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'masked_gradients.csv',index=False)
    pd.DataFrame(excluded).to_csv(out/'masked_exclusions.csv',index=False)
    u=r.query("mode=='country' or cohort!='SHARE'")
    assert len(u)//6+len(excluded)==68
    summary=[]
    for (pen,k),g in u[u.standard].groupby(['ridge','k']):
        f=g.obs_minus_pred_pp
        summary.append(dict(ridge=pen,k=k,eligible=len(g),median=f.median(),q25=f.quantile(.25),q75=f.quantile(.75),min=f.min(),max=f.max(),above=int((g.lo_pp>0).sum()),below=int((g.hi_pp<0).sum()),overlap=int(((g.lo_pp<=0)&(g.hi_pp>=0)).sum())))
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    pd.DataFrame(summary).to_csv(out/'masked_summary.csv',index=False)
    print(r.query('focus and ridge==0')[['cohort','mode','n_train','n_test','standard','k','observed_percent','predicted_percent','obs_minus_pred_pp','lo_pp','hi_pp']].round(3).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:4]))
