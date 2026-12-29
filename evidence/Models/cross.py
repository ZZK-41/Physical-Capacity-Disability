from audit_models import *
cache,out=map(Path,sys.argv[1:])
data=pd.read_pickle(cache/'analytic_cohorts.pkl')
v=pd.read_csv(out/'original_cells.csv')
V=np.load(out/'original_cov.npz')
cov=np.zeros_like(V['diff'])
for c,g in v.groupby('cohort'):
    blocks=[calc(sub(data[c],s.marker,s.event),'original')[1] for s in g.itertuples()]
    A,B=(pd.concat([r[key] for r in blocks],axis=1).fillna(0).values for key in ['obs','exp'])
    cov[np.ix_(g.index,g.index)]=A.T@B
np.testing.assert_allclose(V['obs']+V['exp']-cov-cov.T,V['diff'],rtol=1e-7,atol=1e-13)
np.savez_compressed(out/'cross.npz',obs_exp=cov)
print('Verified joint cross-covariance.')
