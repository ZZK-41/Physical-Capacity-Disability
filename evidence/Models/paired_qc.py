from audit_models import *
old=pd.read_csv(sys.argv[1]).rename(columns={'weight':'method'})
p=Path(sys.argv[2])
new=pd.read_csv(p/'pools.csv').query('mode=="original"')
keys=['group','method','k','cohorts']
new=new.rename(columns={c:c.replace('log','ror').replace('diff_full','random_x').replace('diff','resid').replace('exp','expected') for c in new if c not in keys})
pair=old.merge(new,on=keys,suffixes=['','_v'])
assert len(old)==len(pair)==29
for k in old:
 if k not in keys:pair[k]=pair[k+'_v']-pair[k]
x=pair[old.columns]
print(x.iloc[:,4:].abs().max().max())
x.to_csv(p/'paired_qc_deltas.csv',index=False)
assert x.iloc[:,4:].abs().max().max()<.001
