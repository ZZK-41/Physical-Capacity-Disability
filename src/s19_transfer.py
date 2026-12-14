"""Exploratory leave-one-cohort-out comparison. See validation_specification.md.
No participant-level input, model object, record, identifier or prediction is exported.
"""
from hashlib import sha256
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from settings import CACHE, RESULTS

COHORTS = ('HRS', 'CHARLS', 'SHARE')
TABLES = RESULTS / 'tables'


def load():
    cells = pd.read_csv(TABLES / 'interaction_cells.csv')
    ref = cells.query("outcome=='adl_next' and capacity_measure=='low_grip' and event=='S_hosp'").set_index('cohort')
    ready = pd.read_pickle(CACHE / 'analytic_cohorts.pkl')
    frames = {}
    for c in COHORTS:
        # Only observed values. No cohort-derived tertile, standardisation or fill.
        d = ready[c][['pid','wave','age','female','grip','S_hosp','adl_next']].dropna().copy()
        d['pid'] = d.pid.astype(str)
        check = [len(d), d.pid.nunique(), d.adl_next.sum(), d.S_hosp.sum()]
        np.testing.assert_array_equal(check, ref.loc[c, ['n_person_waves','n_persons','n_outcome','n_event']].to_numpy(float))
        assert not d.duplicated(['pid','wave']).any()
        assert d[['female','S_hosp','adl_next']].isin([0,1]).all().all()
        d['low'] = d.grip < np.where(d.female==1,16,27)
        frames[c] = d.reset_index(drop=True)
    return frames


def partition(d, c):
    def calibrate(pid):
        key = ('TLHL19|' + c + '|' + pid).encode('utf-8')
        return int(sha256(key).hexdigest(), 16) % 3 == 0
    mask = d.pid.map(calibrate)
    cal, test = d.loc[mask].copy(), d.loc[~mask].copy()
    assert len(cal) + len(test) == len(d) and set(cal.pid).isdisjoint(test.pid)
    return cal, test


def design(d, interaction):
    a = (d.age.to_numpy(float)-70)/10
    g = (d.grip.to_numpy(float)-25)/5
    h = d.S_hosp.to_numpy(float)
    cols = [a, a*a, d.female.to_numpy(float), g, h]
    if interaction:
        cols.append(g*h)
    return np.column_stack(cols)


def model(source, interaction):
    blocks, y, w = [], [], []
    n = sum(len(d) for d in source)
    for i,d in enumerate(source):
        # Two intercepts. Weight sums n/2 in each source.
        blocks.append(np.column_stack([np.full(len(d),1-i), np.full(len(d),i), design(d, interaction)]))
        y.append(d.adl_next.to_numpy(float))
        w.append(np.full(len(d), n/(2*len(d))))
    r = sm.GLM(np.concatenate(y), np.vstack(blocks), family=sm.families.Binomial(),
               freq_weights=np.concatenate(w)).fit(tol=1e-10)
    assert r.converged and np.isfinite(r.params).all()
    return r.params[:2].mean(), r.params[2:]


def predict(source, cal, test, interaction):
    alpha,beta = model(source, interaction)
    eta = alpha + design(cal,interaction) @ beta
    delta = brentq(lambda b: expit(eta+b).mean()-cal.adl_next.mean(),-50,50)
    assert abs(expit(eta+delta).mean()-cal.adl_next.mean()) < 1e-10
    score = alpha + design(test,interaction) @ beta
    return {'direct':expit(score), 'updated':expit(score+delta)}


def ci(values, pid):
    # Sandwich SE of a person-wave mean with participants as clusters.
    ids = pd.factorize(pid)[0]
    z = np.bincount(ids, weights=values-values.mean())
    m = len(z)
    se = np.sqrt(m/(m-1) * (z @ z)) / len(values)
    return (values.mean(),values.mean()-1.96*se,values.mean()+1.96*se)


def evaluate(target, frames):
    sources = [c for c in COHORTS if c!=target]
    cal, test = partition(frames[target],target)
    train = [frames[c] for c in sources]
    assert target not in sources and len(train)==2
    p0, p1 = [predict(train, cal, test, k) for k in (False,True)]
    y, pid = test.adl_next.to_numpy(float),test.pid.to_numpy()
    low, hosp = test.low.to_numpy(), test.S_hosp.to_numpy(int)
    stats,groups,contrasts,by_adm = [],[],[],[]
    for mode in ('direct','updated'):
        a,b = p0[mode], p1[mode]
        l0,l1 = (y-a)**2,(y-b)**2
        diff,lo,hi = ci(l1-l0,pid)
        assert np.isclose(diff,l1.mean()-l0.mean())
        stats.append(dict(target=target, mode=mode, sources='+'.join(sources),
            train_waves=sum(len(d) for d in train), train_people=sum(d.pid.nunique() for d in train),
            reserved_waves=len(cal),reserved_people=cal.pid.nunique(),
            eval_waves=len(test),eval_people=test.pid.nunique(),cases=int(y.sum()),
            observed=100*y.mean(),M0=100*a.mean(),M1=100*b.mean(),
            brier0=l0.mean(),brier1=l1.mean(),delta=diff,ci_low=lo,ci_high=hi))
        # Same scores within admitted and non-admitted person-waves (table S15B, admitted participants).
        for sub,take in (('admitted',hosp==1),('not admitted',hosp==0)):
            ds,ls,hs = ci((l1-l0)[take],pid[take])
            by_adm.append(dict(target=target, mode=mode, subset=sub,
                eval_waves=int(take.sum()),eval_people=len(np.unique(pid[take])),cases=int(y[take].sum()),
                observed=100*y[take].mean(),M0=100*a[take].mean(),M1=100*b[take].mean(),
                brier0=l0[take].mean(),brier1=l1[take].mean(),delta=ds,ci_low=ls,ci_high=hs))
        means = np.zeros(3)
        total = 0
        for h in (0,1):
            for g in (1,0):
                take = (hosp==h)&(low==g)
                total += take.sum()
                obs,lb,ub = ci(100*y[take],pid[take])
                m0,m1 = 100*a[take].mean(),100*b[take].mean()
                groups.append(dict(target=target,mode=mode,admission=h,low=g,
                    waves=int(take.sum()),people=len(np.unique(pid[take])),cases=int(y[take].sum()),
                    observed=obs,ci_low=lb,ci_high=ub,M0=m0,M1=m1,
                    error0=m0-obs,error1=m1-obs))
                means += (2*h-1)*(2*g-1)*np.array([obs,m0,m1])
        assert total==len(test)
        contrasts.append(dict(target=target,mode=mode,observed_pp=means[0],M0_pp=means[1],M1_pp=means[2]))
    return stats,groups,contrasts,by_adm


def main():
    frames = load()
    results = [evaluate(c,frames) for c in COHORTS]
    for name,blocks in zip(('scores','groups','contrasts','scores_by_admission'),zip(*results)):
        table = pd.DataFrame([r for block in blocks for r in block])
        table.to_csv(TABLES / f'transfer_{name}.csv',index=False)
    print('Three evaluation cohorts. Denominators, separation and score checks passed.')


if __name__=='__main__':
    main()
