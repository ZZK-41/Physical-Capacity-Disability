"""Check the two archives and recompute results from aggregate statistics only.
Run with Python, NumPy and pandas. No network, temporary files or archive extraction.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from statistics import NormalDist
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
Z = NormalDist().inv_cdf(.975)
RESULTS = {}
TARGETS = {}
CHECKS = 0


def require(ok, name):
    if not ok:
        raise ValueError(name)


def close(name, value, expected, tol=1e-8):
    global CHECKS
    a, b = (np.asarray(x, dtype=float) for x in (value, expected))
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            f'{name}: non-finite entry or shape mismatch')
    np.testing.assert_allclose(a, b, atol=tol, rtol=0, err_msg=name)
    CHECKS += 1


def digest_manifest(data):
    entries = {}
    for line in data.decode('utf-8').splitlines():
        h, name = line.split('  ', 1)
        require(name not in entries and '..' not in PurePosixPath(name).parts
                and not PurePosixPath(name).is_absolute(), f'Invalid entry {name}')
        entries[name] = h
    return entries


def directory_integrity():
    """Verify the two archives extracted side by side (the documented layout)."""
    code = ROOT
    data = ROOT.parent/'Research_Data'
    if not (code/'checksums.sha256').is_file() or not (data/'checksums.sha256').is_file():
        return False
    for root, label in ((code, 'Research_Code'), (data, 'Research_Data')):
        files = digest_manifest((root/'checksums.sha256').read_bytes())
        present = {p.relative_to(root).as_posix() for p in root.rglob('*')
                   if p.is_file() and '.git' not in p.relative_to(root).parts
                   and '__pycache__' not in p.parts and p.name != '.DS_Store'}
        expected = set(files) | {'checksums.sha256'}
        require(present == expected, label+' file list')
        for name, digest in files.items():
            raw = (root/name).read_bytes()
            require(sha256(raw).hexdigest() == digest, 'SHA-256: '+name)
            if label == 'Research_Data':
                RESULTS[name] = raw
        print(f'PASS {label} directory, {len(expected)} files including internal manifest')
    return True


def integrity():
    require(directory_integrity(), 'Place Research_Data beside the code directory and extract both manifests.')
    TARGETS.update(json.loads(RESULTS['verification_targets.json']))


def table(name):
    return pd.read_csv(BytesIO(RESULTS[name+'.csv']), float_precision='round_trip')


def matrix(name):
    with np.load(BytesIO(RESULTS[name+'.npz']), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def item(data, **where):
    for k, value in where.items():
        data = data[data[k] == value]
    require(len(data) == 1, f'Expected exactly one row for {where}')
    return data.iloc[0]


def variance_weights(y, cov):
    """DL moment estimator using the diagonal sampling variances."""
    v = np.diag(cov)
    require(len(v) == len(y) and (v > 0).all(), 'Sampling variances')
    h = 1 / v
    Q = h @ (y - (h @ y) / h.sum())**2
    tau2 = max(0., (Q - len(y) + 1) / (h.sum() - (h @ h) / h.sum())) if len(v)>1 else 0.
    w = 1 / (v + tau2)
    return w / w.sum(), tau2


def pool(y, cov, fixed=None, z=Z):
    """Retain observed weights for absolute predictions and paired residuals.
    Estimate heterogeneity separately for the quantity being pooled.
    """
    y = np.asarray(y, float)
    w, tau2 = variance_weights(y, cov)
    if fixed is not None:
        w = fixed
    spread = z * np.sqrt(w @ cov @ w + tau2 * (w @ w))
    return w @ y + spread * np.array([0., -1., 1.]), w


def bounds(row, key, ends=('_lo','_hi')):
    return row[[key, key + ends[0], key + ends[1]]].to_numpy(float)


def population():
    a = table('tables/sample_flow')
    n = table('evidence/Models/denominators').set_index('cohort')
    b = table('evidence/SourceQC/deaths_by_wave').groupby('cohort').sum()
    f = table('evidence/SourceQC/table1_flow_S4')
    f = f[(f.scenario=='death_corrected') & (f.cohort!='ALL')].set_index('cohort')
    for c,r in n.iterrows():
        close(c+' interval counts',
              [r.eligible,r.people,r.deaths,r.followed,r.new_difficulty],
              f.loc[c,['person_waves','participants','death','observed','adl']])
        close(c+' follow-up',
              [r.deaths, r.followed, r.eligible, f.loc[c,'unknown']],
              [b.loc[c,'eligible_death_corrected'], b.loc[c,'eligible_adl'],
               item(a,cohort=c,order=99).person_waves,
               b.loc[c,'eligible_without_adl_or_identified_death']])
    close('Full sample', [a[a.step=='no ADL difficulty at baseline'].person_waves.sum(),
          n.eligible.sum(), n.people.sum(), n.deaths.sum(), n.followed.sum(),
          f.observed_persons.sum(), n.new_difficulty.sum(), f.unknown.sum()],
          TARGETS['full_sample'])
    c = table('evidence/SourceQC/SHARE_country')
    c = c[c.scenario=='death_corrected']
    close('Country coverage',[len(c)+5, (c.observed>0).sum()+5,
                              item(c,country='Ireland').persons], TARGETS['countries'])
    v = table('addendum/Events/event_rates_by_cohort').dropna(subset=['n_events'])
    h = table('tables/cohort_characteristics').set_index('cohort')
    close('Event rates',v.rate_pct,(100*v.n_events/v.n_known_with_followup).round(1))
    for r in v.itertuples():
        close(f'{r.cohort} {r.event}', [r.n_events,r.n_known_with_followup],
              h.loc[r.cohort,['event_n_'+r.event,'event_known_n_'+r.event]])
    print('PASS cohorts, sample flow, country coverage and event rates')


def main_models():
    prefix = 'evidence/Models/'
    pooled = table(prefix+'pools')
    for mode in ['original','country']:
        c = table(prefix+mode+'_cells')
        S = matrix(prefix+mode+'_cov')
        for k in ['obs','exp','diff','log']:
            close(mode+' diagonal '+k, np.diag(S[k]), c[k+'_se']**2)
            close(mode+' symmetry '+k, S[k], S[k].T)
        for k in ['obs','exp']:
            close(mode+' risks '+k,c[k],c[k+'11']-c[k+'10']-c[k+'01']+c[k+'00'])
        close(mode+' paired residual',c['diff'],c.obs-c.exp)
        x = c[c.marker!='frail_fi']
        sets = {'six cohorts':x, 'index':c[c.marker=='frail_fi'],
                'HRS and CHARLS':x[x.cohort.isin(['HRS','CHARLS'])],
                'four other cohorts':x[~x.cohort.isin(['HRS','CHARLS'])],
                'four other cohorts without SHARE':x[~x.cohort.isin(['HRS','CHARLS','SHARE'])],
                'six cohorts without SHARE':x[x.cohort!='SHARE'], 'SHARE':x[x.cohort=='SHARE']}
        for col in ['event','marker']:
            sets.update(dict(list(x.groupby(col))))
        for a in ['S_hosp','S_newdx','S_newdx+S_hosp']:
            sets['omit '+a] = x[~x.event.isin(a.split('+'))]
        for a in x.cohort.unique():
            sets['omit '+a] = x[x.cohort!=a]
        for name,g in sets.items():
            target = item(pooled, mode=mode, group=name, method='DL')
            close(name+' cells',len(g),target.k)
            idx = np.ix_(g.index,g.index)
            w = None
            for key in ['log','obs','exp','diff']:
                v = S[key][idx]
                result,wt = pool(g[key], v, w)
                if key=='obs':
                    w = wt
                result = np.exp(result) if key=='log' else 100*result
                close(f'{mode} {name} {key}',result,bounds(target,key))
                if name=='six cohorts' and mode=='original':
                    print('PASS',{'log':'ROR', 'obs':'observed (pp)', 'exp':'predicted (pp)', 'diff':'paired residual (pp)'}[key],'estimate and 95% limits',np.round(result,7))
                    if key=='log':
                        independent,_ = pool(g[key], np.diag(np.diag(v)), z=Z)
                        r = item(table('tables/cohort_groups'),group=name)
                        close('independent limits',np.exp(independent[1:]),
                              [r.ror_ci_low_independent,r.ror_ci_high_independent])
                        close('SHARE weight',100*wt[g.cohort=='SHARE'].sum(),r.share_weight_ror_pct)
            if mode=='country' and name in ['six cohorts','six cohorts without SHARE']:
                q = item(table('addendum/Country/country_pools'),cells=len(g))
                close('country adjustment',bounds(target,'log'),[q.ror,q.lo,q.hi])
        if mode=='original':
            cross = matrix(prefix+'cross')['obs_exp']
            close('paired covariance',S['obs']+S['exp']-cross-cross.T,S['diff'])
            ids = np.ix_(x.index,x.index)
            # From the weighted regression normal equations, differentiate with
            # respect to both sets of cell estimates and retain their covariance.
            w = 1/x.obs_se.to_numpy()**2
            xc = x.exp.to_numpy()-np.average(x.exp,weights=w)
            yc = x.obs.to_numpy()-np.average(x.obs,weights=w)
            den = w @ (xc**2)
            slope = w @ (xc*yc)/den
            dx = w*(yc-2*slope*xc)/den
            dy = w*xc/den
            h = Z*np.sqrt(dx@S['exp'][ids]@dx + dy@S['obs'][ids]@dy + 2*dy@cross[ids]@dx)
            r = item(table('evidence/Slope/out/slopes'),group='six cohorts')
            close('joint slope',[slope,slope-h,slope+h],[r.slope,r.joint_lo,r.joint_hi])
    print('PASS DL pools by measure, event, cohort and exclusions, country models and paired slope')


def scenarios():
    base = 'addendum/S7/'
    y = table(base+'s7_all_rows')
    d = table(base+'s7_curves')
    v = table(base+'s7_cells_k1')
    grid = table(base+'s7_local_grid')
    S = matrix(base+'s7_gap_cov')
    close('S7 predictions', d.gap_pp,d.observed_pp-d.expected_pp)
    close('S7 k=1 file',v.gap_pp,v.observed_pp-v.expected_pp)
    require(len(y)==35 and len(d)==875 and len(v)==175,'S7 dimensions')
    for r in y.itertuples():
        one = v[v.row==r.row]
        g = d[(d.row==r.row)&(d.k==r.k)]
        tag = r.row+'__'
        keys = ['cohort','marker','event']
        require(len(g)==r.cells and np.array_equal(one[keys],g[keys]),tag+'cell order')
        O = S[tag+'observed']*10000
        A,w = pool(g.observed_pp,O)
        V = S[tag+str(r.k)]*10000
        gap,_ = pool(g.gap_pp,V,w)
        close(tag+'observed',A,[r.observed_pp,r.observed_lo,r.observed_hi])
        close(tag+'predicted',w@g.expected_pp,r.expected_pp)
        close(tag+'gap',gap,[r.gap_pp,r.gap_lo,r.gap_hi])
        if r.k==1:
            close(tag+'residual',g.gap_pp,one.gap_pp)
            close(tag+'predicted cells',g.expected_pp,one.expected_pp)
            close(tag+'residual SE',np.sqrt(np.diag(V)),one.gap_se_pp)
        if r.type=='implied':
            # Independent local interpolation and a numerical derivative of
            # the saved pooled estimating equation on five adjacent grid points.
            a = grid.loc[grid.row==r.row]
            f = np.polynomial.Polynomial.fit(a.k,a.pooled_gap_pp,4)
            nearby = [z.real for z in f.roots() if abs(z.imag)<1e-9 and a.k.min()<z.real<a.k.max()]
            require(len(nearby)==1,tag+'local root')
            root = nearby[0]
            slope = -f.deriv()(root)
            close(tag+'local derivative',slope,w@g.derivative_pp,1e-7)
            close(tag+'root residual',gap[0],0)
            half = (gap[2]-gap[1])/2/slope
            close(tag+'implied multiplier',[root,root-half,root+half],[r.k,r.k_lo,r.k_hi])
            if r.row=='capacity':
                print('PASS implied multiplier and 95% limits',np.round([root,root-half,root+half],7))
    print('PASS all 35 scenario summaries for Supplementary Table 6 including fixed scenarios and seven implied multipliers')


def subgroups():
    base = 'evidence/Subgroups/Results/'
    c = table(base+'all_cells')
    m = matrix(base+'covariance')['V']
    close('subgroup diagonal',np.diag(m),c.se_recomputed**2)
    for r in table(base+'primary').itertuples():
        p = c[(c.kind==r.kind) & c.matched]
        a,b = [p[p.subgroup==lab].sort_values(['cohort','marker','shock'])
               for lab in [r.groupA,r.groupB]]
        cols = ['cohort','marker','shock']
        require(len(a)==r.matched and np.array_equal(a[cols],b[cols]),'Subgroup pairs')
        A,B = a.id.to_numpy(),b.id.to_numpy()
        V = m[np.ix_(A,A)]+m[np.ix_(B,B)]-m[np.ix_(A,B)]-m[np.ix_(B,A)]
        pooled,w = pool(a.log_ROR.to_numpy()-b.log_ROR.to_numpy(),V)
        close(r.groupA+' '+r.kind,np.exp(pooled),[r.ratio,r.lo,r.hi])
        close('group estimates',np.exp([w@a.log_ROR,w@b.log_ROR]),[r.ROR_A,r.ROR_B])
    print('PASS four matched comparisons by sex and age, including cross-group covariance')


def followup():
    base = 'evidence_inputs/reference/Timing/'
    v = table(base+'cells')
    S = matrix(base+'covariance')
    ref = table(base+'pools')
    coverage = table(base+'coverage')
    close('visit three coverage',coverage.query("design=='D' and category=='physical'")[
        ['n','persons','n_outcome']].sum(),TARGETS['visit_three'])
    count = 0
    for r in ref.itertuples():
        if r.restriction!='available' or r.scope not in ['all','test','without_SHARE']:
            continue
        g = v[(v.design==r.design) & (v.category==r.category)]
        if r.scope=='test':
            g = g[~g.cohort.isin(['HRS','CHARLS'])]
        if r.scope=='without_SHARE':
            g = g[g.cohort!='SHARE']
        close('third-visit cells',len(g),r.cells)
        w = None
        for nm,col,out in [('log','log_ROR','ROR'),('obs','obs_pp','obs_pp'),
                           ('exp','exp_pp','exp_pp'),('gap','gap_pp','gap_pp')]:
            V = S[nm][np.ix_(g.index,g.index)] * (1 if nm=='log' else 10000)
            z,wt = pool(g[col],V,w,z=1.96)
            if nm=='obs':
                w = wt
            if nm=='log':
                z = np.exp(z)
            close('third visit '+col,z,bounds(pd.Series(r._asdict()),out,('_L','_U')))
        count += 1
    close('Three-visit summaries',count,18)
    g = v[(v.design=='D') & (v.category=='physical') & (v.max_abs_coef<=15)]
    close('coefficients screen',len(g),TARGETS['screened_combinations'])
    mask = np.ix_(g.index,g.index)
    w = variance_weights(g.obs_pp.to_numpy(),10000*S['obs'][mask])[0]
    q,_ = pool(g.gap_pp,10000*S['gap'][mask],w,z=1.96)
    close('screened estimate',q,TARGETS['screened'],.005)
    print('PASS three-visit analysis, all 18 three-visit comparisons for Supplementary Table 13 and coefficient screen')


def held_out():
    a = table('evidence/Models/masked_cells')
    a = a[(a.ridge==0) & a.standard & ((a.cohort!='SHARE') | (a['mode']=='country'))]
    for r in table('evidence/Models/masked_summary').query('ridge==0').itertuples():
        v = a[a.k==r.k]
        require((v.min_train_arm_count>=5).all() and (v.n_test>=100).all(), 'Holdout support')
        close('holdout',[len(v), (v.observed_percent-v.predicted_percent).median(),
              (v.lo_pp>0).sum(),(v.hi_pp<0).sum()],[r.eligible,r.median,r.above,r.below])
    b = table('evidence/Calibration/group_errors')
    close('calibration outcomes',100*b.cases/b.n,b.observed)
    close('calibration sign',b.predicted-b.observed,b.error)
    print('PASS withheld groups and transfer calibration errors')



def scale_checks():
    cells = table('tables/interaction_cells')
    markers = ['low_grip','slow_gait','chair_slow','semi_fail']
    events = ['S_hosp','S_newdx','S_stroke','S_cancer','S_hipfx','S_fallinj']
    s = cells[cells.capacity_measure.isin(markers) & cells.event.isin(events)
              & (cells.outcome=='adl_next')]
    close('four measures',len(s),68)
    clog,_ = pool(s.cloglog_interaction_coef,
                  np.diag(s.cloglog_interaction_se.to_numpy()**2),z=1.96)
    r = item(table('tables/pooled_estimates'),analysis='link function, capacity measures',
             group='cloglog')
    close('complementary log-log coefficient',clog[0],r.pooled_coefficient)
    close('cloglog exponential',np.exp(clog),[r.pooled_exp,r.ci_low,r.ci_high])
    h = table('tables/shield_cells')
    h = h[h.capacity_measure.isin(markers)]
    close('event coefficients',len(h),68)
    r = item(table('tables/shield_quantification'),set='capacity')
    for link in ['probit','logit']:
        # Separate univariate pools. The displayed interval treats the
        # pooled coefficient of the event in the reference group as fixed.
        event = 'event_coef_high_capacity_'+link
        inter = link+'_interaction'
        main,_ = pool(h[event],np.diag(h[event+'_se'].to_numpy()**2),z=1.96)
        product,_ = pool(s[inter+'_coef'],np.diag(s[inter+'_se'].to_numpy()**2),z=1.96)
        ratio = 1+product/main[0]
        close(link+' coefficient ratio',ratio,
              bounds(r,'R_'+link+'_from_pooled_coefficients',('_ci_low','_ci_high')))
    print('PASS complementary log-log exponential and pooled probit and logit coefficient ratios')


def auxiliary():
    a = table('tables/transfer_scores')
    close('Brier differences',a.brier1-a.brier0,a.delta)
    f = table('evidence/Selection/proxy_flow').set_index('metric')
    close('HRS linkage',f.source,f.archive)
    close('HRS unavailable admissions',
          f.loc[f.index.str.startswith('unknown_due_to_'),'source'].sum(),
          f.loc['deaths','source']-f.loc['known_proxy','source'])
    b = table('evidence/Selection/proxy_fits')
    close('proxy ROR',np.exp(b.log),b.ROR)
    close('proxy residual',b.observed_pp-b.expected_pp,b.gap_pp)
    e = table('evidence/SourceQC/sensitivity_denominators')
    close('four common activities',e.loc[e.cohort!='KLoSA',[
          'complete_items','original_pos_common_rows','common_pos']].sum(),TARGETS['four_activities'])
    print('PASS Brier differences, HRS linkage and four-activity denominators')



def common_activities():
    prefix = 'evidence/SourceQC/'
    data = table(prefix+'sensitivity_cells')
    totals = table(prefix+'sensitivity_pooled')
    paired = None
    for scenario in ['complete_original','four_items']:
        a = data[data.scenario==scenario].reset_index(drop=True)
        r = item(totals,scenario=scenario,group='all')
        require(len(a)==64 and a.cohort.nunique()==5 and a.converged.all(),scenario+' fits')
        design = a[['cohort','marker','event','n','persons','events','both']]
        if paired is not None:
            require(paired.equals(design), 'common activities matched set')
        paired = design
        mats = matrix(prefix+scenario+'_cov')
        w = None
        for k,out in [('log','ROR'),('obs','obs_pp'),('exp','exp_pp'),('gap','gap_pp')]:
            S = mats[k]*(1 if k=='log' else 10000)
            close(scenario+' diagonal '+k, np.diag(S),a[k+'_se'+('' if k=='log' else '_pp')]**2)
            q,wt = pool(a['log_ROR' if k=='log' else out],S,w,z=1.96)
            if k=='obs':
                w = wt
            if k=='log':
                q = np.exp(q)
            close(scenario+' '+k,q,bounds(r,out,('_L','_U')))
        close(scenario+' residual',a.gap_pp,a.obs_pp-a.exp_pp)
        print('PASS',scenario,'ROR and 95% limits',np.round(bounds(r,'ROR',('_L','_U')),6))


def design_checks():
    b = table('evidence/SourceQC/deaths_by_wave')
    for r in b.itertuples():
        require(r.followup==(4 if r.cohort=='SHARE' and r.baseline==2 else r.baseline+1),
                'Incorrect scheduled visit')
        close('follow-up decomposition',r.eligible,
              r.eligible_death_corrected+r.eligible_adl+r.eligible_without_adl_or_identified_death)
    f = table('evidence/SourceQC/table1_flow_S4')
    h = table('tables/cohort_characteristics')
    new = item(f,scenario='death_corrected',cohort='SHARE')
    old = item(f,scenario='published_code',cohort='SHARE')
    close('SHARE corrections',[new.death-old.death,new.participants-old.participants,new.observed-old.observed,
          new.unknown,item(b,cohort='SHARE',baseline=7).eligible_without_adl_or_identified_death],
          TARGETS['share_followup'])
    for a in h.itertuples():
        c = item(f,cohort=a.cohort,scenario='death_corrected')
        close('descriptive sample '+a.cohort,
              [a.person_waves,a.persons,a.age_mean,a.age_sd,a.female_n,a.grip_mean_kg_women,
               a.grip_mean_kg_men,a.low_grip_cutoff_kg_women,a.low_grip_cutoff_kg_men,
               a.adl_next_n,a.adl_next_known_n,a.died_next_n,a.conditions_mean,a.conditions_sd],
              [c.person_waves,c.participants,c.age_mean,c.age_SD,c.women,c.grip1_mean,
               c.grip0_mean,c.grip1_cutpoint,c.grip0_cutpoint,c.adl,c.observed,c.death,c.conde_mean,c.conde_SD])
        for k in ['slow_gait','semi_fail','chair_slow','frail_fi']:
            col = k if k!='frail_fi' else 'frail'
            if pd.notna(getattr(a,col+'_n')):
                close('measured '+k,[getattr(a,col+'_n'),getattr(a,k+'_measured_n')],
                      [getattr(c,k+'_sum'),getattr(c,k+'_known')])
    k = table('addendum/Events/composite_missingness')
    q = table('addendum/Events/risk_sets_by_condition')
    v = table('addendum/Events/event_rates_by_cohort')
    for a in k.itertuples():
        r = item(v,cohort=a.cohort,event='S_newdx')
        close('composite risk set',[a.composite_known,a.composite_events],[r.n_known_with_followup,r.n_events])
        if a.cohort=='HRS':
            continue
        close('completeness',a.all_followup_conditions_known+a.some_followup_missing,a.composite_known)
        row = q[(q.cohort==a.cohort)&(q.condition=='stroke')]
        close('cross-wave composite',row[['n_composite_known','n_composite_events']].sum(),
              [a.composite_known,a.composite_events])
    r = q[(q.cohort=='SHARE') & (q.note=='wave 2->4')].set_index('condition')
    close('SHARE 2 to 4',r.loc[['hearte','stroke','cancre','lunge'],'n_new'],TARGETS['share_incidence'])
    close('SHARE completeness',item(k,cohort='SHARE').some_followup_missing,TARGETS['share_incomplete'])
    print('PASS scheduled visits, descriptive sample and event completeness')


def clinical_models():
    c = json.loads(RESULTS['json/competitive_analyses.json'])['clinical']
    r = table('tables/risk_contrasts')
    for name,g in c.items():
        p10,p90 = [str(round(g['grid'][i],3)) for i in [0,4]]
        close(name+' AUC gain',g['auc_grip']-g['auc_base'],
              TARGETS['auc_differences'][name])
        if name=='MHAS':
            close('MHAS smaller sample',g['n'],TARGETS['mhas_n'])
            continue
        s = r[r.cohort==name].set_index('contrast')
        close(name+' mean contrasts',s.estimate-1.96*s.se,s.ci_low)
        close(name+' upper limits',s.estimate+1.96*s.se,s.ci_high)
        x,y = [100*np.array([g[k][p10],g[k][p90]]) for k in ('risk_no_event','risk_event')]
        for k,v in [('risk_no_admission',x),('risk_admission',y),('increment',y-x)]:
            close(name+' '+k,s.loc[[k+'_P10',k+'_P90'],'estimate'],v)
        diff = np.array([1,-1])
        close(name+' absolute gaps',s.loc[['gap_no_admission','gap_admission','difference_in_increments'],'estimate'],
              [x@diff,y@diff,(y-x)@diff])
    print('PASS grip percentiles, absolute gaps and AUC changes')


def analytical_cells():
    a = table('tables/interaction_cells')
    a = a[a.outcome=='adl_next'].rename(columns={'capacity_measure':'marker'})
    c = table('evidence/Models/original_cells')
    u = c.merge(a, on=['cohort','event','marker'],validate='one_to_one')
    close('linked cells',len(u),89)
    close('events at low capacity',u.n_low_capacity_with_event,u.crude_n_M1S1)
    close('event totals',u.n_event,u.crude_n_M1S1+u.crude_n_M0S1)
    close('low capacity totals',u.n_low_capacity,u.crude_n_M1S1+u.crude_n_M1S0)
    close('joint totals',u.n_person_waves,u.n_low_capacity+u.crude_n_M0S1+u.crude_n_M0S0)
    require((u[['n_event','n_low_capacity','n_outcome']]>=30).all().all()
            and (u.n_low_capacity_with_event>=15).all(),'Cell support')
    close('log ratio by cell',u['log'],np.log(u.ratio_of_odds_ratios))
    close('cell observed',u.obs,u.AI_observed)
    close('cell predicted',u.exp,u.AI_predicted_distance)
    # Compare standardised no-event risks with the turning point of the
    # illustrative constant-odds-ratio curve. This is a cell-level check,
    # not an assertion about individual covariate profiles.
    peak = 1/(1+np.sqrt(u.event_OR_main_effects_model))
    require((u.event_OR_main_effects_model>1).all() and
            (u.exp10<peak).all() and (u.exp00<peak).all(),
            'Cell-average no-event risks relative to the illustrative turning points')
    k = c[(c.cohort=='KLoSA') & (c.marker!='frail_fi')]
    S = matrix('evidence/Models/original_cov')['log'][np.ix_(k.index,k.index)]
    r = item(table('evidence/SourceQC/sensitivity_pooled'),scenario='original',group='KLoSA')
    for v,ends in [(S,('_L','_U')),(np.diag(np.diag(S)),('_L_ind','_U_ind'))]:
        z,_ = pool(k['log'],v,z=1.96)
        close('KLoSA limits',np.exp(z),bounds(r,'ROR',ends))
    for outcome,scale in [('grip','kg'),('gait','ms')]:
        c = table('tables/'+outcome+'_change_cells')
        q = table('tables/'+outcome+'_change_pooled')
        if outcome=='gait':
            q = q[q.quantity=='interaction']
        for r in q.itertuples():
            p = c[c.modifier==r.modifier]
            z,_ = pool(p['interaction_'+scale],np.diag(p.interaction_se**2),z=1.96)
            close(outcome+' change',z,[getattr(r,scale),r.lo,r.hi])
    print('PASS 89 model cells, KLoSA limits and pooled performance changes')


def index_counts():
    counts = table('tables/frailty_descriptive_counts')
    rates = table('tables/frailty_exposure_baseline_risk').set_index('cohort')
    variants = table('tables/review_S20_frailty_index_items')
    variants = variants[variants.column=='Prevalence (%)'].set_index('row')
    rates_by_key = {}
    for cohort, r in rates.iterrows():
        rates_by_key[cohort, 'frailty prevalence', 'all'] = r.share_frail
        for group in ('frail', 'nonfrail'):
            if cohort!='ELSA':
                rates_by_key[cohort, 'hospital admission', group] = r['hosp_rate_'+group]
            rates_by_key[cohort, 'stroke', group] = r['stroke_rate_'+group]
            rates_by_key[cohort, 'new ADL difficulty', group] = r['adl_base_risk_'+group+'_noshock']
    for label, r in variants.iterrows():
        rates_by_key['HRS', 'variant prevalence', label] = r.estimate/100
    keys = list(zip(counts.cohort,counts.measure,counts.group))
    require(len(keys)==len(set(keys))==37 and set(keys)==set(rates_by_key), 'Index count keys')
    require(((counts.numerator>=0)&(counts.denominator>0)&
             (counts.numerator<=counts.denominator)).all(), 'Index counts')
    source = json.loads(RESULTS['json/appendix_counts.json'])
    for row in counts.itertuples():
        cohort = row.cohort
        family = source['S8_frailty'][cohort]
        if row.measure == 'variant prevalence':
            pair = source['S8_HRS_index_variants'][row.group]
        elif row.measure == 'frailty prevalence':
            pair = family['prevalence']
        else:
            key = {'stroke':'S_stroke', 'hospital admission':'S_hosp',
                   'new ADL difficulty':'ADL_without_'+rates.loc[cohort, 'reference_event_for_baseline_risk']}[row.measure]
            pair = family[key][row.group]
        require((row.numerator,row.denominator)==(pair['n'],pair['N']), 'Reconstructed n and N')
    proportions = counts.numerator/counts.denominator
    close('37 index rates',proportions,[rates_by_key[key] for key in keys],1e-12)
    close('37 index percentages',counts.percent,(100*proportions).round(1))
    print('PASS 37 index count pairs against unrounded rates and displayed percentages')


def composition():
    c = table('evidence/Deficits/cohorts')
    p = table('evidence/Deficits/pools')
    # Two-sided 95% Student critical values for 1, 2 and 3 degrees of freedom.
    z = {2:12.706204736432095,3:4.302652729696142,4:3.182446305284263}
    for r in p.itertuples():
        x = c[(c.method==r.method)&(c.metric==r.marker)]
        if r.group=='test':
            x = x[x.cohort.isin(['SHARE','ELSA'])]
        elif r.group=='outside_HRS':
            x = x[x.cohort!='HRS']
        mu = x.log.mean()
        se = np.sqrt(np.sum(x.se**2))/len(x)
        delta = z[len(x)]*max(se,x.log.std(ddof=1)/np.sqrt(len(x)))
        close('index composition',np.exp([mu,mu-1.96*se,mu+1.96*se,mu-delta,mu+delta]),
              [r.estimate,r.low,r.high,r.t_low,r.t_high])
    print('PASS equal-cohort deficit-index comparisons and alternative intervals')


if __name__=='__main__':
    integrity()
    population()
    main_models()
    scenarios()
    subgroups()
    followup()
    held_out()
    scale_checks()
    auxiliary()
    common_activities()
    design_checks()
    clinical_models()
    analytical_cells()
    composition()
    index_counts()
    print(f'RESULT: ALL PASS ({CHECKS} numerical checks using aggregate data)')
