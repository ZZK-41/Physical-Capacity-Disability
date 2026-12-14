"""Check the aggregate identities behind appendix table S15. No dependency on provider data or config.
Usage: python src/check_revision.py ../Research_Data  (or ../Research_Data.zip)
Table S15A: standardised risks, risk increments and their standard errors against the archived table S14 results, and
the internal identities of gaps and differences. Table S15B: training, reserved and evaluation denominators against
the published cells, the paired Brier differences, and their split by admission status. No model is fitted and no individual-level quantity is
reconstructed.
"""
from pathlib import Path
import csv
import io
import json
import sys
import zipfile
from math import isclose


def check(path):
    arc = zipfile.ZipFile(path) if path.is_file() else None
    def read(name):
        if not arc:
            return (path/name).read_text(encoding='utf-8-sig')
        matches = [f for f in arc.namelist() if f==name or f.endswith('/'+name)]
        if len(matches)!=1:
            raise ValueError(name)
        return arc.read(matches[0]).decode('utf-8-sig')
    def table(name):
        return list(csv.DictReader(io.StringIO(read('tables/'+name+'.csv'))))
    def close(a,b):
        if not isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-8):
            raise ValueError((a,b))
    if not __debug__:
        raise RuntimeError('Run without optimisation (-O).')
    old = json.loads(read('json/competitive_analyses.json'))['clinical']
    risk = table('risk_contrasts')
    scores = table('transfer_scores')
    cells = {r['cohort']:r for r in table('interaction_cells')
             if r['event']=='S_hosp' and r['capacity_measure']=='low_grip' and r['outcome']=='adl_next'}
    assert [len(x) for x in (risk,scores)]==[27,6]
    C = ('HRS','CHARLS','SHARE')
    for c in C:
        q = old[c]
        r = {x['contrast']:x for x in risk if x['cohort']==c}
        for j,p in [(0,'P10'),(4,'P90')]:
            v = str(round(q['grid'][j],3))
            for name,key in [('no_admission','risk_no_event'),('admission','risk_event')]:
                close(r['risk_'+name+'_'+p]['estimate'],100*q[key][v])
            close(r['increment_'+p]['estimate'],100*q['ard'][v])
            close(r['increment_'+p]['se'],100*q['ard_se'][v])
        def val(k):return float(r[k]['estimate'])
        for status in ('no_admission','admission'):
            close(val('gap_'+status),val('risk_'+status+'_P10')-val('risk_'+status+'_P90'))
        close(val('gap_admission')-val('gap_no_admission'),val('difference_in_increments'))
        close(val('increment_P10')-val('increment_P90'),val('difference_in_increments'))
        for x in r.values():
            for sign,label in [(-1,'ci_low'),(1,'ci_high')]:
                close(x[label],float(x['estimate'])+sign*1.96*float(x['se']))
        for mode in ('direct','updated'):
            s, = [x for x in scores if x['target']==c and x['mode']==mode]
            assert set(s['sources'].split('+'))==set(C)-{c}
            for unit,original in [('people','n_persons'),('waves','n_person_waves')]:
                close(int(s['eval_'+unit])+int(s['reserved_'+unit]),cells[c][original])
                close(int(s['train_'+unit]),sum(int(cells[a][original]) for a in C if a!=c))
            close(float(s['brier1'])-float(s['brier0']),s['delta'])
            close((float(s['ci_low'])+float(s['ci_high']))/2,s['delta'])
        adm = [x for x in table('transfer_scores_by_admission') if x['target']==c]
        assert len(adm)==4
        for mode in ('direct','updated'):
            s, = [x for x in scores if x['target']==c and x['mode']==mode]
            parts = [x for x in adm if x['mode']==mode]
            assert sorted(x['subset'] for x in parts)==['admitted','not admitted']
            close(sum(int(x['eval_waves']) for x in parts),s['eval_waves'])
            close(sum(int(x['cases']) for x in parts),s['cases'])
            close(sum(int(x['eval_waves'])*float(x['delta']) for x in parts)/int(s['eval_waves']),s['delta'])
        print(c, 'PASS | risk contrasts (table S15A); denominators, score differences and admission subsets (table S15B)')
    if arc:arc.close()
    print('Only aggregate identities were checked. No models were fitted.')


if __name__=='__main__':
    check(Path(sys.argv[1]))
