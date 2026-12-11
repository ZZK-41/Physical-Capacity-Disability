"""Step 1. Column extracts (no recoding) from the HRS and CHARLS source files.

Inputs : Gateway Harmonized HRS (version D), RAND HRS Longitudinal File 2020 (v2), Harmonized CHARLS (version D).
Outputs: cache/hhrs_pm.pkl, cache/rand_core.pkl, cache/hcharls.pkl (individual level; keep local, do not share).
Peak memory is about 3 GB while the RAND file is read.
"""
import re
import pyreadstat
from settings import CACHE, raw

HRS_PM_STEMS = ['semicomp', 'semidone', 'semitan', 'semitanc', 'fullcomp', 'fulldone', 'fulltan', 'fulltanc', 'sbscomp', 'sbsdone',
                'sbstan', 'sbstanc', 'balance', 'balsft', 'balref', 'baltryu', 'balequp', 'balothr', 'balflr', 'balcompl', 'wspeed',
                'wspeed1', 'wspeed2', 'walkcomp', 'walkaid', 'walksft', 'walkref', 'walktryu', 'gripsum', 'gripcomp', 'gripsft', 'puff',
                'puffcomp', 'fall', 'fallinj', 'fallnum', 'hipe', 'mobilsev', 'adlfive', 'iadlfour', 'mheight', 'mweight', 'mbmi',
                'scproxy', 'walkcompl', 'gripeff', 'grippos']
RAND_STEMS = ['iwstat', 'iwend', 'iwendy', 'iwendm', 'agey_b', 'proxy', 'hosp', 'hspnit', 'hearte', 'stroke', 'cancre', 'lunge', 'diabe',
              'hibpe', 'arthre', 'psyche', 'conde', 'adl5a', 'adla', 'iadl5a', 'iadla', 'mobila', 'lgmusa', 'walkr', 'walkra', 'shlt',
              'cesd', 'cogtot', 'bmi', 'pmbmi', 'smoken', 'vgactx', 'mdactx', 'nrshom', 'wtresp', 'walk1a', 'doctor', 'nhmliv', 'dresa',
              'batha', 'beda', 'eata', 'toilta', 'dressa', 'mapa', 'phonea', 'moneya', 'medsa', 'shopa', 'mealsa', 'walksa', 'joga',
              'climsa', 'clim1a', 'chaira', 'stoopa', 'lifta', 'dimea', 'armsa', 'pusha']
RAND_FIXED = ['hhidpn', 'raddate', 'radyear', 'radmonth', 'ragender', 'raracem', 'rahispan', 'raedyrs', 'raeduc', 'rabyear', 'rabmonth',
              'hacohort', 'raestrat', 'raehsamp']
CHARLS_STEMS = ['semidone', 'semitan', 'semitanc', 'fulldone', 'fulltan', 'fulltanc', 'sbsdone', 'wspeed', 'chr5sec', 'chr5comp', 'chr5sft',
                'chr5bmv', 'gripsum', 'puff', 'hosp1y', 'adlab_c', 'adla_c', 'iadla', 'iadlza', 'mobilsev', 'iwstat', 'agey', 'hearte',
                'stroke', 'cancre', 'lunge', 'diabe', 'hibpe', 'arthre', 'cesd10', 'tr20', 'mbmi', 'wtrespbioa', 'proxy', 'smoken',
                'vgact_c', 'shlt', 'balance', 'walkaid', 'lgmusa', 'hrtatte']
CHARLS_FIXED = ['ID', 'householdID', 'ragender', 'raeduc_c', 'radyear', 'radmonth', 'h1rural']
SOURCE = {'hhrs_pm': 'hrs_gateway', 'rand_core': 'hrs_rand', 'hcharls': 'charls_gateway'}


def cols_of(key):
    _, meta = pyreadstat.read_dta(str(raw(key)), metadataonly=True)
    return meta.column_names


def extract(name, use):
    df, _ = pyreadstat.read_dta(str(raw(SOURCE[name])), usecols=use, user_missing=True, apply_value_formats=False)
    df.to_pickle(CACHE / f'{name}.pkl')
    print(name, df.shape, flush=True)


def main():
    c = cols_of('hrs_gateway')
    extract('hhrs_pm', ['hhidpn'] + [x for x in c if any(re.fullmatch(r'r\d+' + s, x) for s in HRS_PM_STEMS)]
            + [x for x in c if re.fullmatch(r'inw\d+pm', x)])
    c = set(cols_of('hrs_rand'))
    use = [x for x in RAND_FIXED if x in c] + [f'r{w}{s}' for w in range(6, 16) for s in RAND_STEMS if f'r{w}{s}' in c]
    extract('rand_core', use)
    c = set(cols_of('charls_gateway'))
    use = [x for x in CHARLS_FIXED if x in c] + [f'r{w}{s}' for w in range(1, 6) for s in CHARLS_STEMS if f'r{w}{s}' in c]
    extract('hcharls', use)


if __name__ == '__main__':
    main()
