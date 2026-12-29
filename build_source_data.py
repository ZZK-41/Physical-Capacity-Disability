"""Regenerate data for the Source Data workbook without fitting models.

Python 3.10+ standard library. From this script's folder run
python3 -B build_source_data.py rebuilt --supplement /path/to/Supplementary_Information.docx
The new folder contains UTF-8 CSV files for every sheet plus an exact JSON
export for software that distinguishes numerical and text fields.
--research accepts the Research_Data directory or Research_Data.zip.
Figure sheets use archived display values. Tables 1 and 2 use aggregate
estimates and supplementary sheets use the bookmarked Word tables.
The companion .mjs file optionally renders these data as an Excel workbook.
"""
from pathlib import Path
import argparse
import csv
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile


BASE = Path(__file__).resolve().parent
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
SI_SHEETS = ['Supplementary Table ' + str(n) for n in range(1, 17)]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("out", type=Path)
_RES = next((q for q in (BASE.parent / "Research_Data", BASE.parent / "Research_Data.zip",
                         BASE / "Research_Data.zip") if q.exists()), BASE.parent / "Research_Data.zip")
ap.add_argument("--research", type=Path, default=_RES)
ap.add_argument("--supplement", type=Path, default=BASE.parent / "Supplementary_Information.docx")
args = ap.parse_args()


def read_data(filename):
    if args.research.is_dir():
        return (args.research / filename).read_bytes()
    with zipfile.ZipFile(args.research) as z:
        matches = [n for n in z.namelist() if n.endswith('/' + filename) or n == filename]
        if len(matches) != 1:
            raise ValueError(f'Expected one copy of {filename}')
        return z.read(matches[0])


def read_table(name):
    data = read_data('evidence/' + name + '.csv')
    return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))


def figure_sheets():
    # Display rows only. No drawing environment or participant records are needed.
    data = json.loads(read_data('figure_inputs/source_rows.json'))
    sizes = [(11, 3), (5, 10), (14, 9), (100, 18), (21, 15), (13, 13), (25, 11)]
    sheets = ['Guide'] + [f'Figure {i}' for i in range(1, 7)]
    for name, (rows, columns) in zip(sheets, sizes):
        if len(data[name]) != rows or any(len(row) != columns for row in data[name]):
            raise ValueError(f'Incomplete display data for {name}')
    return {name: data[name] for name in sheets}


def numeric(s):
    if s is None or s == '':
        return None
    x = float(s)
    return int(x) if x.is_integer() else x


def table1():
    tbl = [['Cohort', 'Measure', 'Count', 'Denominator', 'Percentage', 'Mean', 'SD',
            'Threshold (kg)', 'Study years', 'Baseline waves, n']]
    selected = {d['cohort']: d for d in read_table('SourceQC/table1_flow_S4')
                if d['scenario'] == 'death_corrected'}
    # Study years and baseline wave counts are the main analysis windows in Table 1.
    windows = [('HRS', '2006–2020', 7), ('CHARLS', '2011–2018', 3),
               ('ELSA', '2004–2019', 4), ('SHARE', '2004–2020', 6),
               ('KLoSA', '2006–2020', 7), ('MHAS', '2012–2015', 1)]
    for co, years, waves in windows:
        def num(field):
            return numeric(selected[co].get(field))
        assert num('observed') + num('death') == num('person_waves')
        assert num('person_waves') + num('unknown') == num('baseline')
        for label, field in [('Included person-waves', 'person_waves'), ('Participants', 'participants'),
                             ('Intervals with follow-up ADL', 'observed')]:
            tbl.append([co, label, num(field), None, None, None, None, None, years, waves])
        for label, field in [('Age (years)', 'age'), ('Grip strength, women (kg)', 'grip1'),
                             ('Grip strength, men (kg)', 'grip0'), ('Chronic conditions', 'conde'),
                             ('Frailty index', 'fi')]:
            tbl.append([co, label, None, num(field + '_known'), None, num(field + '_mean'),
                        num(field + '_SD'), num(field + '_cutpoint'), None, None])
        for label, field in [('Women', 'women'), ('Slow gait', 'slow_gait'),
                             ('Failed semi-tandem stand', 'semi_fail'), ('Slow chair rise', 'chair_slow'),
                             ('Frail', 'frail_fi'), ('Hospital admission', 'S_hosp'),
                             ('New major disease', 'S_newdx'), ('Stroke', 'S_stroke'),
                             ('Cancer', 'S_cancer'), ('Hip fracture', 'S_hipfx'),
                             ('Injurious fall', 'S_fallinj'), ('New ADL difficulty', 'adl'),
                             ('Recorded death', 'death')]:
            if field in ('women', 'death', 'adl'):
                n, d = num(field), num('observed' if field == 'adl' else 'person_waves')
            else:
                n, d = num(field + '_sum'), num(field + '_known')
            if d:
                assert n is not None and 0 <= n <= d, (co, field, n, d)
            tbl.append([co, label, n if d else None, d or None, 100*n/d if d else None,
                        None, None, None, None, None])
    for k in ('person_waves', 'participants', 'observed', 'observed_persons', 'death', 'adl'):
        assert sum(numeric(selected[co][k]) for co, _, _ in windows) == numeric(selected["ALL"][k]), k
    return tbl


def table2():
    tbl = [['Group', 'Cells', 'Cohorts', 'Ratio of odds ratios', 'Ratio lower', 'Ratio upper',
            'Observed (pp)', 'Observed lower', 'Observed upper', 'Predicted (pp)',
            'Residual (pp)', 'Residual lower', 'Residual upper']]
    selected = {d['group']: d for d in read_table('Models/pools')
                if d['mode'] == 'original' and d['method'] == 'DL'}
    for key, label in [('six cohorts', 'All six cohorts'), ('HRS and CHARLS', 'HRS and CHARLS'),
                       ('four other cohorts', 'Four test cohorts'),
                       ('four other cohorts without SHARE', 'Test cohorts excluding SHARE'),
                       ('six cohorts without SHARE', 'All excluding SHARE'),
                       ('omit S_newdx', 'Excluding composite disease'), ('omit S_hosp', 'Excluding admission'),
                       ('omit S_newdx+S_hosp', 'Excluding both')]:
        data = selected[key]
        row = [numeric(data[k]) for k in 'k cohorts log log_lo log_hi obs obs_lo obs_hi exp diff diff_lo diff_hi'.split()]
        assert abs(row[5] - row[8] - row[9]) < 1e-8
        tbl.append([label] + row)
    return tbl


def wordtext(node):
    return ''.join((t.text or '') if t.tag == W+'t' else '\n' if t.tag == W+'br' else ' '
                   for t in node.iter() if t.tag in (W+'t',W+'br',W+'tab'))


def supplement():
    with zipfile.ZipFile(args.supplement) as z:
        root = ET.fromstring(z.read('word/document.xml'))
    out, titles = {}, {}
    last = sheet = ''
    for child in root.find(W+'body'):
        if child.tag == W+'p':
            t = wordtext(child).strip()
            if t:
                last = t
            for mark in child.iter(W+'bookmarkStart'):
                name = mark.get(W+'name', '')
                if re.fullmatch(r'SupTable\d+', name):
                    sheet = 'Supplementary Table ' + name[8:]
                    assert sheet in SI_SHEETS and sheet not in out, name
                    out[sheet] = []
                    assert re.match(re.escape(sheet) + r'(?!\d)', t), (name, t)
                    titles[sheet] = t[len(sheet):].lstrip(' .:|\t–')
                    last = ''
                elif name.startswith('SupSec'):
                    sheet = last = ''
        elif child.tag == W+'tbl':
            assert sheet, last
            cells = []
            for tr in child.findall(W+'tr'):
                row = []
                for tc in tr.findall(W+'tc'):
                    value = '\n'.join(wordtext(p) for p in tc.findall(W+'p'))
                    if sheet == 'Supplementary Table 1':
                        value = ' '.join(value.split())
                    span = tc.find(W+'tcPr/'+W+'gridSpan')
                    copies = int(span.get(W+'val')) if span is not None else 1
                    row.extend([value or None]*copies)
                if len(tr.findall(W+'tc')) == 1:
                    row = [row[0]] + [None]*(len(row)-1)
                cells.append(row)
            assert len(cells) > 1 and len({len(r) for r in cells}) == 1, sheet
            if sheet == 'Supplementary Table 6' and cells[0][0] is None:
                # Flatten the two-tier header while keeping all original labels.
                cells = [['\n'.join(x for x in pair if x) for pair in zip(*cells[:2])]] + cells[2:]
            if sheet == 'Supplementary Table 8':
                # Allow the spreadsheet to wrap the CI labels at its own column widths.
                cells[0] = [' '.join(label.splitlines()) for label in cells[0]]
            assert all(cells[0]), (sheet, cells[0])
            title = last if len(last) < 180 and not last.startswith('Supplementary Table ') else ''
            out[sheet].append({'caption': title, 'rows': cells})
            last = ''
    assert list(out) == SI_SHEETS and all(out.values()), list(out)
    # Check each table's panel count against the Supplementary Information.
    assert [len(parts) for parts in out.values()] == [1]*7 + [3, 2, 3, 2, 2, 2, 2, 3, 1]
    # Check the 7 measures by 6 events by 6 cohorts matrix against the numerical estimates.
    from build_supplementary_data import extract, COHORTS
    matrix = out['Supplementary Table 7'][0]['rows']
    assert len(matrix) == 50 and matrix[0] == ['Event', *COHORTS]
    estimates = {(m, e, c): f'{v:.2f} ({lo:.2f}–{hi:.2f})'
                 for m, e, c, n, joint, cases, v, lo, hi, *_ in extract(args.research)}
    for start in range(1, 50, 7):
        label = matrix[start][0]
        for event, *values in matrix[start+1:start+7]:
            for cohort, value in zip(COHORTS, values):
                key = label, event, cohort
                expected = estimates.pop(key, '—')
                assert value == expected, key
    assert not estimates
    return out, titles


figures = figure_sheets()
guide = figures['Guide']
guide.extend([
    ['Table 1', 'Person-waves are observation intervals. The event denominators are eligible intervals with known event status among survivors. SD means standard deviation. Empty cells indicate unavailable or inapplicable values.', 'Research_Data/evidence/SourceQC/table1_flow_S4.csv. Study years and baseline waves are given in the Table 1 sheet.'],
    ['Table 2', 'Ratio limits and absolute contrast limits are 95% confidence limits. The residual is observed minus predicted using unrounded estimates and common weights. Intervals account for shared participants.', 'Research_Data/evidence/Models/pools.csv.'],
    ['Supplementary tables', 'Values are stored as text at the precision shown in the Supplementary Information. See the table notes there for definitions and Research_Data.zip for unrounded estimates where available.', 'Supplementary Information, Tables 1–16.']
])
figures['Table 1'], figures['Table 2'] = table1(), table2()
out = {k: [{'caption': '', 'rows': data}] for k, data in figures.items()}
si, titles = supplement()
for n, k in enumerate(SI_SHEETS, 1):
    note = 'Supplementary Information, Table ' + str(n)
    if n == 7:
        note += '. See Supplementary Data 1 for counts, estimates and absolute contrasts.'
    guide.append([k, titles[k], note])
    out[k] = si[k]
assert len(out) == 25
args.out.mkdir(parents=True, exist_ok=False)
for sheet, blocks in out.items():
    with (args.out / (sheet+'.csv')).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        for i, block in enumerate(blocks):
            if i:
                w.writerow([])
            if block['caption']:
                w.writerow([block['caption']])
            w.writerows(block['rows'])
(args.out/'sheets.json').write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding='utf-8')
print(f'Exported {len(out)} sheets, including {len(si)} supplementary tables '
      f'({sum(map(len, si.values()))} blocks).')
