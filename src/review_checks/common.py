"""Shared helpers for the review checks (step 15).

The checks address questions raised in the pre-submission review: temporal order (r02), people who could not
complete a physical test (r03), people without a gait-speed measurement (r04), the bound on amplification (r05),
severity of hospital admission (r06), change in grip strength (r07) and the frailty-index result (r08).

Everything is read from the same run of the pipeline: the cache (settings.CACHE), the aggregate results of s04-s14
(settings.RESULTS) and the outputs of earlier checks. No path is fixed in the code and no configuration file is
written. Outputs go to results/review/<check>.{txt,json} plus cell-level CSV files; s15 writes
results/review_checks.json. Only aggregate statistics are written.
"""
import contextlib
import json
import math
import platform
import sys
import time
import types
from pathlib import Path

sys.dont_write_bytecode = True
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import settings  # noqa: E402
import analysis_core as A  # noqa: E402

CACHE = settings.CACHE
RESULTS = settings.RESULTS            # identical to A.OUT
TABLES = RESULTS / 'tables'
REVIEW = RESULTS / 'review'
REVIEW.mkdir(parents=True, exist_ok=True)

CAP = list(A.CAPACITY)
EV = list(A.SHOCKS6)

_READ_PICKLE = pd.read_pickle         # the real function, captured before any check can wrap it

# Pipeline step that writes each input; used in the error message when an input is missing.
PRODUCERS = {
    'interaction_cells.csv': 's13_export_tables.py',
    'shield_cells.csv': 's13_export_tables.py',
    'grip_change_cells.csv': 's13_export_tables.py',
    'cell_dependence.csv': 's14_cell_dependence.py',
    'event_severity.json': 's07_event_severity.py',
    'robustness_capacity.json': 's05_robustness.py',
    'frailty_index_checks.json': 's06_frailty_index_checks.py',
    'main_interaction_cells.json': 's04_main_interaction_models.py',
}


# ---------------------------------------------------------------- log
class Log:
    """Prints and keeps every line, so that the .txt output equals what was shown on screen."""

    def __init__(self, name):
        self.name, self.lines, self.t0 = name, [], time.time()

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def section(self, title):
        self('')
        self(f'== {title}')

    def elapsed(self):
        return round(time.time() - self.t0, 1)

    def text(self):
        return '\n'.join(self.lines) + '\n'


# ---------------------------------------------------------------- inputs from the same run
def _need(path, producer):
    if not path.exists():
        raise SystemExit(f'Input not found: {path.name} (expected in {path.parent}). Run {producer} first, '
                         'with the same configuration file.')
    return path


def table(name):
    """Aggregate table written by s13/s14 to results/tables/."""
    return pd.read_csv(_need(TABLES / name, PRODUCERS.get(name, 'run_all.sh')))


def result_json(name):
    """Aggregate JSON written by a pipeline step to results/."""
    return json.loads(_need(RESULTS / name, PRODUCERS.get(name, 'run_all.sh')).read_text(encoding='utf-8'))


def review_table(name):
    """Output of an earlier review check (s15 runs the checks in order)."""
    return pd.read_csv(_need(REVIEW / name, 'the earlier review check (s15_review_checks.py runs them in order)'))


def cache_pickle(name):
    """Individual-level extract from the cache, read with the real pd.read_pickle."""
    return _READ_PICKLE(_need(CACHE / name, 's01_extract_hrs_charls.py / s02_build_hrs_panel.py'))


# ---------------------------------------------------------------- harmonised raw codes
def key(s):
    """Participant identifier as a string without a trailing '.0'."""
    return pd.Series(s).astype(str).str.replace(r'\.0$', '', regex=True).values


def norm(v):
    """Harmonised code as a stripped string ('n', 's', 'x', '0', ...)."""
    return pd.Series(v, dtype=object).astype(str).str.strip().str.replace(r'\.0$', '', regex=True).values


def indexed(name, id_col):
    """Cached wide file indexed by participant, first record kept for duplicated identifiers."""
    d = cache_pickle(name)
    d.index = key(d[id_col])
    return d[~d.index.duplicated()]


def raw_code(df, ids, waves, var):
    """Raw code of r<wave><var> for each (participant, wave); 'nan' where the column or the person is absent."""
    out = np.full(len(ids), 'nan', dtype=object)
    for w in np.unique(waves):
        col = f'r{int(w)}{var}'
        if col not in df.columns:
            continue
        sel = np.where(waves == w)[0]
        out[sel] = norm(df[col].reindex(ids[sel]).astype(object).values)
    return out


# ---------------------------------------------------------------- cells and pooling
def fit_cells(d, cohort, label, outcome='adl_next', markers=None, events=None, min_n=500, sink=None):
    """Interaction model (analysis_core.cell) for every marker x event with at least min_n non-missing values.
    Rows with a logit estimate are returned; if sink is a list, one flat record per cell is appended to it."""
    rows = []
    for m in (markers or CAP):
        if m not in d or d[m].notna().sum() < min_n:
            continue
        for s in (events or EV):
            if s not in d or d[s].notna().sum() < min_n:
                continue
            r = A.cell(d, cohort, outcome, m, s)
            if not (r and 'ratio' in r.get('logit', {})):
                continue
            rows.append(r)
            if sink is not None:
                lg = r['logit']
                sink.append({'analysis': label, 'cohort': cohort, 'marker': m, 'event': s, 'n': r['n'],
                             'n_marker': r['n_marker'], 'n_marker_event': r['n_marker_shock'],
                             'coef': lg['int_coef'], 'se': lg['int_se'],
                             'ratio': lg['ratio'], 'lo': lg['lo'], 'hi': lg['hi']})
    return rows


def pooled(b, se, lab):
    """DerSimonian-Laird pooling of log ratios (analysis_core.pool); None with fewer than two estimates."""
    if len(b) < 2:
        return None
    p = A.pool(b, se, lab)
    return {'k': p['k'], 'ratio': p['RE_exp'], 'lo': p['lo'], 'hi': p['hi'], 'I2': p['I2_pct'], 'tau2': p['tau2']}


def pool_rows(rows):
    return pooled([r['logit']['int_coef'] for r in rows], [r['logit']['int_se'] for r in rows],
                  [r['cohort'] for r in rows])


def fmt(p):
    if p is None:
        return 'not estimable'
    return f"{p['ratio']:.3f} ({p['lo']:.3f}-{p['hi']:.3f}); k={p['k']}, I2={p['I2']:.0f}%"


# ---------------------------------------------------------------- scoped replacements
@contextlib.contextmanager
def swap_attr(obj, **values):
    """Set attributes of obj inside the block only; the original values are restored even after an error."""
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


@contextlib.contextmanager
def wrapped_read_pickle(transform):
    """Inside the block, pd.read_pickle(path) returns transform(file_name, frame), or the frame itself when
    transform returns None. Used to build a sample with a different selection rule from the same loaders."""
    def _rp(path, *a, **k):
        x = _READ_PICKLE(path, *a, **k)
        out = transform(Path(str(path)).name, x)
        return x if out is None else out

    with swap_attr(pd, read_pickle=_rp):
        yield


_STUB = Path('/nonexistent/review_cache_only')


def _stub_read_dta(path, usecols=None, metadataonly=False, **k):
    # Empty frame with the requested key column; the metadata lists both identifier names so that the loaders
    # find their key. The items concerned are then missing for everyone.
    cols = list(usecols[:1]) if usecols else []
    frame = pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
    return frame, types.SimpleNamespace(column_names=['ID', 'hhidpn'])


class _PyreadstatProxy:
    """pyreadstat with read_dta redirected to the stub for files that are not available."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def read_dta(self, path, *a, **k):
        if str(path).startswith(str(_STUB)):
            return _stub_read_dta(path, *a, **k)
        return self._real.read_dta(path, *a, **k)


@contextlib.contextmanager
def raw_or_skip(log):
    """Run analysis_core loaders that read a few items directly from the harmonised source files.
    Files that exist are read as usual. A missing file (cache-only run) is not an error here: the items read from it
    (HRS joint replacement, CHARLS frailty-index items) are left missing, the file is named in the log, and the list
    of skipped files is returned. None of these items enters the capacity-measure cells; the reproduction check of
    each check confirms that the cells are unchanged."""
    skipped = []

    def _raw(k):
        p = settings.RAW.get(k)
        if p is not None and p.exists():
            return p
        if k not in skipped:
            skipped.append(k)
            log(f'  source file "{k}" not available: items read from it are left missing (cache-only run)')
        return _STUB / k

    with swap_attr(A, raw=_raw, pyreadstat=_PyreadstatProxy(A.pyreadstat)):
        yield skipped


# ---------------------------------------------------------------- reproduction and outputs
def check_reproduction(log, label, ref, ours, tol=1e-6):
    """Compare estimates indexed alike (e.g. by marker and event). Passes when both sets have the same cells and the
    largest absolute difference is at most tol."""
    j = pd.concat([pd.Series(ref, dtype=float).rename('ref'), pd.Series(ours, dtype=float).rename('ours')], axis=1)
    both = j.dropna()
    st = {'n_reference': int(j.ref.notna().sum()), 'n_refitted': int(j.ours.notna().sum()), 'n_both': int(len(both)),
          'max_abs_diff': float((both.ref - both.ours).abs().max()) if len(both) else float('nan')}
    st['ok'] = bool(st['n_reference'] == st['n_refitted'] == st['n_both'] and st['max_abs_diff'] <= tol)
    st['only_in_reference'] = [str(k) for k in j.index[j.ref.notna() & j.ours.isna()]]
    st['only_in_refitted'] = [str(k) for k in j.index[j.ours.notna() & j.ref.isna()]]
    log(f"   reproduction check {label}: reference {st['n_reference']}, refitted {st['n_refitted']}, "
        f"max |diff| {st['max_abs_diff']:.2e} -> {'ok' if st['ok'] else 'NOT REPRODUCED'}")
    for side in ('only_in_reference', 'only_in_refitted'):
        if st[side]:
            log(f"     {side.replace('_', ' ')}: {', '.join(st[side][:10])}")
    return st


def _default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return float(o)


def json_clean(obj):
    """Replace non-finite floats by None so that the JSON files are valid for strict parsers."""
    if isinstance(obj, dict):
        return {k: json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def save(name, log, res, tables=None):
    """Write results/review/<name>.txt, <name>.json and <name>_<suffix>.csv for each entry of tables."""
    (REVIEW / f'{name}.txt').write_text(log.text(), encoding='utf-8')
    (REVIEW / f'{name}.json').write_text(json.dumps(json_clean(res), indent=1, default=_default, allow_nan=False), encoding='utf-8')
    written = [f'{name}.txt', f'{name}.json']
    for suffix, rows in (tables or {}).items():
        pd.DataFrame(rows).to_csv(REVIEW / f'{name}_{suffix}.csv', index=False)
        written.append(f'{name}_{suffix}.csv')
    print('saved', ', '.join(written), 'in', REVIEW, flush=True)
    return written


def run_info():
    """Software versions and configuration, recorded once in results/review_checks.json."""
    import scipy
    import statsmodels
    return {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'scipy': scipy.__version__, 'statsmodels': statsmodels.__version__, 'platform': platform.platform(),
            'raw_files_available': sorted(k for k, p in settings.RAW.items() if p.exists()),
            'run_at': time.strftime('%Y-%m-%d %H:%M:%S')}


# ---------------------------------------------------------------- comparison with a reference run
def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _walk(new, ref, path, out, atol, rtol):
    if isinstance(new, dict) and isinstance(ref, dict):
        for k in sorted(set(new) | set(ref), key=str):
            if k not in new or k not in ref:
                out.append(f"{path}/{k}: only in {'reference' if k in ref else 'new output'}")
            else:
                _walk(new[k], ref[k], f'{path}/{k}', out, atol, rtol)
    elif isinstance(new, list) and isinstance(ref, list):
        if len(new) != len(ref):
            out.append(f'{path}: length {len(new)} vs {len(ref)}')
            return
        for i, (x, y) in enumerate(zip(new, ref)):
            _walk(x, y, f'{path}[{i}]', out, atol, rtol)
    elif _num(new) and _num(ref):
        if np.isnan(new) and np.isnan(ref):
            return
        if not abs(new - ref) <= atol + rtol * abs(ref):
            out.append(f'{path}: {new!r} vs {ref!r}')
    elif new != ref:
        out.append(f'{path}: {new!r} vs {ref!r}')


def _compare_csv(new, ref, label, out, atol, rtol):
    a, b = pd.read_csv(new), pd.read_csv(ref)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        out.append(f'{label}: columns/shape {list(a.columns)} {a.shape} vs {list(b.columns)} {b.shape}')
        return
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            bad = ~(np.isclose(x, y, atol=atol, rtol=rtol, equal_nan=True))
        else:
            bad = (a[c].astype(str) != b[c].astype(str)).to_numpy()
        if bad.any():
            i = int(np.argmax(bad))
            out.append(f'{label}: column {c}, {int(bad.sum())} rows differ (first row {i}: {a[c].iloc[i]!r} vs '
                       f'{b[c].iloc[i]!r})')


def compare_with_reference(name, ref_dir, atol=1e-9, rtol=1e-9, max_report=20):
    """Compare every <name>*.json and <name>*.csv in results/review with the file of the same name in ref_dir.
    Log files (.txt) are not compared. Returns the number of files compared and the differences found."""
    ref_dir, out, files = Path(ref_dir), [], 0
    for new in sorted(REVIEW.glob(f'{name}*')):
        if new.suffix not in ('.json', '.csv'):
            continue
        ref = ref_dir / new.name
        files += 1
        if not ref.exists():
            out.append(f'{new.name}: no reference file')
        elif new.suffix == '.json':
            _walk(json.loads(new.read_text(encoding='utf-8')), json.loads(ref.read_text(encoding='utf-8')),
                  new.name, out, atol, rtol)
        else:
            _compare_csv(new, ref, new.name, out, atol, rtol)
    for ref in sorted(ref_dir.glob(f'{name}*')):
        if ref.suffix in ('.json', '.csv') and not (REVIEW / ref.name).exists():
            out.append(f'{ref.name}: in reference only')
    return {'files_compared': files, 'n_differences': len(out), 'differences': out[:max_report]}
