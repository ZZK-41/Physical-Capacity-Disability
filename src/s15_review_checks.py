"""Step 15. Review checks: sensitivity analyses added after the pre-submission review.

Runs, in order (r03 uses the output of r02):
  r02  temporal order of event and outcome (HRS lagged design)
  r03  people who could not complete a physical test; CHARLS lagged design; two-cohort lagged estimate
  r04  people without a gait-speed measurement (HRS, CHARLS)
  r05  upper bound on amplification of the latent event effect (pooling methods, designs)
  r06  length of hospital stay and the frailty-index result (HRS, SHARE)
  r07  change in grip strength after events: scale, missing follow-up grip, HRS event window
  r08  frailty-index result: index items and mutual adjustment with capacity measures
Each check first reproduces the corresponding cells of the main analysis from the same run (s04-s14) and is marked
'not reproduced' otherwise. A check that fails is recorded and the remaining checks still run; the exit code is 1 if
any check failed, was skipped or was not reproduced.

Inputs : cache (settings.CACHE); results/tables/*.csv (s13, s14); results/event_severity.json (s07)
Outputs: results/review/<check>.{txt,json} and cell-level CSV files; results/tables/review_S14_*.csv ...
         review_S21_*.csv (appendix tables S14-S21, see review_checks/tables.py); results/review_checks.json
         (summary, software versions, run time). Aggregate statistics only.
Usage  : python s15_review_checks.py [--only r02,r05] [--reference DIR] [--tables]
         --reference compares every JSON and CSV output with the file of the same name in DIR (tolerance 1e-9).
         The appendix tables are built when all checks ran and passed; with --only they are built only if --tables
         is given (from the outputs of the checks already in results/review).
"""
import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from review_checks import common as C  # noqa: E402

CHECKS = ['r02_temporal_order', 'r03_test_noncompletion', 'r04_gait_missing', 'r05_amplification_bound',
          'r06_event_severity', 'r07_grip_change', 'r08_frailty_mechanism']
DEPENDS = {'r03_test_noncompletion': ['r02_temporal_order']}


def _select(only):
    if not only:
        return list(CHECKS)
    keys = [k.strip() for k in only.split(',') if k.strip()]
    sel = [c for c in CHECKS if any(c.startswith(k) for k in keys)]
    if not sel:
        raise SystemExit(f'No check matches --only {only}. Checks: {", ".join(CHECKS)}')
    return sel


def _run_one(name):
    """Run one check; an error (including a missing input) is returned as a record, not raised."""
    t0 = time.time()
    try:
        mod = importlib.import_module(f'review_checks.{name}')
        s = mod.run()
        s['status'] = 'ok' if s.get('reproduction', {}).get('ok') else 'not reproduced'
    except (Exception, SystemExit) as e:  # noqa: BLE001
        s = {'check': name, 'status': 'error', 'error': f'{type(e).__name__}: {e}',
             'traceback': traceback.format_exc(limit=6), 'elapsed_s': round(time.time() - t0, 1)}
        print(s['traceback'], flush=True)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description='Review checks (step 15).')
    ap.add_argument('--only', help='comma-separated check names or prefixes, e.g. r02,r05')
    ap.add_argument('--reference', help='folder with reference outputs to compare against')
    ap.add_argument('--tables', action='store_true',
                    help='build appendix tables S14-S21 also when --only is used (from existing check outputs)')
    a = ap.parse_args(argv)
    sel = _select(a.only)
    ref = Path(a.reference).expanduser().resolve() if a.reference else None
    if ref is not None and not ref.is_dir():
        raise SystemExit(f'Reference folder not found: {ref}')

    out = {'step': 's15_review_checks', 'run_info': C.run_info(), 'checks_run': sel,
           'reference': str(ref) if ref else None, 'checks': {}}
    failed = []
    for name in sel:
        print(f'\n{"=" * 100}\n{name}\n{"=" * 100}', flush=True)
        blocked = [d for d in DEPENDS.get(name, []) if d in failed]
        if blocked:
            s = {'check': name, 'status': 'skipped', 'error': f'depends on {", ".join(blocked)}, which failed'}
            print('skipped:', s['error'], flush=True)
        else:
            s = _run_one(name)
            if ref is not None and s['status'] != 'error':
                cmp = C.compare_with_reference(name, ref)
                s['reference_comparison'] = cmp
                if cmp['n_differences'] or not cmp['files_compared']:
                    s['status'] = 'differs from reference'
        if s['status'] != 'ok':
            failed.append(name)
        out['checks'][name] = s

    print(f'\n{"=" * 100}\nAppendix tables S14-S21\n{"=" * 100}', flush=True)
    if failed:
        tb = {'status': 'skipped', 'error': f'checks not passed: {", ".join(failed)}'}
    elif sel != CHECKS and not a.tables:
        tb = {'status': 'not built', 'note': 'only some checks were run; add --tables to build the tables'}
    else:
        try:
            from review_checks import tables as TB
            tb = TB.build_all()
            tb['status'] = 'ok' if tb['ok'] else 'not consistent'
        except (Exception, SystemExit) as e:  # noqa: BLE001
            tb = {'status': 'error', 'error': f'{type(e).__name__}: {e}', 'traceback': traceback.format_exc(limit=6)}
            print(tb['traceback'], flush=True)
    print('tables:', tb['status'], tb.get('error', tb.get('note', '')), flush=True)
    out['tables'] = tb
    if tb['status'] not in ('ok', 'not built'):
        failed.append('tables')

    out['all_ok'] = not failed
    out['failed'] = failed
    (C.RESULTS / 'review_checks.json').write_text(json.dumps(C.json_clean(out), indent=1, default=C._default, allow_nan=False), encoding='utf-8')

    print(f'\n{"=" * 100}\nSummary', flush=True)
    for name in sel:
        s = out['checks'][name]
        rc = s.get('reference_comparison')
        extra = f" | reference: {rc['files_compared']} files, {rc['n_differences']} differences" if rc else ''
        skipped = s.get('raw_files_skipped')
        extra += f" | source files skipped: {', '.join(skipped)}" if skipped else ''
        print(f"  {name:26s} {s['status']:24s} {s.get('elapsed_s', 0):7.1f} s{extra}", flush=True)
    tb = out['tables']
    rows = tb.get('rows')
    print(f"  {'appendix tables':26s} {tb['status']:24s}" + (f" {sum(rows.values())} rows in {len(rows)} tables" if rows else ''),
          flush=True)
    print('saved', C.RESULTS / 'review_checks.json', flush=True)
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
