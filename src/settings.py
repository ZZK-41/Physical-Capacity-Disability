"""Project settings: locations of the harmonised source files, the local cache and the results folder.

Copy config.example.json to config.json in the repository root (or point the environment variable STUDY_CONFIG
to another JSON file) and edit the paths. Relative paths are resolved against the repository root.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_cfg_file = Path(os.environ.get('STUDY_CONFIG', ROOT / 'config.json'))
if not _cfg_file.exists():
    raise SystemExit(f'Configuration file not found ({_cfg_file.name}). Copy config.example.json to config.json and '
                     'set the paths to the harmonised data files.')
CFG = json.loads(_cfg_file.read_text(encoding='utf-8'))


def _path(x):
    p = Path(x).expanduser()
    return p if p.is_absolute() else ROOT / p


RAW = {key: _path(value) for key, value in CFG['raw_files'].items()}
CACHE = _path(CFG.get('cache_dir', 'work/cache'))        # individual-level extracts; never shared
RESULTS = _path(CFG.get('results_dir', 'results'))        # aggregate outputs only
CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def raw(key):
    path = RAW[key]
    if not path.exists():
        raise SystemExit(f'Source file for "{key}" not found. Check raw_files in the configuration file.')
    return path
