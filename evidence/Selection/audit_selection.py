"""Run independent re-audit with a trusted local study cache. Uses a new destination."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_MAX_THREADS'):
    os.environ[k]='1'
import argparse,hashlib,json
from pathlib import Path
from importlib.metadata import version
import link,weighted,proxy,validate
here=Path(__file__).resolve().parent

def metadata(cfg,root):
    inputs=[Path(v) for v in cfg['raw_files'].values()]+[Path(cfg['cache_dir'])/'analytic_cohorts.pkl']+[root/v for v in ('Timing/flow.csv','Timing/cells.csv','Timing/coverage.csv','Exit/Results/estimates.csv','Exit/Results/linkage.json')]
    return dict(python=sys.version,versions={k:version(k) for k in ('numpy','pandas','scipy','patsy','pyreadstat')},inputs=[dict(file=f.name,bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns,sha256=hashlib.sha256(f.read_bytes()).hexdigest() if f.stat().st_size<2_000_000 else None) for f in inputs])

def run():
    if not __debug__:raise RuntimeError('Use Python without -O so all assertions run')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=here/'inputs.local.json')
    ap.add_argument('--out',type=Path,required=True,help='New, non-existing output directory')
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    root=Path(cfg['reference'])
    info=metadata(cfg,root)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'versions.json').write_text(json.dumps({k:info[k] for k in ('python','versions')},indent=2)+'\n')
    data=link.load(cfg,root,out)
    weighted.run(data,root,out)
    proxy.run(data['HRS_original'],cfg,root,out)
    validate.verify(out,write=True)
    if info!=metadata(cfg,root):raise RuntimeError('Inputs changed during this run')
    print('Validated aggregate outputs under',out)
if __name__=='__main__':run()
