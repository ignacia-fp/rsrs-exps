#!/usr/bin/env python3
"""Use the standard runner; validate/timestamp factor actions outside its timer."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('case',type=Path);a=p.parse_args()
    ctypes.CDLL('libmpi.so.40',mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0,os.environ['RSRS_PREVIOUS_ROOT'])
    from cpu_budget import bind_cpu_budget
    bind_cpu_budget()
    import numpy as np
    from rsrs_experiments.runner import run_case
    spec=json.loads(a.case.read_text());out=Path(spec['output'])
    metadata=json.loads((out/'benchmark-meta.json').read_text())
    result=run_case(spec)
    assert result.report['status']=='factorization_complete'
    assert result.report['execution']['factorization_only']
    started=time.perf_counter();n=result.report['dimension'];rng=np.random.default_rng(63941)
    x=rng.standard_normal((n,2))
    if np.dtype(result.report['dtype']).kind=='c':x=(x+1j*rng.standard_normal(x.shape))/np.sqrt(2)
    actions=dict(forward=np.asarray(result.factors.matmat(x)),inverse=np.asarray(result.factors.inverse_matmat(x)))
    if not all(np.isfinite(v).all() for v in actions.values()):raise ValueError('nonfinite factor action')
    actual=out/'factor-actions.npz';np.savez(actual,**actions)
    reference=Path(metadata['reference'])
    differences={name:0. for name in actions}
    if actual!=reference:
        with np.load(reference) as ref:
            differences={name:float(np.linalg.norm(value-ref[name])/max(np.linalg.norm(ref[name]),1e-300)) for name,value in actions.items()}
    validation=dict(seconds=time.perf_counter()-started,relative_action_differences=differences,
        comparison_eligible=differences['forward']<=1e-8 and differences['inverse']<=1e-6,
        seed=63941,rhs=2,scope='outside factorisation timer')
    (out/'factor-validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print('[validation]',json.dumps(validation),flush=True)
    if metadata.get('export'):
        from bempp_rsrs import load_factor_snapshot
        root=Path(metadata.get('export_root',str(Path(os.environ['RSRS_REFRESH_BUILD_ROOT'])/'application-reference')))
        root.mkdir(parents=True,exist_ok=True);exports=[]
        for format in ('json','segments'):
            os.environ['RSRS_CHECKPOINT_FORMAT']=format
            folder=root/format;folder.mkdir(exist_ok=True);target=folder/'factor.json'
            start=time.perf_counter();result.factors.save_snapshot(str(target));seconds=time.perf_counter()-start
            restored=load_factor_snapshot(str(target),dtype=result.report['dtype'],dimension=n,apply_threads=4)
            np.testing.assert_allclose(restored.matmat(x),actions['forward'],rtol=1e-10,atol=1e-10)
            del restored
            exports.append(dict(format=format,seconds=seconds,bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())))
        (root/'metadata.json').write_text(json.dumps(dict(dimension=n,dtype=result.report['dtype'],exports=exports),indent=2)+'\n')
        print('[checkpoint-calibration]',json.dumps(exports),flush=True)


if __name__=='__main__':main()
