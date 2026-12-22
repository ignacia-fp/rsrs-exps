#!/usr/bin/env python3
"""Benchmark immutable factor actions in fresh processes under explicit budgets."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

from prepare_irene_refresh import read, write


def worker(root, source, threads, policy):
    root.mkdir(parents=True,exist_ok=True)
    ctypes.CDLL('libmpi.so.40',mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0,os.environ['RSRS_PREVIOUS_ROOT'])
    from cpu_budget import bind_cpu_budget
    bind_cpu_budget()
    os.environ['RSRS_EXPERIMENT_APPLY_COMMIT']=policy
    import numpy as np
    from bempp_rsrs import load_factor_snapshot
    metadata=read(source/'metadata.json');n=metadata['dimension']
    factors=load_factor_snapshot(source/'segments/factor.json',dtype=metadata['dtype'],dimension=n,apply_threads=threads)
    rng=np.random.default_rng(8119)
    x=(rng.standard_normal((n,30))+1j*rng.standard_normal((n,30)))/np.sqrt(2)
    if np.dtype(metadata['dtype']).kind!='c':x=x.real
    reference=root/'reference.npz';actions={};times=[]
    for inverse in (False,True):
        for transpose,conjugate in ((False,False),(True,False),(True,True)):
            for width in (1,6,30):
                name=f'{inverse}-{transpose}-{conjugate}-{width}'
                values=[]
                for _ in range(3):
                    started=time.perf_counter()
                    y=factors.matmat(x[:,:width],inverse=inverse,transpose=transpose and not conjugate,adjoint=conjugate)
                    values.append(time.perf_counter()-started)
                if not np.isfinite(y).all():raise ValueError('nonfinite factor action')
                actions[name]=np.asarray(y[:,:2]).copy()
                times.append(dict(inverse=inverse,transpose=transpose,conjugate=conjugate,width=width,
                    first_seconds=values[0],warmed_seconds=statistics.median(values[1:])))
    if not reference.exists():np.savez(reference,**actions)
    with np.load(reference) as baseline:
        errors={key:float(np.linalg.norm(value-baseline[key])/max(np.linalg.norm(baseline[key]),1e-300)) for key,value in actions.items()}
    result=dict(apply_threads=threads,commit_policy=policy,measurements=times,
        maximum_relative_difference=max(errors.values()),eligible=max(errors.values())<=1e-10,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        validation='first two columns of every width/action; forward/inverse N/T/H',
        score=sum(v['warmed_seconds'] for v in times),timing_scope='factor loading excluded; first and warmed actions separated')
    write(root/(f'threads{threads}-{policy}.json'),result)
    print('[apply-calibration]',json.dumps(result),flush=True)


def calibrate(root,source,profile):
    root=Path(root);source=Path(source);root.mkdir(parents=True,exist_ok=True)
    records=[]
    for threads in (4,16,64):
        for policy in ('serial','auto'):
            target=root/(f'threads{threads}-{policy}.json')
            if not target.exists():
                environment=dict(os.environ,RSRS_EXPERIMENT_SCHEDULING_PROFILE=str(profile))
                with target.with_suffix('.log').open('a') as log:
                    subprocess.run(['ccc_mprun','-n','1',sys.executable,'-u',__file__,str(root),str(source),
                        '--worker','--threads',str(threads),'--policy',policy],env=environment,
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
            records.append(read(target))
    eligible=[r for r in records if r['eligible'] and r['peak_rss_bytes']<160*2**30]
    if not eligible:raise RuntimeError('no valid application configuration')
    # Single-RHS inverse time chooses GMRES scheduling. All widths remain in
    # the report because block statistics and sampling favor different widths.
    def gmres_time(r):
        return next(m['warmed_seconds'] for m in r['measurements']
            if m['inverse'] and not m['transpose'] and m['width']==1)
    best_any=min(eligible,key=gmres_time)
    # Fresh factors currently retain the factorisation pool (64 workers).
    # Smaller pools are supported when loading saved factors, so report their
    # measurements without falsely claiming that a JSON field retunes a live
    # factor collection. Choose the commit policy at the actual run budget.
    best=min((r for r in eligible if r['apply_threads']==64),key=gmres_time)
    write(root/'selection.json',dict(selection=best,best_restored_factors=best_any,records=records,
        criterion='warmed single-RHS inverse at the actual 64-worker factorisation pool; all actions must agree',
        limitation='smaller application pools require restoring factors; no live pool retuning'))
    return best


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('source',type=Path)
    p.add_argument('--worker',action='store_true');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--policy',choices=('serial','auto'),default='serial');p.add_argument('--profile',type=Path)
    a=p.parse_args()
    if a.worker:worker(a.root,a.source,a.threads,a.policy)
    else:calibrate(a.root,a.source,a.profile)
