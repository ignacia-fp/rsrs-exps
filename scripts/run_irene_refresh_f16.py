#!/usr/bin/env python3
"""Calibrate Cholesky on the frozen full cache, then execute standard F16wt cases."""
import copy
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from prepare_irene_refresh import prepare_f16,read,write,native_environment


def measure(root,case,metadata):
    out=Path(case['output']);path=out/'input-case.json'
    write(path,case);write(out/'benchmark-meta.json',metadata)
    if not (out/'factor-validation.json').is_file():
        print('[cholesky-calibration]',case['name'],flush=True)
        with (out/'live.log').open('a') as log:
            p=subprocess.run(['ccc_mprun','-n','1','/usr/bin/time','-f',
                '{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"peak_rss_kib":%M}',
                '-o',str(out/'process-time.json'),sys.executable,'-u',
                str(root/'scripts/cached_benchmark_worker.py'),str(path)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if p.returncode:
            (out/'failed.json').write_text(json.dumps(dict(returncode=p.returncode))+'\n')
            return None
    v=read(out/'factor-validation.json');r=read(out/'rsrs_report.json')
    return dict(case=str(path),name=case['name'],seconds=r['timings_seconds']['factorization'],
        eligible=v['comparison_eligible'],peak_bytes=r['rsrs']['peak_resident_memory_bytes'])


def main():
    root=Path(os.environ['RSRS_REFRESH_ROOT']);previous=Path(os.environ['RSRS_PREVIOUS_ROOT'])
    jobs=prepare_f16(root,previous);base=read(jobs[0]);folder=root/'f16wt/tuning'
    policies=[('blas1','lapack',1,False,False,None),('mixed1','mixed',1,False,False,None),
        ('mixed8','mixed',8,True,False,None),('mixed8-chol','mixed',8,True,True,None),
        ('faer8','faer',8,True,True,None),('mixed16-level','mixed',16,True,True,[64,64,32,16,8,4])]
    reference=folder/'blas1/rep-1/factor-actions.npz';rows=[]
    for name,backend,inner,adaptive,chol,schedule in policies:
        profile=folder/'profiles'/(name+'.json')
        write(profile,dict(schema_version=1,default=dict(backend=backend,max_inner_threads=inner,adaptive=adaptive,faer_cholesky=chol),
            levels={},applications={k:dict(backend='mixed',max_inner_threads=1,adaptive=False,faer_cholesky=False) for k in ('forward','inverse')}))
        case=copy.deepcopy(base);out=folder/name/'rep-1'
        case.update(name=name,output=str(out),resume=False)
        native_environment(case,root,profile)
        case['rsrs']['threads']['rayon_threads_by_level']=schedule
        case['execution'].update(factorization_only=True,checkpoint_directory=None,checkpoint_resume=False)
        metadata=dict(group='f16wt-cholesky',reference=str(reference),export=(name=='blas1'),
            export_root=str(Path(os.environ['RSRS_REFRESH_BUILD_ROOT'])/'f16wt-application-reference'))
        row=measure(root,case,metadata)
        if row:rows.append(row)
        if name=='blas1' and row is None:raise RuntimeError('baseline Cholesky calibration failed')
    candidates=sorted((r for r in rows if r['eligible'] and r['peak_bytes']<160*2**30),key=lambda r:r['seconds'])[:2]
    if not candidates:raise RuntimeError('no validated Cholesky candidate')
    for candidate in candidates:
        for rep in (2,3):
            case=read(candidate['case']);out=Path(case['output']).with_name('rep-'+str(rep))
            metadata=read(Path(case['output'])/'benchmark-meta.json');metadata['export']=False
            case.update(output=str(out),name=candidate['name']+'-rep-'+str(rep),resume=False)
            row=measure(root,case,metadata)
            if row:rows.append(row)
    groups={}
    for row in rows:
        name=Path(row['case']).parent.parent.name
        groups.setdefault(name,[]).append(row)
    eligible={name:g for name,g in groups.items() if len(g)>=3 and all(v['eligible'] and v['peak_bytes']<160*2**30 for v in g)}
    if not eligible:raise RuntimeError('no repeated Cholesky configuration passed validation')
    winner=min(eligible,key=lambda name:statistics.median(r['seconds'] for r in eligible[name]))
    selected=read(eligible[winner][0]['case']);profile=Path(selected['environment']['RSRS_EXPERIMENT_SCHEDULING_PROFILE'])
    from calibrate_irene_refresh_apply import calibrate
    application=calibrate(root/'f16wt/application-calibration',
        Path(os.environ['RSRS_REFRESH_BUILD_ROOT'])/'f16wt-application-reference',profile)
    write(folder/'selection.json',dict(name=winner,profile=str(profile),case=eligible[winner][0]['case'],measurements=rows,
        criterion='median factorisation wall time among numerically validated repeated candidates within memory budget'))
    # Different scheduling/execution choices get separate immutable case files.
    final_jobs=[]
    for path in jobs:
        case=read(path);native_environment(case,root,profile)
        case['rsrs']['threads']['rayon_threads_by_level']=selected['rsrs']['threads'].get('rayon_threads_by_level')
        case['rsrs']['threads']['apply_threads']=application['apply_threads']
        case['execution']['apply_commit_policy']=application['commit_policy']
        target=Path(path).with_name(Path(path).stem+'-selected.json');write(target,case);final_jobs.append(target)
    for path in final_jobs:
        case=read(path);out=Path(case['output']);out.mkdir(parents=True,exist_ok=True)
        print('[f16wt] starting',case['name'],flush=True)
        with (out/'live.log').open('a') as log:
            subprocess.run(['ccc_mprun','-n','1',sys.executable,'-u',str(previous/'mpi-bootstrap.py'),
                'run-case',str(path)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        if read(out/'rsrs_report.json')['status']!='complete':raise RuntimeError('incomplete F16wt case')
    print('[f16wt] all tolerances complete',flush=True)


if __name__=='__main__':main()
