#!/usr/bin/env python3
"""Prepare ordinary runner configurations for a cached, isolated cluster rerun."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and read(path)!=value:
        raise ValueError('refusing to change an existing configuration: '+str(path))
    path.write_text(json.dumps(value,indent=2)+'\n')


def native_environment(case, root, profile):
    env=case.setdefault('environment',{})
    env.update(RSRS_EXPERIMENT_SCHEDULING_PROFILE=str(profile),
        BEMPP_KIFMM_LIBRARY=str(root/'lib/libkifmm.so'),
        BEMPP_TETRALEAF_LIBRARY=str(root/'lib/libbempp_tetraleaf.so'),
        RAYON_NUM_THREADS='64',NUMBA_NUM_THREADS='64',RSRS_CPU_BUDGET='64',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',BLIS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OMP_MAX_ACTIVE_LEVELS='1',
        OMP_DYNAMIC='FALSE',OMP_PROC_BIND='false',OPENBLAS_MAIN_FREE='1',
        GOTOBLAS_MAIN_FREE='1',NUMBA_THREADING_LAYER='tbb')
    for key in ('OMP_PLACES','GOMP_CPU_AFFINITY'):env.pop(key,None)


def prepare_sweep(root, previous):
    root=Path(root).resolve();previous=Path(previous).resolve()
    old=previous/'experiments/planner-union64/sweep'
    paths=[Path(p) for p in (old/'cases.txt').read_text().splitlines() if p]
    if len(paths)!=36:raise ValueError('expected the original 36 benchmark cases')
    jobs=[]
    for path in paths:
        case=read(path); relative=path.relative_to(old/'results')
        out=root/'sweep/results'/relative.parent
        profile_name=Path(case['environment']['RSRS_EXPERIMENT_SCHEDULING_PROFILE']).name
        profile=root/'sweep/profiles'/profile_name
        write(profile,read(old/'profiles'/profile_name))
        case.update(output=str(out),catalog=str(root/'sweep/index.sqlite'),resume=False)
        native_environment(case,root,profile)
        case['sampling'].update(target=0,auto_extend=False)
        case['execution'].update(factorization_only=True,checkpoint_directory=None,
            working_directory=None,checkpoint_resume=False,apply_commit_policy='serial',
            factor_snapshot_format='json')
        target=out/'input-case.json';write(target,case)
        reference=previous/'experiments/legacy-blas64/sweep/results/legacy-blas1/rep-1/factor-actions.npz'
        write(out/'benchmark-meta.json',dict(group='anchor36',reference=str(reference),export=False))
        jobs.append(str(target))
    # A separate full-cache group preserves the original 36 as exact anchors.
    # Screen eight choices, then the scheduler repeats the two winners twice.
    for memory in ('compact','full_width'):
        for backend in ('blas1','mixed1','mixed_adaptive','mixed_level_schedule'):
            source=old/'results'/f'{memory}-{backend}'/'rep-1/input-case.json'
            case=read(source);strategy=f'{memory}-fullcache-{backend}'
            out=root/'sweep/results'/strategy/'rep-1'
            profile=root/'sweep/profiles'/f'{backend}.json'
            native_environment(case,root,profile)
            case.update(name=strategy+'-rep-1',output=str(out),catalog=str(root/'sweep/index.sqlite'),resume=False)
            case['sampling'].update(target=0,auto_extend=False,policy='fixed_then_extend',sample_use='full_cache')
            case['rsrs']['sampling']['sample_use']='full_cache'
            case['execution'].update(factorization_only=True,checkpoint_directory=None,
                working_directory=None,checkpoint_resume=False,apply_commit_policy='serial',factor_snapshot_format='json')
            target=out/'input-case.json';write(target,case)
            reference=root/'sweep/results/compact-fullcache-blas1/rep-1/factor-actions.npz'
            write(out/'benchmark-meta.json',dict(group='fullcache',reference=str(reference),
                export=(memory=='compact' and backend=='blas1')))
            jobs.append(str(target))
    (root/'sweep/cases.txt').write_text('\n'.join(jobs)+'\n')
    write(root/'sweep/manifest.json',dict(anchor_cases=36,screening_cases=8,
        planned_winner_repeats=4,initial_case_count=len(jobs),
        previous_sweep=str(old),sampling='disabled; original immutable cache prefix',
        selection='fastest validated full-cache candidates; process and native memory both reported'))
    return jobs


def snapshot_cache(source,destination):
    source=Path(source);destination=Path(destination)
    manifest_bytes=(source/'manifest.json').read_bytes();manifest=json.loads(manifest_bytes)
    if destination.exists():
        saved=read(destination/'manifest.json')
        if saved!=manifest:raise ValueError('frozen cache already differs; choose another experiment directory')
        return saved
    temporary=destination.with_name(destination.name+'.incomplete')
    temporary.mkdir(parents=True,exist_ok=False)
    for name in ('samples.h5','points.npy'):shutil.copy2(source/name,temporary/name)
    if (source/'chunks').is_dir():
        (temporary/'chunks').mkdir()
        for p in (source/'chunks').glob('*.npz'):
            # Immutable individual chunks can be linked on the same filesystem.
            try:os.link(p,temporary/'chunks'/p.name)
            except OSError:shutil.copy2(p,temporary/'chunks'/p.name)
    if manifest_bytes!=(source/'manifest.json').read_bytes():
        raise ValueError('source cache changed while copying; wait for its producer to finish')
    (temporary/'manifest.json').write_bytes(manifest_bytes)
    import h5py
    with h5py.File(temporary/'samples.h5','r') as f:
        for family in ('y','z'):
            if f[f'sketches/{family}/real'].shape[0]<manifest['sample_count']:
                raise ValueError('raw HDF5 cache is shorter than its committed manifest')
    temporary.rename(destination)
    return manifest


def prepare_f16(root,previous):
    root=Path(root).resolve(); previous=Path(previous).resolve()
    producer=previous/'experiments/f16wt-tolerances-depth7'
    bundle=read(producer/'bundle.json')['cases']
    for case in bundle:
        if read(Path(case['output'])/'rsrs_report.json')['status']!='complete':
            raise ValueError('the producer bundle has not completed: '+case['name'])
    # Immutable snapshot lives on scratch; work stores only small manifests/results.
    scratch=Path(os.environ.get('RSRS_REFRESH_BUILD_ROOT',str(root/'scratch')))
    cache=scratch/'f16wt-raw-frozen'
    manifest=snapshot_cache(producer/'samples-fresh',cache)
    rows=int(manifest['sample_count']);n=int(manifest['dimension'])
    # Account for Python sketch inputs, native tests/sketches and a substantial
    # reserve for factors, dense scratch and operators before selecting RAM.
    estimated_handoff=6*rows*n*16
    ram_feasible=estimated_handoff+64*2**30<=180*2**30
    selection=read(root/'sweep/selected.json')
    selected_case=read(selection['case'])
    profile=Path(selected_case['environment']['RSRS_EXPERIMENT_SCHEDULING_PROFILE'])
    jobs=[]
    for original in bundle:
        case=copy.deepcopy(original);out=root/'f16wt/results'/original['name']
        # Source bundles may use the historical flat schema. Normalize before
        # changing nested workspace settings, otherwise that schema ignores
        # the new sampling section and retains the old memory-first policy.
        from rsrs_experiments.runner import _native_rsrs_configuration
        case['rsrs'], _ = _native_rsrs_configuration(case['rsrs'])
        case.update(name='cached-'+original['name'],output=str(out),sample_cache=str(cache),
            catalog=str(root/'f16wt/index.sqlite'),resume=True)
        native_environment(case,root,profile)
        case['sampling'].update(target=0,load_count=rows,auto_extend=False,
            policy='fixed_then_extend',sample_use='full_cache')
        case['rsrs'].setdefault('sampling',{}).update(sample_use='full_cache',ram_workspace_policy='compact',
            reuse_worker_workspaces=True,tile_scheduling_policy='parallelism_first',
            maximum_batch_workspace_bytes=4*2**30)
        case['rsrs'].setdefault('threads',{})['rayon_threads_by_level']=selected_case['rsrs']['threads'].get('rayon_threads_by_level')
        case['execution'].update(sample_handoff='sketches' if ram_feasible else 'hdf5',
            working_directory=None if ram_feasible else str(scratch/'f16wt-workspaces'/original['name']),
            checkpoint_directory=str(out/'checkpoint'),checkpoint_frequency='final',
            factor_snapshot_format='segments',apply_commit_policy=selection.get('apply_commit_policy','serial'),
            factorization_only=False,checkpoint_resume=True,profile_memory=True)
        case['diagnostics']['gmres'].update(mode='preconditioned',
            reuse_unpreconditioned_from=str(Path(bundle[0]['output'])/'solutions.h5'))
        target=root/'f16wt/cases'/(case['name']+'.json');write(target,case);jobs.append(str(target))
    (root/'f16wt/cases.txt').write_text('\n'.join(jobs)+'\n')
    write(root/'f16wt/cache-provenance.json',dict(source=str(producer/'samples-fresh'),snapshot=str(cache),
        rows=rows,dimension=n,manifest_sha256=hashlib.sha256((cache/'manifest.json').read_bytes()).hexdigest(),
        estimated_handoff_bytes=estimated_handoff,ram_feasible=ram_feasible,
        policy='all final cached rows, compact mutable workspace; no sampling',
        handoff='RAM sketches' if ram_feasible else 'hybrid HDF5 on scratch; full cache exceeds conservative RAM budget'))
    return jobs


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['sweep','f16']);p.add_argument('root',type=Path);p.add_argument('previous',type=Path)
    a=p.parse_args();jobs=(prepare_sweep if a.stage=='sweep' else prepare_f16)(a.root,a.previous)
    print(json.dumps(dict(stage=a.stage,cases=len(jobs))),flush=True)
