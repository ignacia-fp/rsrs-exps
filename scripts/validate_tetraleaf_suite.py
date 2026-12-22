#!/usr/bin/env python3
"""Create normal suite cases, run them, and check saved factors against dense norms."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from rsrs_experiments.configuration import compile_case


def hashes(cache):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in cache.glob('chunks/*.npz')}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--points',type=int,default=512)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--snapshot-format',choices=['json','segments'],default='json')
    parser.add_argument('--commit-policy',choices=['serial','auto','planned'],default='serial')
    args=parser.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    n=args.points
    i=np.arange(n)+.5;z=1-2*i/n;phi=i*np.pi*(3-np.sqrt(5));r=np.sqrt(1-z*z)
    points=np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
    np.save(root/'points.npy',points)
    cases=[]
    for backend in ['kifmm','tetraleaf']:
        for kernel in ['laplace','helmholtz']:
            for tol in [1e-2,1e-4]:
                name=f'{backend}-{kernel}-{tol:.0e}'
                cache=root/f'raw-{backend}-{kernel}'
                output=root/name
                parameters=dict(points_path=str(root/'points.npy'),diagonal_shift=5.,
                    fmm_backend=backend,expansion_order=10,n_crit=100,
                    tetraleaf_tolerance=1e-8,tetraleaf_laplace_degree=20,
                    tetraleaf_threads=12,batch_size=6,native_precision='double')
                if kernel=='helmholtz':parameters['wavenumber']=2.3
                case=compile_case(dict(operator='regularized_'+kernel+'_fmm',
                    operator_parameters=parameters,geometry_class='surface',
                    sample_cache=str(cache),output=str(output),catalog=str(root/'index.sqlite'),
                    sampling=dict(batch_size=6,workers=1,openmp_threads=1,blas_threads=1,
                        seed=30219,save_samples=True,store_test_matrices=False,storage='hdf5',
                        policy='planner_budget',sample_use='level_budget',auto_extend=True,
                        validation='sampled',validation_tolerance=1e-9),
                    rsrs=dict(tol_id=tol,leaf_size=32,max_tree_depth=4,
                        factorization_threads=6,apply_threads=6,oversampling=20,
                        oversampling_diag_blocks=20,near_block_extraction_method=2,
                        diag_block_extraction_method=2,tol_null=1e-8,
                        tol_ext_near=1e-8,tol_diag_ext=1e-8,reuse_worker_workspaces=False),
                    diagnostics=dict(error_probes=30,error_batch_size=6,
                        gmres=dict(mode=0),spectral=dict(enabled=True,iterations=50,tolerance=1e-4)),
                    execution=dict(sample_handoff='hdf5',working_directory=str(output/'workspace'),
                        workspace_memory_bytes=128*2**20,workspace_block_columns=64,
                        checkpoint_directory=str(output/'checkpoint'),checkpoint_frequency='final',
                        profile_memory=True,factor_snapshot_format=args.snapshot_format,
                        apply_commit_policy=args.commit_policy)),name=name)
                path=root/(name+'.json');path.write_text(json.dumps(case,indent=2)+'\n')
                cases.append((case,path,cache,kernel))
    (root/'bundle.json').write_text(json.dumps({'cases':[c for c,_,_,_ in cases]},indent=2)+'\n')
    if args.prepare_only:return
    verified=[]
    for case,path,cache,kernel in cases:
        before=hashes(cache)
        print('[suite] running',case['name'],flush=True)
        with path.with_suffix('.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-m','rsrs_experiments','run-case',str(path)],
                stdout=stream,stderr=subprocess.STDOUT,check=True)
        after=hashes(cache)
        if any(after.get(k)!=v for k,v in before.items()):
            raise ValueError('an immutable raw sketch chunk changed')
        from rsrs_experiments.sampling import ParallelSamplingConfig, sample_operator
        other=json.loads(json.dumps(case['operator']))
        other['parameters']['fmm_backend']='tetraleaf' if other['parameters']['fmm_backend']=='kifmm' else 'kifmm'
        manifest_before=(cache/'manifest.json').read_bytes()
        try:
            sample_operator(ParallelSamplingConfig(operator=other,sample_count=6,
                output=cache,seed=30219,symmetry='nonsymmetric'))
        except ValueError as error:
            if 'different operator' not in str(error): raise
        else:
            raise ValueError('a cache accepted sketches from a different backend')
        if manifest_before!=(cache/'manifest.json').read_bytes() or hashes(cache)!=after:
            raise ValueError('rejecting another backend modified the raw cache')
        report=json.loads((Path(case['output'])/'rsrs_report.json').read_text())
        if report['status']!='complete':raise ValueError('incomplete end-to-end case')
        from bempp_rsrs import load_factor_snapshot
        factors=load_factor_snapshot(report['execution']['factor_snapshot'],
            dtype=report['dtype'],dimension=n,apply_threads=6)
        distance=np.linalg.norm(points[:,None]-points[None,:],axis=2)
        np.fill_diagonal(distance,1.)
        a=np.exp((2.3j if kernel=='helmholtz' else 0)*distance)/(4*np.pi*distance)
        np.fill_diagonal(a,5.)
        if kernel=='laplace':a=a.real
        eye=np.eye(n,dtype=a.dtype)
        f=factors.matmat(eye); inv=factors.inverse_matmat(eye)
        exact=dict(forward_fro=float(np.linalg.norm(f-a)/np.linalg.norm(a)),
            inverse_fro=float(np.linalg.norm(a@inv-eye)/np.sqrt(n)),
            factor_spectral=float(np.linalg.norm(f-a,2)/np.linalg.norm(a,2)),
            self_inverse=float(np.linalg.norm(f@inv-eye)/np.sqrt(n)))
        estimates=report['errors']
        ratios={name:estimates[key]/max(exact[name],1e-30) for name,key in [
            ('forward_fro','probe_apply_relative_fro'),('inverse_fro','inverse_residual_relative_fro'),
            ('factor_spectral','factor_relative_left_2')]}
        if exact['self_inverse']>1e-8:raise ValueError('inconsistent saved forward/inverse factors')
        for name,ratio in ratios.items():
            if exact[name]>1e-7 and not .4<=ratio<=2.5:
                raise ValueError(f'error estimate disagrees with independent dense norm: {name} {ratio}')
        row=dict(case=case['name'],samples=report['sample_count'],exact=exact,
                 estimate_to_exact_ratios=ratios,immutable_chunks_preserved=len(before),
                 final_raw_chunks=len(after))
        verified.append(row)
        (root/'validation.json').write_text(json.dumps(verified,indent=2)+'\n')
        print('[suite] verified',json.dumps(row),flush=True)


if __name__=='__main__':main()
