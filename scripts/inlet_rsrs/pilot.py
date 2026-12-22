#!/usr/bin/env python3
"""Separate RSRS pilot; original production run and checkpoints are read-only."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def setup_mpi():
    ctypes.CDLL('libmpi.so.40',mode=ctypes.RTLD_GLOBAL)
    import bempp_rsrs
    from rsrs_experiments.runner import _native_rsrs_configuration
    options,_=_native_rsrs_configuration(dict(tol_id=2,leaf_size=4,factorization_threads=1))
    # Must happen before Bempp/mpi4py initialises the shared MPI library.
    return bempp_rsrs.RsrsSessionF64(np.random.default_rng(41).normal(size=(16,3)),json.dumps(options))


def prepare(root,manifest,kappa,mesh_target,minimum_ppwl,expected_dimension):
    from inlet_rsrs_operator import InletP4Weak,digest
    reference=root/'reference'
    names=('scan.py','qo_computation.py','mesh_family.py','unrestarted_gmres.py')
    hashes={name:digest(reference/name) for name in names}
    hashes.update({str(p.relative_to(reference)):digest(p) for p in (reference/'helpers').glob('*.py')})
    parameters=dict(manifest=str(manifest),kappa=kappa,reference_directory=str(reference),
        source_hashes=hashes,mesh_target=mesh_target,minimum_ppwl=minimum_ppwl,
        expected_dimension=expected_dimension,
        native_library_sha256=digest(os.environ['BEMPP_TETRALEAF_LIBRARY']))
    points=root/'points.npy'
    if not points.exists():
        geometry=InletP4Weak(**parameters)
        np.save(points,geometry.points);geometry.close()
    parameters.update(points_path=str(points),points_sha256=digest(points))
    operator=dict(operator_type='python_operator',parameters=dict(module='inlet_rsrs_operator',
        source_sha256=digest(root/'inlet_rsrs_operator.py'),parameters=parameters))
    threads=int(os.environ.get('RSRS_CPU_BUDGET','64'))
    output=root/'factorisation'
    case=dict(name='inlet-p4-k'+str(kappa)+'-rsrs-1e-2',operator=operator,sampling_operator=operator,
        sample_cache=str(root/'raw-sketches'),output=str(output),catalog=str(root/'index.sqlite'),resume=True,
        sampling=dict(target=0,policy='planner_budget',sample_use='level_budget',auto_extend=True,
            workers=1,batch_size=6,blas_threads=1,openmp_threads=1,seed=20261224,
            symmetry='nonsymmetric',validation='sampled',validation_batch_size=6,
            validation_tolerance=5e-8,save_samples=True,store_test_matrices=False,storage='hdf5',
            workspace=str(Path(os.environ.get('RSRS_PILOT_SCRATCH',str(root/'scratch')))/'sampling-workers')),
        rsrs=dict(tol_id=1e-2,rank_picking='Min',leaf_size=50,max_tree_depth=16,
            symmetry='NoSymm',fact_type='Joint',fixed_rank_sampling_mode='PerLevel',
            oversampling=dict(legacy_percentage=8),oversampling_diag_blocks=16,
            null_method='Projection',near_block_extraction_method='LuLstSq',
            diag_block_extraction_method='LuLstSq',tol_null=1e-16,tol_ext_near=1e-16,tol_diag_ext=1e-16,
            factorization_threads=threads,apply_threads=16,reuse_worker_workspaces=True,
            tile_scheduling_policy='memory_first',maximum_batch_workspace_bytes=512*2**20,
            ram_workspace_policy='compact'),
        execution=dict(factorization_only=True,sample_handoff='hdf5',
            working_directory=str(Path(os.environ.get('RSRS_PILOT_SCRATCH',str(root/'scratch')))/
                ('workspace' if root.name=='validation' else 'production-workspace')),
            workspace_memory_bytes=int(os.environ.get('RSRS_PILOT_WORKSPACE_BYTES',str(48*2**30))),
            workspace_block_columns=128,checkpoint_directory=str(output/'checkpoint'),
            checkpoint_resume=True,checkpoint_frequency='level',checkpoint_retention=1,
            factor_snapshot_format='segments',apply_commit_policy='serial',profile_memory=True,
            factorization_blas_threads=1,factorization_openmp_threads=1,
            rsrs_apply_blas_threads=1,rsrs_apply_openmp_threads=1,
            target_numba_threads=threads,target_openmp_threads=1),
        environment={key:value for key,value in os.environ.items() if key.startswith(('RSRS_EXPERIMENT_', 'BEMPP_', 'OMP_', 'OPENBLAS_', 'MKL_', 'BLIS_', 'NUMBA_', 'RAYON_'))},
        diagnostics=dict(gmres=dict(mode='none')))
    definition=root/'case.json'
    if definition.exists() and json.loads(definition.read_text())!=case:
        raise ValueError('pilot configuration changed; use a separate output directory')
    write(definition,case)
    print('[pilot] configured',str(definition),'dimension',len(np.load(points)),flush=True)
    return case


def factor(root):
    from rsrs_experiments.runner import run_case
    definition=json.loads((root/'case.json').read_text())
    result=run_case(definition)
    if result.report['status'] not in ('factorization_complete','complete'):
        raise RuntimeError('RSRS factorisation did not complete')
    print('[pilot] completed factorisation; saved',result.report['execution'].get('factor_snapshot'),flush=True)


def solve(root,apply_threads=16,validation_only=False,original_rhs=None):
    from bempp_rsrs import load_factor_snapshot
    from inlet_rsrs_operator import create_operator,strong_preconditioners
    from so_kernels import create_operator as factory
    definition=json.loads((root/'case.json').read_text())
    report=json.loads((Path(definition['output'])/'rsrs_report.json').read_text())
    started=time.perf_counter()
    factors=load_factor_snapshot(report['execution']['factor_snapshot'],dtype=np.complex128,
        dimension=report['dimension'],apply_threads=apply_threads)
    load_seconds=time.perf_counter()-started
    started=time.perf_counter()
    operator=factory(definition['operator']);weak=operator.ensure_operator();family=operator.family
    assembly_seconds=time.perf_counter()-started
    forward,physical_adjoint=strong_preconditioners(factors,family.mass)
    a,ah=family.strong(weak),family.strong(weak,True)
    from unrestarted_gmres import gmres_unrestarted
    from scipy.sparse.linalg import splu
    rng=np.random.default_rng(781)
    probe=rng.standard_normal((weak.shape[0],3))+1j*rng.standard_normal((weak.shape[0],3))
    y=weak@probe;z=weak.rmatmat(probe)
    defect=abs(np.vdot(probe[:,0],y[:,1])-np.vdot(z[:,0],probe[:,1]))
    defect/=np.linalg.norm(probe[:,0])*np.linalg.norm(y[:,1])
    transpose=operator.transpose_matmat(probe.conj()).conj()
    if max(defect,np.linalg.norm(z-transpose)/np.linalg.norm(z))>3e-8:
        raise RuntimeError('physical operator adjoint/transpose check failed')
    errors=dict(forward_probe=float(np.linalg.norm(factors.matmat(probe)-y)/np.linalg.norm(y)),
        inverse_left_probe=float(np.linalg.norm(factors.matmat(y,inverse=True)-probe)/np.linalg.norm(probe)))
    write(root/'factor-probe-report.json',dict(errors=errors,adjoint_identity_error=float(defect),
        limitation='three random probes; local ID tolerance is not a global operator-error guarantee'))
    results=[]
    for label,strong,preconditioner in [('forward',a,forward),('mass-adjoint',ah,physical_adjoint)]:
        if original_rhs:
            with np.load(original_rhs,allow_pickle=False) as data:
                if 'mesh_hash' not in data or str(data['mesh_hash'])!=family.mesh['meshSha256'] or float(data['k'])!=operator.kappa:
                    raise ValueError('production checkpoint identity differs')
                rhs=np.asarray(data['rhs'])
            rhs_source='copied production anchor checkpoint'
        elif validation_only:
            source=family.normalize(probe[:,0])
            rhs=strong@source;rhs_source='manufactured solution, known true solution'
        elif label=='forward':
            import bempp_cl.api as api
            import qo_computation as driver
            anchor_rng=np.random.default_rng(781)
            random_mode=family.normalize(anchor_rng.standard_normal(weak.shape[0])+1j*anchor_rng.standard_normal(weak.shape[0]))
            incident=driver.build_incident_rhs_grid_function(api,family.p4,operator.kappa,
                np.array([1.88,0.,0.]),'dipole',1.,np.array([1.,0.,0.]),'neumann')
            physical=family.normalize(family.mass_solve(np.asarray(incident.projections(family.p4)).reshape(-1)))
            rhs=family.normalize(physical+.2*random_mode)
            rhs_source='same initial production anchor forcing: Neumann dipole plus seed-781 random mode'
        else:
            rhs=forward_mode;rhs_source='normalised converged forward solution (same anchor progression)'
        for use_preconditioner in ((False,True) if validation_only else (True,)):
            iterations=[]
            def callback(residual):
                iterations.append(float(residual))
                if len(iterations)%10==0:print('[pilot][gmres]',label,'iterations',len(iterations),'residual',residual,flush=True)
            start=time.perf_counter()
            x,info,count=gmres_unrestarted(strong,rhs,preconditioner=preconditioner if use_preconditioner else None,
                rtol=1e-9 if validation_only else 1e-7,
                maxiter=None if validation_only else 1000,callback=callback)
            seconds=time.perf_counter()-start
            residual=family.norm(strong@x-rhs)/family.norm(rhs)
            row=dict(action=label,rsrs_preconditioned=use_preconditioner,iterations=count,info=int(info),
                seconds=seconds,physical_relative_residual=float(residual),rhs_source=rhs_source,
                factor_load_seconds=load_seconds,dimension=weak.shape[0],kappa=operator.kappa,
                operator_assembly_seconds=assembly_seconds,
                apply_threads=apply_threads,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            if validation_only and not original_rhs:row['solution_relative_error']=float(family.norm(x-source)/family.norm(source))
            results.append(row);write(root/'solve-report.json',dict(results=results,adjoint_identity_error=float(defect)))
            print('[pilot][solve]',json.dumps(row),flush=True)
            if info!=0 or residual>(1e-8 if validation_only else 1e-6):
                raise RuntimeError('inner solve failed its true physical residual gate')
            if label=='forward' and use_preconditioner:
                forward_mode=family.normalize(x)
                from scan import atomic_npz
                atomic_npz(root/'modes.npz',mesh_hash=family.mesh['meshSha256'],k=operator.kappa,
                    tolerance=1e-8,batch_size=6,modes=forward_mode[:,None])
    operator.close()


def norm(root,apply_threads=16,max_applications=10):
    """Reuse the production full inverse-Ritz implementation with RSRS solves."""
    from bempp_rsrs import load_factor_snapshot
    from inlet_rsrs_operator import reference_module,strong_preconditioners
    definition=json.loads((root/'case.json').read_text())
    parameters=definition['operator']['parameters']['parameters']
    reference=reference_module(parameters['reference_directory'],parameters['source_hashes'])
    base=reference.P4Family
    report=json.loads((Path(definition['output'])/'rsrs_report.json').read_text())
    factors=load_factor_snapshot(report['execution']['factor_snapshot'],dtype=np.complex128,
        dimension=report['dimension'],apply_threads=apply_threads)
    class PreconditionedFamily(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.preconditioners=strong_preconditioners(factors,self.mass)
        def strong(self,weak,adjoint=False):
            action=super().strong(weak,adjoint)
            action._rsrs_mass_adjoint=bool(adjoint)
            return action
        def solve(self,strong,rhs,*,tolerance,maxiter,label):
            from unrestarted_gmres import gmres_unrestarted
            selected=self.preconditioners[int(strong._rsrs_mass_adjoint)]
            iteration=0
            def callback(residual):
                nonlocal iteration
                iteration+=1
                if iteration%10==0:reference.emit(stage='rsrs_gmres',label=label,iteration=iteration,relative_residual=residual)
            started=time.perf_counter()
            x,info,count=gmres_unrestarted(strong,rhs,preconditioner=selected,rtol=tolerance,
                maxiter=maxiter,callback=callback)
            residual=self.norm(strong@x-rhs)/self.norm(rhs)
            reference.emit(stage='rsrs_solve',label=label,iterations=count,info=info,
                mass_relative_residual=residual,seconds=time.perf_counter()-started)
            return x,int(info),float(residual)
    reference.P4Family=PreconditionedFamily
    import refine
    sys.argv=['refine.py','--manifest',parameters['manifest'],'--output',str(root/'norm-result.csv'),
        '--k',str(parameters['kappa']),'--modes',str(root/'modes.npz'),
        '--max-applications',str(max_applications)]
    refine.main()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','factor','solve','norm'))
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--manifest',type=Path);p.add_argument('--k',type=float,default=27.692)
    p.add_argument('--mesh-target',type=float,default=6.1);p.add_argument('--minimum-ppwl',type=float,default=6.)
    p.add_argument('--expected-dimension',type=int,default=288544);p.add_argument('--apply-threads',type=int,default=16)
    p.add_argument('--validation-only',action='store_true');p.add_argument('--original-rhs',type=Path)
    p.add_argument('--max-applications',type=int,default=10)
    args=p.parse_args();root=args.root.resolve()
    mpi=setup_mpi() if args.stage in ('prepare','factor') else None
    if args.stage=='prepare':prepare(root,args.manifest,args.k,args.mesh_target,args.minimum_ppwl,args.expected_dimension)
    elif args.stage=='factor':factor(root)
    elif args.stage=='solve':solve(root,args.apply_threads,args.validation_only,args.original_rhs)
    else:norm(root,args.apply_threads,args.max_applications)


if __name__=='__main__':main()
