"""Validate loaded prefixes, MPI visibility, real/complex actions and RAM checkpointing."""
import ctypes,json,os,sys
from pathlib import Path
ctypes.CDLL('libmpi.so.40',mode=ctypes.RTLD_GLOBAL)
root=Path(os.environ['RSRS_REFRESH_ROOT'])
sys.path.insert(0,'/ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221')
from cpu_budget import bind_cpu_budget
bind_cpu_budget()
import numpy as np
import bempp_rsrs,rsrs_experiments,so_kernels,bempp_cl
for module in (bempp_rsrs,rsrs_experiments,so_kernels,bempp_cl):
    assert str(root) in module.__file__,(module.__name__,module.__file__)
    print('[provenance]',module.__name__,module.__file__,flush=True)
assert 'segments' in bempp_rsrs.factor_snapshot_formats()
assert 'auto' in bempp_rsrs.application_commit_policies()
# Initialize the RSRS MPI crate before Bempp imports mpi4py. Its derived
# datatypes retain crate-local initialization state even when libmpi is shared.
from rsrs_experiments.runner import _native_rsrs_configuration
options,_=_native_rsrs_configuration(dict(tol_id=2,leaf_size=4,factorization_threads=2))
mpi_session=bempp_rsrs.RsrsSessionF64(np.random.default_rng(4).normal(size=(16,3)),json.dumps(options))
from so_kernels.backends import optimized_backend_provenance
for backend in ('kifmm','tetraleaf'):
    print('[backend]',json.dumps(optimized_backend_provenance(fmm_backend=backend)),flush=True)
    for kind in ('laplace','helmholtz'):
        p=dict(sphere_points=128,diagonal_shift=5.,fmm_backend=backend,
            tetraleaf_tolerance=1e-8,tetraleaf_threads=int(os.environ['RSRS_CPU_BUDGET']),batch_size=6)
        if kind=='helmholtz':p['wavenumber']=2.3
        op=so_kernels.create_operator(dict(operator_type='regularized_'+kind+'_fmm',parameters=p))
        rng=np.random.default_rng(81);x=rng.normal(size=(128,6))+1j*rng.normal(size=(128,6))
        y=op.matmat(x);z=op.aslinearoperator().rmatmat(x)
        np.testing.assert_allclose(y[:,0],op.matvec(x[:,0]),rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(np.vdot(y,x),np.vdot(x,z),rtol=1e-10,atol=1e-10)
        op.close()
from rsrs_experiments.runner import run_case
case=dict(operator=dict(operator_type='biegrid_real_symmetric',parameters=dict(cells_per_axis=12)),
    output=str(root/'validation/case'),sample_cache=str(root/'validation/raw'),
    sampling=dict(target=180,batch_size=6,workers=1,storage='hdf5',auto_extend=True),
    rsrs=dict(tol_id=4,leaf_size=16,oversampling=8,apply_threads=4,factorization_threads=4,
              symmetry='Symmetric',reuse_worker_workspaces=True),
    execution=dict(sample_handoff='sketches',factor_snapshot_format='segments',apply_commit_policy='auto',
        checkpoint_directory=str(root/'validation/case/checkpoint'),checkpoint_frequency='final'),
    diagnostics=dict(error_probes=2,error_batch_size=2,spectral=dict(enabled=False),gmres=dict(mode='none')))
r=run_case(case);assert r.report['status']=='complete'
print('[validation] complete',flush=True)
