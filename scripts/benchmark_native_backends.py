#!/usr/bin/env python3
"""Fresh-process accuracy, panel-throughput and RSS comparison of native backends."""
import argparse
import json
import resource
import time
import gc
from pathlib import Path
import numpy as np
from so_kernels import create_operator
from so_kernels.backends import optimized_backend_provenance


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--backend',choices=['kifmm','tetraleaf'],required=True)
    parser.add_argument('--operator',choices=['laplace','helmholtz','cfie'],required=True)
    parser.add_argument('--points',type=int,default=2048)
    parser.add_argument('--sphere-level',type=int,default=3)
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--order',type=int,default=10)
    parser.add_argument('--ncrit',type=int,default=100)
    parser.add_argument('--tolerance',type=float,default=1e-8)
    parser.add_argument('--widths',type=int,nargs='+',default=[1,2,3,6])
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--gate',type=float,default=1e-6)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(30219)
    common=dict(fmm_backend=args.backend,tetraleaf_tolerance=args.tolerance,
                tetraleaf_laplace_degree=20,tetraleaf_threads=args.threads)
    if args.operator=='cfie':
        import bempp_cl.api as api
        grid=api.shapes.regular_sphere(args.sphere_level)
        n=grid.number_of_elements
        params=dict(grid=grid,kappa=2.3,assembler='fmm',expansion_order=args.order,
            ncrit=args.ncrit,fmm_depth=0,regular_quadrature=4,singular_quadrature=4,
            precision='double',native_precision='double',**common)
        spec=dict(operator_type='bempp_cl_helmholtz_combined_optimized',parameters=params)
        dense=create_operator(dict(operator_type='bempp_cl_helmholtz_combined',
            parameters={**params,'assembler':'dense'}))
        x=rng.normal(size=(n,6))+1j*rng.normal(size=(n,6))
        truth={name:action(x) for name,action in [('forward',dense.matmat),
                ('transpose',dense.transpose_matmat),('adjoint',dense.aslinearoperator().rmatmat)]}
        direct_rows=None
    else:
        n=args.points
        i=np.arange(n)+.5
        z=1-2*i/n; phi=i*np.pi*(3-np.sqrt(5)); r=np.sqrt(1-z*z)
        points=np.column_stack((r*np.cos(phi),r*np.sin(phi),z))
        params=dict(sources=points,targets=points,expansion_order=args.order,
                    n_crit=args.ncrit,diagonal_shift=5.,**common)
        if args.operator=='helmholtz':
            params['wavenumber']=2.3
        spec=dict(operator_type='regularized_'+args.operator+'_fmm',parameters=params)
        x=rng.normal(size=(n,6))
        if args.operator=='helmholtz':
            x=x+1j*rng.normal(size=x.shape)
        direct_rows=np.sort(rng.choice(n,min(64,n),replace=False))
        distance=np.linalg.norm(points[direct_rows,None]-points[None,:],axis=2)
        distance[np.arange(len(direct_rows)),direct_rows]=np.inf
        safe=np.where(np.isfinite(distance),distance,1.)
        a=np.exp((2.3j if args.operator=='helmholtz' else 0)*safe)/(4*np.pi*safe)
        a[np.arange(len(direct_rows)),direct_rows]=5.
        if args.operator=='laplace':
            a=a.real
        truth=dict(forward=a@x,transpose=a@x,adjoint=a.conj()@x)
    started=time.perf_counter()
    op=create_operator(spec)
    if hasattr(op,'_construct'):
        op._construct(np.zeros(n,dtype=op.dtype))
    setup=time.perf_counter()-started
    actions=dict(forward=op.matmat(x),transpose=op.transpose_matmat(x),
                 adjoint=op.aslinearoperator().rmatmat(x))
    errors={name:relative(value if direct_rows is None else value[direct_rows],truth[name])
            for name,value in actions.items()}
    y=rng.normal(size=(n,))+1j*rng.normal(size=n)
    lhs=np.vdot(y,op.matvec(x[:,0])); rhs=np.vdot(op.aslinearoperator().rmatvec(y),x[:,0])
    errors['adjoint_dot']=float(abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30))
    if max(errors.values())>args.gate:
        raise ValueError(f'accuracy gate failed: {errors}')
    measurements=[]
    for width in args.widths:
        if not 1<=width<=6:
            raise ValueError('panel widths must be between1 and6')
        # Tetraleaf intentionally retains its widest lazy plan. Reconstruct
        # per width so a width-two experiment does not pad to an old width-six
        # plan. This also measures each panel's first-use setup honestly.
        if hasattr(op,'close'):
            op.close()
        elif hasattr(op,'_operator') and hasattr(op._operator,'fmm'):
            close=getattr(op._operator.fmm,'close',None)
            if close is not None: close()
        if 'action' in locals(): del action
        del op
        gc.collect()
        spec['parameters']['fmm_batch_size' if args.operator=='cfie' else 'batch_size']=width
        panel_started=time.perf_counter()
        op=create_operator(spec)
        if hasattr(op,'_construct'):op._construct(np.zeros(n,dtype=op.dtype))
        panel_setup=time.perf_counter()-panel_started
        for name,action in [('forward',op.matmat),('transpose',op.transpose_matmat)]:
            started=time.perf_counter()
            result=np.column_stack([action(x[:,j:j+width]) for j in range(0,6,width)])
            first=time.perf_counter()-started
            if relative(result,actions[name])>args.gate:
                raise ValueError('panel action differs from six-vector reference')
            timings=[]
            for _ in range(args.repeats):
                started=time.perf_counter()
                for j in range(0,6,width):
                    action(x[:,j:j+width])
                timings.append(time.perf_counter()-started)
            row=dict(action=name,width=width,vectors=6,first_seconds=first,
                     median_seconds=float(np.median(timings)),repetitions=args.repeats,
                     panel_setup_seconds=panel_setup,independent_panel_plan=True)
            measurements.append(row)
            print('[benchmark]',json.dumps(row),flush=True)
    report=dict(backend=args.backend,operator=args.operator,dofs=n,threads=args.threads,
        order=args.order,ncrit=args.ncrit,tetraleaf_tolerance=args.tolerance,
        setup_seconds=setup,errors=errors,accuracy_gate=args.gate,
        reference='dense Bempp CFIE' if args.operator=='cfie' else '64 direct point rows',
        measurements=measurements,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        provenance=optimized_backend_provenance(args.backend))
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('[result]',json.dumps(report),flush=True)
    if hasattr(op,'close'):
        op.close()


if __name__=='__main__':
    main()
