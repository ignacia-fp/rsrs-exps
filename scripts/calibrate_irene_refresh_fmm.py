#!/usr/bin/env python3
"""Fresh-process CFIE calibration on a conforming double-frequency F16wt mesh."""
import argparse
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

from prepare_irene_refresh import read, write


def relative_column_error(actual, expected):
    import numpy as np
    return float(max(np.linalg.norm(actual[:, j] - expected[:, j]) /
        max(np.linalg.norm(expected[:, j]), np.finfo(float).tiny)
        for j in range(actual.shape[1])))


def worker(path):
    ctypes.CDLL('libmpi.so.40', mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, os.environ['RSRS_PREVIOUS_ROOT'])
    from cpu_budget import bind_cpu_budget
    bind_cpu_budget()
    resource.setrlimit(resource.RLIMIT_AS, (160*2**30, 160*2**30))
    import numpy as np
    from so_kernels import create_operator
    from so_kernels.optimized_dp0_near import combined_near
    request = read(path); output = Path(request['output'])
    spec = request['operator']; width = request['batch_width']
    started = time.perf_counter(); op = create_operator(spec)
    assembly = time.perf_counter() - started
    n = op.shape[0]; rng = np.random.default_rng(61917)
    x = (rng.standard_normal((n, 6)) + 1j*rng.standard_normal((n, 6)))/np.sqrt(2)
    reference = Path(request['reference'])
    if reference.is_file():
        with np.load(reference) as data:
            rows, exact = data['rows'], data['exact']
    else:
        rows = np.sort(rng.choice(n, min(32, n), replace=False))
        evaluator = op._operator
        near = combined_near(evaluator.grid, spec['parameters']['kappa'],
                             spec['parameters']['singular_quadrature'])
        exact = np.stack([evaluator.sample(rows, x[:, j], near) for j in range(2)], axis=2)
        np.savez(reference, rows=rows, exact=exact)
        del near
    # Scalar checks avoid silently retaining a wider native plan before the
    # requested batch width is benchmarked.
    y = np.column_stack([op.matvec(x[:, j]) for j in range(2)])
    z = np.column_stack([op.transpose_matvec(x[:, j]) for j in range(2)])
    errors = dict(forward=relative_column_error(y[rows], exact[0]),
                  transpose=relative_column_error(z[rows], exact[1]))
    bilinear = abs(np.dot(x[:, 0], y[:, 1])-np.dot(z[:, 0], x[:, 1]))
    adjoint = op.aslinearoperator().rmatvec(x[:, 0])
    hermitian = abs(np.vdot(x[:, 0], y[:, 1])-np.vdot(adjoint, x[:, 1]))
    scale = max(np.linalg.norm(x[:, 0])*np.linalg.norm(y[:, 1]), np.finfo(float).tiny)
    identities = dict(transpose=float(bilinear/scale), adjoint=float(hermitian/scale))
    forward, transpose = [], []
    for _ in range(3):
        start = time.perf_counter(); op.matmat(x[:, :width]); forward.append(time.perf_counter()-start)
        start = time.perf_counter(); op.transpose_matmat(x[:, :width]); transpose.append(time.perf_counter()-start)
    # Compare batched versus scalar output independently of FMM truncation.
    scalar = op.matvec(x[:, 0]); batch = op.matmat(x[:, :width])[:, 0]
    batch_error = float(np.linalg.norm(scalar-batch)/max(np.linalg.norm(scalar), np.finfo(float).tiny))
    record = dict(operator=spec, batch_width=width, dimension=n,
        assembly_seconds=assembly, direct_selected_row_errors=errors,
        transpose_adjoint_identity_errors=identities, batch_scalar_relative_error=batch_error,
        first_forward_seconds=forward[0], first_transpose_seconds=transpose[0],
        warmed_forward_seconds=statistics.median(forward[1:]),
        warmed_transpose_seconds=statistics.median(transpose[1:]),
        sampling_seconds_per_pair=(statistics.median(forward[1:])+statistics.median(transpose[1:]))/width,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        cpu_budget=int(os.environ['RSRS_CPU_BUDGET']),
        reference='32 independent direct quadrature rows, two complex probes',
        limitation='sampled same-quadrature operator check; not a certified norm or discretization-error bound')
    write(output, record); print('[fmm-calibration]', json.dumps(record), flush=True)


def doubled_mesh(root, case):
    import numpy as np
    from rsrs_experiments.geometries import read_msh2, write_msh2, limit_edge_lengths, validate_surface
    source = Path(case['operator']['parameters']['grid'])
    k = 2*case['operator']['parameters']['kappa']; target = root/'geometry/f16wt-double-k-ppwl40.msh'
    target.parent.mkdir(parents=True, exist_ok=True)
    report_path = target.with_suffix('.mesh.json')
    if target.is_file() and report_path.is_file():
        report = read(report_path)
        if report['mesh_sha256'] != hashlib.sha256(target.read_bytes()).hexdigest():
            raise ValueError('existing calibration mesh checksum differs')
        return target, report
    vertices, triangles, domains, entities = read_msh2(source)
    base = validate_surface(vertices, triangles)
    vertices, triangles, domains, entities, rounds = limit_edge_lengths(vertices, triangles, domains, entities, 2*np.pi/(k*40))
    report = validate_surface(vertices, triangles, wavenumber=k)
    report.update(request=dict(geometry='f16wt', wavenumber=k, requested_ppwl=40),
        base_mesh=str(source), base_mesh_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        refinement_rounds=rounds, refinement='conforming subdivision of the original F16wt linear surface',
        orientation='inherited unchanged, closed manifold and positive signed volume revalidated',
        base_surface=base)
    write_msh2(target, vertices, triangles, domains, entities)
    report['mesh_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest(); write(report_path, report)
    return target, report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    args=parser.parse_args()
    if args.worker: return worker(args.worker)
    root=Path(os.environ['RSRS_REFRESH_ROOT']); folder=root/'calibration'
    previous=Path(os.environ['RSRS_PREVIOUS_ROOT'])
    base=read(previous/'experiments/f16wt-tolerances-depth7/bundle.json')['cases'][0]
    mesh, geometry=doubled_mesh(folder, base)
    print('[geometry]', json.dumps(geometry), flush=True)
    configurations=[('kifmm-p10-n4',dict(fmm_backend='kifmm',expansion_order=10,ncrit=4)),
        ('kifmm-p12-n4',dict(fmm_backend='kifmm',expansion_order=12,ncrit=4)),
        ('kifmm-p12-n16',dict(fmm_backend='kifmm',expansion_order=12,ncrit=16)),
        ('kifmm-p14-n4',dict(fmm_backend='kifmm',expansion_order=14,ncrit=4))]
    configurations += [('tetraleaf-'+str(tol),dict(fmm_backend='tetraleaf',tetraleaf_tolerance=tol,
        tetraleaf_threads=64,tetraleaf_leaf_size=0)) for tol in (1e-8,1e-10,1e-12)]
    records=[]
    for name, parameters in configurations:
        for width in (1,3,6):
            spec=copy.deepcopy(base['operator']); spec['parameters'].update(parameters,grid=str(mesh),kappa=geometry['wavenumber'],fmm_batch_size=width)
            case=folder/(name+'-batch'+str(width)+'.json'); output=case.with_suffix('.result.json')
            write(case,dict(operator=spec,batch_width=width,output=str(output),reference=str(folder/'direct-reference.npz')))
            if not output.is_file():
                with case.with_suffix('.log').open('a') as log:
                    p=subprocess.run(['ccc_mprun','-n','1',sys.executable,'-u',__file__,'--worker',str(case)],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                if p.returncode:
                    write(case.with_suffix('.failed.json'),dict(returncode=p.returncode));break
            result=read(output);records.append(result)
            # Measurement reports grow; immutable case files do not.
            (folder/'measurements-latest.json').write_text(json.dumps(records,indent=2)+'\n')
            errors=result['direct_selected_row_errors']
            valid=max(result['transpose_adjoint_identity_errors'].values())<=1e-10 and result['batch_scalar_relative_error']<=1e-10
            if not valid or max(errors.values())>1e-8:break
    selections={}
    for role,gate in [('sampling',1e-8),('target',1e-10)]:
        eligible=[r for r in records if max(r['direct_selected_row_errors'].values())<=gate
            and max(r['transpose_adjoint_identity_errors'].values())<=1e-10
            and r['batch_scalar_relative_error']<=1e-10 and r['peak_rss_bytes']<160*2**30]
        if eligible:
            selections[role]=min(eligible,key=lambda r:r['sampling_seconds_per_pair'])
    write(folder/'selection.json',dict(gates=dict(sampling=1e-8,target=1e-10),selections=selections,
        defaults_changed=False,full_double_frequency_rsrs_started=False,geometry=geometry))
    if len(selections)!=2:raise RuntimeError('no backend passed one or both accuracy gates; defaults unchanged')
    print('[calibration] complete; no full double-frequency sampling started',flush=True)


if __name__=='__main__': main()
