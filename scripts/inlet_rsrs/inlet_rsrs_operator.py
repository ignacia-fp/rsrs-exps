"""Versioned adapter for the production full-P4 regularised Neumann operator."""
import gc
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_module(directory, source_hashes):
    directory=Path(directory)
    for name,expected in source_hashes.items():
        if digest(directory/name)!=expected:
            raise ValueError('production reference source differs: '+name)
    sys.path.insert(0,str(directory))
    return importlib.import_module('scan')


def p4_coordinates(space):
    """Map the actual oriented nodal local-to-global map, not triangle centres."""
    from bempp_cl.api.space.shapesets import _P4_MULTI_INDICES
    if space.identifier!='p4_continuous':raise ValueError('expected continuous nodal P4')
    vertices=space.grid.vertices.T
    triangles=space.grid.elements.T
    barycentric=np.asarray(_P4_MULTI_INDICES,dtype=float)/4
    local=np.einsum('tvq,lv->tlq',vertices[triangles],barycentric)
    indices=space.local2global
    active=np.asarray(space.local_multipliers)!=0
    points=np.full((space.global_dof_count,3),np.nan)
    for j in range(15):
        use=active[:,j];points[indices[use,j]]=local[use,j]
    if not np.isfinite(points).all():raise ValueError('P4 coordinates have unmapped DOFs')
    discrepancy=np.max(np.abs(points[indices[active]]-local[active]))
    if discrepancy>2e-12*max(1.,float(np.max(np.abs(vertices)))):
        raise ValueError('oriented P4 shared-node coordinates disagree')
    return points


class InletP4Weak:
    dtype=np.dtype(np.complex128)
    symmetric=False

    def __init__(self,manifest,kappa,reference_directory,source_hashes,*,
                 points_path=None,points_sha256=None,mesh_target=6.1,minimum_ppwl=6,
                 expected_dimension=None,native_library_sha256=None):
        self.manifest=Path(manifest);self.kappa=float(kappa)
        self.reference_directory=Path(reference_directory);self.source_hashes=source_hashes
        self.mesh_target=mesh_target;self.minimum_ppwl=minimum_ppwl
        self.family=None;self.weak=None
        if native_library_sha256:
            import os
            if digest(os.environ['BEMPP_TETRALEAF_LIBRARY'])!=native_library_sha256:
                raise ValueError('native Tetraleaf library differs from cache identity')
        if points_path:
            if digest(points_path)!=points_sha256:raise ValueError('P4 coordinate checksum differs')
            self.points=np.load(points_path)
        else:
            reference_module(self.reference_directory,source_hashes)
            from mesh_family import load_mesh,read_manifest
            import bempp_cl.api as api
            reference=read_manifest(self.manifest)['reference_k']
            mesh,actual,_=load_mesh(self.manifest,reference,mesh_target)
            if actual<minimum_ppwl or mesh['signedVolume']<=0:raise ValueError('invalid production mesh')
            space=api.function_space(mesh['grid'],'P',4,scatter=False)
            self.points=p4_coordinates(space)
        self.shape=(len(self.points),)*2
        if expected_dimension is not None and len(self.points)!=expected_dimension:
            raise ValueError('unexpected P4 dimension')

    def ensure_operator(self):
        if self.weak is None:
            scan=reference_module(self.reference_directory,self.source_hashes)
            if (scan.TOLERANCE,scan.BATCH_SIZE,scan.REGULAR,scan.SINGULAR)!=(1e-8,6,12,10):
                raise ValueError('production FMM/quadrature configuration changed')
            self.family=scan.P4Family(self.manifest,mesh_target=self.mesh_target,minimum_ppwl=self.minimum_ppwl)
            if self.family.p4.global_dof_count!=self.shape[0]:raise ValueError('operator/coordinate DOFs differ')
            self.weak=self.family.operator(self.kappa)
        return self.weak

    def matvec(self,x):return self.ensure_operator().matvec(x)
    def matmat(self,x):return self.ensure_operator().matmat(x)
    def transpose_matvec(self,x):return self.ensure_operator().rmatvec(np.asarray(x).conj()).conj()
    def transpose_matmat(self,x):return self.ensure_operator().rmatmat(np.asarray(x).conj()).conj()
    def aslinearoperator(self):return self.ensure_operator()
    def close(self):
        self.weak=None
        if self.family is not None:self.family.release_operator()
        self.family=None;gc.collect()


def create_operator(**parameters):return InletP4Weak(**parameters)


def strong_preconditioners(factors,mass):
    """Left preconditioners for M^-1 B and its physical-M adjoint M^-1 B^H.

    The physical adjoint preconditioner is P^-H M, not (P^-1 M)^H.
    Euclidean rmatvecs below use the opposite, correct multiplication order.
    """
    def panel(values,inverse_adjoint=False):
        values=np.asarray(values)
        return factors.matmat(values,inverse=True,adjoint=inverse_adjoint)
    def left(values,inverse_adjoint=False):
        values=np.asarray(values)
        if values.ndim==1:return panel((mass@values)[:,None],inverse_adjoint)[:,0]
        return panel(mass@values,inverse_adjoint)
    def euclidean_adjoint(values,inverse_adjoint=False):
        values=np.asarray(values)
        if values.ndim==1:return mass.conj().T@panel(values[:,None],not inverse_adjoint)[:,0]
        return mass.conj().T@panel(values,not inverse_adjoint)
    operators=[]
    for adjoint in (False,True):
        operators.append(LinearOperator(mass.shape,dtype=np.complex128,
            matvec=lambda x,a=adjoint:left(x,a),matmat=lambda x,a=adjoint:left(x,a),
            rmatvec=lambda x,a=adjoint:euclidean_adjoint(x,a),
            rmatmat=lambda x,a=adjoint:euclidean_adjoint(x,a)))
    return tuple(operators)
