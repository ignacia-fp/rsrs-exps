"""Validate physical-adjoint multiplication order independently of BEM/FMM."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/inlet_rsrs"))
import numpy as np
from scipy.sparse import csc_matrix
from inlet_rsrs_operator import strong_preconditioners


def test_mass_adjoint_preconditioners_and_euclidean_adjoint_actions():
    rng=np.random.default_rng(391)
    b=rng.normal(size=(12,12))+1j*rng.normal(size=(12,12));b+=5*np.eye(12)
    r=rng.normal(size=(12,12))+1j*rng.normal(size=(12,12))
    mass=r.conj().T@r+np.eye(12)
    class Factors:
        def matmat(self,x,*,inverse,adjoint):
            assert inverse
            return np.linalg.solve(b.conj().T if adjoint else b,x)
    forward,adjoint=strong_preconditioners(Factors(),csc_matrix(mass))
    x=rng.normal(size=(12,3))+1j*rng.normal(size=(12,3))
    np.testing.assert_allclose(forward@np.linalg.solve(mass,b@x),x,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(adjoint@np.linalg.solve(mass,b.conj().T@x),x,rtol=1e-12,atol=1e-12)
    for operator in (forward,adjoint):
        np.testing.assert_allclose(np.vdot(x[:,0],operator@x[:,1]),
            np.vdot(operator.rmatvec(x[:,0]),x[:,1]),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(operator.rmatmat(x),np.column_stack([operator.rmatvec(x[:,j]) for j in range(3)]))
    # A Euclidean conjugate transpose is not the physical-adjoint preconditioner.
    assert np.linalg.norm(adjoint@x-forward.rmatmat(x))>1e-2
