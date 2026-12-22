from types import SimpleNamespace
import numpy as np
from rsrs_experiments.scattering import _evaluate_potential_tiles


def test_potential_tiles_match_untiled_complex_evaluation_and_bound_allocations():
    calls=[]
    weights=np.arange(15).reshape(5,3)+1j
    points=np.arange(33,dtype=float).reshape(11,3)/10
    coefficients=np.arange(20).reshape(5,4)+.5j
    class Potential:
        def __init__(self,matrix): self.matrix=matrix
        def __mul__(self,function): return self.matrix@function
    def single_layer(space,coordinates,k):
        calls.append(coordinates.shape[1])
        return Potential(coordinates.T@weights.T)
    api=SimpleNamespace(GridFunction=lambda space,coefficients:coefficients,
        operators=SimpleNamespace(potential=SimpleNamespace(helmholtz=SimpleNamespace(single_layer=single_layer))))
    actual=_evaluate_potential_tiles(api,None,points,1.7,coefficients,3)
    np.testing.assert_allclose(actual,-points@weights.T@coefficients)
    assert calls==[3,3,3,2]


def test_potential_checkpoint_reuses_completed_tiles_and_rejects_changed_data(tmp_path):
    import pytest
    calls = []
    points = np.arange(18, dtype=float).reshape(6,3)
    coefficients = np.array([[1+2j, 3-1j]])
    class Potential:
        def __init__(self, coordinates): self.coordinates = coordinates
        def __mul__(self, function): return self.coordinates.sum(axis=0)*function[0]
    def single_layer(space, coordinates, k):
        calls.append(coordinates.shape[1])
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        return Potential(coordinates)
    api = SimpleNamespace(GridFunction=lambda space,coefficients: coefficients,
        operators=SimpleNamespace(potential=SimpleNamespace(helmholtz=SimpleNamespace(single_layer=single_layer))))
    with pytest.raises(RuntimeError, match="interruption"):
        _evaluate_potential_tiles(api,None,points,1.7,coefficients,2,tmp_path)
    actual = _evaluate_potential_tiles(api,None,points,1.7,coefficients,2,tmp_path)
    np.testing.assert_allclose(actual, -points.sum(axis=1)[:,None]*coefficients)
    assert calls == [2,2,2,2]
    _evaluate_potential_tiles(api,None,points,1.7,coefficients,2,tmp_path)
    assert calls == [2,2,2,2]
    with pytest.raises(ValueError, match="does not match"):
        _evaluate_potential_tiles(api,None,points,1.8,coefficients,2,tmp_path)
