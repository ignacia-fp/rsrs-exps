import numpy as np
import pytest

from rsrs_experiments.geometries import (
    available_geometries, geometry_source, limit_edge_lengths,
    read_msh2, validate_surface, write_msh2,
)


def tetrahedron():
    return (np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float),
            np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]], dtype=np.int64))


def test_legacy_and_tail_geometry_are_distinct_and_packaged():
    assert available_geometries() == ("f16", "f16wt")
    original, tail = geometry_source("f16", 0.2), geometry_source("f16wt", 0.2)
    assert original != tail
    assert "cl = 0.20000000000000001;" in original
    assert "cl = 0.20000000000000001;" in tail
    assert "Restored upstream surfaces" in tail
    assert "DefineConstant[cl" not in tail


def test_conforming_refinement_preserves_closed_surface_volume_and_domains(tmp_path):
    vertices, triangles = tetrahedron()
    original = validate_surface(vertices, triangles)
    domains, entities = np.arange(4)+11, np.arange(4)+21
    v, t, d, e, rounds = limit_edge_lengths(vertices, triangles, domains, entities, 0.3)
    report = validate_surface(v, t, wavenumber=2.0)
    assert rounds > 0 and len(t) > len(triangles)
    assert report["maximum_edge"] <= 0.3*(1+1e-12)
    assert report["signed_volume"] == pytest.approx(original["signed_volume"], rel=1e-12)
    assert report["surface_area"] == pytest.approx(original["surface_area"], rel=1e-12)
    assert set(d) == set(domains) and set(e) == set(entities)
    path = tmp_path / "tetrahedron.msh"
    write_msh2(path, v, t, d, e)
    for expected, actual in zip((v,t,d,e), read_msh2(path)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("maximum", [1.1, 0.95, 0.8])
def test_one_two_and_three_marked_edges_keep_orientation_and_area(maximum):
    v = np.array([[0,0,0], [1.3,0,0], [.2,.9,0]], dtype=float)
    t = np.array([[0,1,2]])
    v, t, _, _, _ = limit_edge_lengths(v, t, np.array([1]), np.array([2]), maximum)
    normals = np.cross(v[t[:,1]]-v[t[:,0]], v[t[:,2]]-v[t[:,0]])
    assert np.all(normals[:,2] > 0)
    assert normals[:,2].sum()/2 == pytest.approx(1.3*.9/2)


@pytest.mark.parametrize("problem", ["inward", "flipped_face", "open", "duplicate"])
def test_invalid_oriented_surfaces_are_rejected(problem):
    v,t = tetrahedron()
    if problem == "inward": t = t[:,[0,2,1]]
    elif problem == "flipped_face": t[0] = t[0,[0,2,1]]
    elif problem == "open": t = t[:-1]
    else: t = np.vstack([t,t[0]])
    with pytest.raises(ValueError): validate_surface(v,t)
