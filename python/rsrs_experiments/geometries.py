"""Packaged aircraft geometries, wavelength-controlled meshes and orientation checks."""
from __future__ import annotations

from importlib.resources import files
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np


def available_geometries():
    return ("f16", "f16wt")


def geometry_source(name, h):
    if name not in available_geometries():
        raise ValueError(f"unknown geometry {name!r}")
    if not math.isfinite(h) or h <= 0:
        raise ValueError("mesh width must be finite and positive")
    source = files("rsrs_experiments").joinpath("geometry_data", name + ".geo").read_text()
    source, replacements = re.subn(r"^DefineConstant\[cl\s*=.*?;|^cl\s*=\s*[^;]+;",
                                    f"cl = {h:.17g};", source, count=1, flags=re.M)
    if replacements != 1:
        raise ValueError("geometry has no recognised mesh-size parameter")
    return source


def read_msh2(path):
    """Read the linear surface triangles emitted by our ASCII Gmsh invocation."""
    vertices, triangles, domains, entities = [], [], [], []
    with Path(path).open() as stream:
        for line in stream:
            if line.strip() == "$MeshFormat":
                if stream.readline().split()[:2] != ["2.2", "0"]:
                    raise ValueError("expected ASCII Gmsh 2.2")
            elif line.strip() == "$Nodes":
                count = int(stream.readline())
                ids = {}
                for index in range(count):
                    values = stream.readline().split()
                    ids[int(values[0])] = index
                    vertices.append([float(value) for value in values[1:4]])
            elif line.strip() == "$Elements":
                for _ in range(int(stream.readline())):
                    values = [int(value) for value in stream.readline().split()]
                    if values[1] != 2:
                        continue
                    tags = values[3:3 + values[2]]
                    triangles.append([ids[v] for v in values[3 + values[2]:]])
                    domains.append(tags[0] if tags else 1)
                    entities.append(tags[1] if len(tags) > 1 else 1)
    if not triangles:
        raise ValueError("mesh contains no linear triangles")
    return (np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int64),
            np.asarray(domains, dtype=np.int64), np.asarray(entities, dtype=np.int64))


def write_msh2(path, vertices, triangles, domains, entities):
    with Path(path).open("w") as out:
        out.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(vertices)}\n")
        for index, point in enumerate(vertices, 1):
            out.write(f"{index} {point[0]:.17g} {point[1]:.17g} {point[2]:.17g}\n")
        out.write(f"$EndNodes\n$Elements\n{len(triangles)}\n")
        for index, (face, domain, entity) in enumerate(zip(triangles, domains, entities), 1):
            a, b, c = face + 1
            out.write(f"{index} 2 2 {domain} {entity} {a} {b} {c}\n")
        out.write("$EndElements\n")


def limit_edge_lengths(vertices, triangles, domains, entities, maximum):
    """Conforming midpoint refinement; preserves the piecewise-linear surface.

    Every marked edge is split in both adjacent triangles. No independent
    projection, smoothing or normal reversal changes the input geometry.
    """
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("maximum edge length must be finite and positive")
    for iteration in range(32):
        directed = np.stack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=1)
        edges, inverse = np.unique(np.sort(directed.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
        long = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1) > maximum * (1 + 32*np.finfo(float).eps)
        if not np.any(long):
            return vertices, triangles, domains, entities, iteration
        midpoint = np.full(len(edges), -1, dtype=np.int64)
        midpoint[long] = len(vertices) + np.arange(np.count_nonzero(long))
        vertices = np.vstack([vertices, (vertices[edges[long, 0]] + vertices[edges[long, 1]])/2])
        mids = midpoint[inverse].reshape(-1, 3)
        result, parents = [], []
        for parent, (face, mid) in enumerate(zip(triangles, mids)):
            count = np.count_nonzero(mid >= 0)
            a, b, c = face
            ab, bc, ca = mid
            if count == 0:
                children = [(a, b, c)]
            elif count == 1:
                edge = int(np.flatnonzero(mid >= 0)[0])
                a, b, c = np.roll(face, -edge)
                m = mid[edge]
                children = [(a, m, c), (m, b, c)]
            elif count == 2:
                missing = int(np.flatnonzero(mid < 0)[0])
                offset = (missing + 1) % 3
                a, b, c = np.roll(face, -offset)
                ab, bc, _ = np.roll(mid, -offset)
                children = [(b, bc, ab)]
                if np.linalg.norm(vertices[a]-vertices[bc]) <= np.linalg.norm(vertices[ab]-vertices[c]):
                    children += [(a, ab, bc), (a, bc, c)]
                else:
                    children += [(a, ab, c), (ab, bc, c)]
            else:
                children = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            result.extend(children)
            parents.extend([parent]*len(children))
        triangles = np.asarray(result, dtype=np.int64)
        domains, entities = domains[parents], entities[parents]
    raise RuntimeError("edge refinement did not converge")


def validate_surface(vertices, triangles, *, wavenumber=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import ConvexHull, distance

    if not np.isfinite(vertices).all() or np.any(triangles < 0) or np.any(triangles >= len(vertices)):
        raise ValueError("invalid mesh coordinates or indices")
    if len(np.unique(np.sort(triangles, axis=1), axis=0)) != len(triangles):
        raise ValueError("duplicate triangles")
    directed = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(counts != 2):
        raise ValueError(f"surface is not closed and edge manifold: boundary={sum(counts==1)}, nonmanifold={sum(counts>2)}")
    directions = np.bincount(inverse, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    if np.any(directions):
        raise ValueError("adjacent triangle orientations disagree")
    incident = np.tile(np.arange(len(triangles)), 3)[np.argsort(inverse)].reshape(-1, 2)
    adjacency = coo_matrix((np.ones(len(incident)), (incident[:, 0], incident[:, 1])), shape=(len(triangles),)*2)
    components, labels = connected_components(adjacency, directed=False)
    if components != 1:
        raise ValueError(f"expected one connected aircraft surface, got {components}")
    links = [[] for _ in vertices]
    for a, b, c in triangles:
        links[a].append((b, c)); links[b].append((c, a)); links[c].append((a, b))
    for vertex, pairs in enumerate(links):
        if not pairs:
            continue
        neighbors = {}
        for a, b in pairs:
            neighbors.setdefault(a, []).append(b); neighbors.setdefault(b, []).append(a)
        if any(len(adjacent) != 2 for adjacent in neighbors.values()):
            raise ValueError(f"nonmanifold triangle fan at vertex {vertex}")
        remaining, todo = set(neighbors), [next(iter(neighbors))]
        while todo:
            value = todo.pop()
            if value in remaining:
                remaining.remove(value); todo.extend(neighbors[value])
        if remaining:
            raise ValueError(f"disconnected triangle fan at vertex {vertex}")
    points = vertices[triangles]
    cross = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    edge_vectors = points[:, [1, 2, 0]] - points[:, [0, 1, 2]]
    lengths = np.linalg.norm(edge_vectors, axis=2)
    if np.any(twice_area <= 16*np.finfo(float).eps*np.max(lengths, axis=1)**2):
        raise ValueError("degenerate triangles")
    center = vertices.mean(axis=0)
    p = points-center
    volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum()/6
    if volume <= 0:
        raise ValueError(f"surface is inward oriented: signed_volume={volume}")
    hull = vertices[ConvexHull(vertices).vertices]
    diameter = float(distance.pdist(hull).max())
    result = dict(vertices=len(vertices), triangles=len(triangles), dp0_unknowns=len(triangles),
                  connected_components=components, boundary_edges=0, nonmanifold_edges=0,
                  inconsistent_edges=0, vertex_fans_valid=True, signed_volume=float(volume),
                  surface_area=float(twice_area.sum()/2), diameter=diameter,
                  mean_edge=float(lengths.mean()), maximum_edge=float(lengths.max()),
                  normal_convention="outward", self_intersections_checked=False,
                  outward_normals_verified=False)
    if wavenumber is not None:
        wavelength = 2*math.pi/wavenumber
        result.update(wavenumber=wavenumber, wavelength=wavelength, kL=wavenumber*diameter,
                      mean_edge_ppwl=wavelength/result["mean_edge"], minimum_edge_ppwl=wavelength/result["maximum_edge"])
    return result


def generate_mesh(name, wavenumber, ppwl, output, *, intersection_checker=None, nominal_only=False):
    if not math.isfinite(wavenumber) or wavenumber <= 0 or not math.isfinite(ppwl) or ppwl <= 0:
        raise ValueError("wavenumber and PPWL must be finite and positive")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    h = 2*math.pi/(wavenumber*ppwl)
    source = geometry_source(name, h)
    request = dict(geometry=name, wavenumber=wavenumber, requested_ppwl=ppwl,
                   resolution_definition="nominal" if nominal_only else "maximum_edge",
                   geo_sha256=hashlib.sha256(source.encode()).hexdigest(), format_version=1)
    report_path = output.with_suffix(".mesh.json")
    if output.exists():
        if not report_path.exists():
            raise ValueError(f"refusing to overwrite an existing mesh without provenance: {output}")
        report = json.loads(report_path.read_text())
        if report["request"] != request or report["mesh_sha256"] != hashlib.sha256(output.read_bytes()).hexdigest():
            raise ValueError("existing mesh differs from the requested geometry or resolution")
        if intersection_checker and not report.get("outward_normals_verified"):
            raise ValueError("existing mesh lacks a complete normal-orientation check")
        return report
    geo = output.with_suffix(".geo")
    geo.write_text(source)
    raw = output.with_name(output.stem + ".gmsh.msh")
    command = ["gmsh", str(geo), "-2", "-format", "msh2", "-nt", "1", "-o", str(raw)]
    with output.with_suffix(".gmsh.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    vertices, triangles, domains, entities = read_msh2(raw)
    initial_triangles = len(triangles)
    rounds = 0
    if not nominal_only:
        vertices, triangles, domains, entities, rounds = limit_edge_lengths(vertices, triangles, domains, entities, h)
    report = validate_surface(vertices, triangles, wavenumber=wavenumber)
    report.update(request=request, nominal_width=h, initial_gmsh_triangles=initial_triangles,
                  refinement_rounds=rounds, refinement="conforming midpoint subdivision of the original linear surface")
    if intersection_checker:
        off = output.with_suffix(".off")
        with off.open("w") as stream:
            stream.write(f"OFF\n{len(vertices)} {len(triangles)} 0\n")
            np.savetxt(stream, vertices, fmt="%.17g")
            for a, b, c in triangles:
                stream.write(f"3 {a} {b} {c}\n")
        checked = subprocess.run([str(intersection_checker), str(off)], capture_output=True, text=True)
        if checked.returncode:
            raise ValueError(f"self-intersection validation failed: {checked.stdout} {checked.stderr}")
        result = json.loads(checked.stdout)
        if result["self_intersection_pairs"]:
            raise ValueError("surface contains self-intersections")
        report.update(self_intersections_checked=True, outward_normals_verified=True,
                      intersection_validation=result)
    write_msh2(output, vertices, triangles, domains, entities)
    report["mesh_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
