"""Independent geometry checks for published regional volume definitions."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.geometry import GeometryError, Mesh
from saigak_orto.regional_volumes import measure_regions


def _box():
    outline = np.array([[-3., -4.], [3., -4.], [3., 4.], [-3., 4.]])
    vertices = np.vstack([np.column_stack((outline, np.full(4, z))) for z in (1., -10.)])
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, j, j+4), (i, j+4, i+4)))
    faces.extend(((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)))
    points = {"Se": np.array([1., 4., 0.]), "TrL": np.array([3., 0., 0.]),
              "TrR": np.array([-3., 0., 0.])}
    return Mesh(vertices, np.array(faces)), points


def _clip(poly, normal):
    """Independent planar half-space clip for analytic prism cross-sections."""
    result = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        da, db = float(a @ normal), float(b @ normal)
        if da >= 0:
            result.append(a)
        if (da < 0 <= db) or (db < 0 <= da):
            result.append(a + da / (da - db) * (b - a))
    return np.array(result)


def _area(poly):
    return abs(np.dot(poly[:, 0], np.roll(poly[:, 1], -1)) -
               np.dot(poly[:, 1], np.roll(poly[:, 0], -1))) / 2


def test_off_midline_sellion_uses_publication_y_axis_and_survives_rotations():
    mesh, points = _box()
    y = np.array([1., 4.]) / np.sqrt(17.)
    x = np.array([4., -1.]) / np.sqrt(17.)
    footprint = mesh.vertices[:4, :2]
    expected = {}
    for name, sx, sy in (("Q1", 1, 1), ("Q2", -1, 1), ("Q3", -1, -1), ("Q4", 1, -1)):
        expected[name] = _area(_clip(_clip(footprint, sx*x), sy*y)) * 6 / 1000
    result = measure_regions(mesh, points, 1.)
    assert result.volumes_ml == pytest.approx(expected, abs=1e-12)
    assert sum(result.volumes_ml.values()) == pytest.approx(.288)
    assert result.asr_pct == pytest.approx(100 * min(expected['Q1'], expected['Q2']) / max(expected['Q1'], expected['Q2']))
    assert result.asr_pct < 100
    assert result.psr_pct == pytest.approx(result.asr_pct)
    for angles in ([48, 83, -95], [-74, 107, 21]):
        rot = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        move = lambda a: (np.asarray(a) @ rot.T + [71., -29., 12.]) / 10
        faces = mesh.faces.copy()
        faces[::2] = faces[::2, ::-1]
        changed = measure_regions(Mesh(move(mesh.vertices), faces),
                                  {key: move(point) for key, point in points.items()}, 10.)
        assert changed.volumes_ml == pytest.approx(expected, abs=1e-10)
    # A mirrored file coordinate system must not exchange patient-side labels.
    reflect = np.diag([-1., 1., 1.])
    mirrored = measure_regions(Mesh(mesh.vertices @ reflect, mesh.faces),
                               {key: point @ reflect for key, point in points.items()}, 1.)
    assert mirrored.volumes_ml == pytest.approx(expected, abs=1e-12)


def test_open_lower_boundary_is_allowed_but_open_vault_and_nonmanifold_reject():
    mesh, points = _box()
    baseline = measure_regions(mesh, points, 1.)
    # Explicitly select the cap at z=1, below the measured slab.
    keep = ~np.all(mesh.vertices[mesh.faces, 2] == 1., axis=1)
    lower_open = Mesh(mesh.vertices, mesh.faces[keep])
    assert measure_regions(lower_open, points, 1.).volumes_ml == pytest.approx(baseline.volumes_ml)
    crown_open = Mesh(mesh.vertices, mesh.faces[~np.all(mesh.vertices[mesh.faces, 2] == -10., axis=1)])
    with pytest.raises(GeometryError, match="открыта"):
        measure_regions(crown_open, points, 1.)
    side_open = Mesh(mesh.vertices, np.delete(mesh.faces, 0, axis=0))
    with pytest.raises(GeometryError, match="открыта"):
        measure_regions(side_open, points, 1.)
    nonmanifold = Mesh(mesh.vertices, np.vstack((mesh.faces, mesh.faces[0])))
    with pytest.raises(GeometryError, match="Немногообразная"):
        measure_regions(nonmanifold, points, 1.)
