"""Analytical and viewer checks for the exploratory bilateral surface map."""

import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.asymmetry import compute_asymmetry_map
from saigak_orto.geometry import Mesh


def head_mesh(*, bulge=False, hole=False, ear=False):
    # Closed ellipsoid with exact Se/TrL/TrR vertex landmarks at z=0.
    levels = np.linspace(-85., 85., 35)
    azimuth = np.linspace(0., 2 * np.pi, 96, endpoint=False)
    vertices = []
    for z in levels:
        radius = np.sqrt(1 - (z / 90.) ** 2)
        for phi in azimuth:
            x, y = 80 * radius * np.cos(phi), 100 * radius * np.sin(phi)
            if bulge and x < 0 and y > 10 and z > 15:
                x -= 5 * np.exp(-((y - 40) / 35) ** 2 - ((z - 45) / 30) ** 2)
            if ear and x < -50 and abs(y) < 20 and 0 < z < 25:
                x -= 18 * np.exp(-(y / 15) ** 2 - ((z - 10) / 10) ** 2)
            vertices.append((x, y, z))
    vertices.extend(((0, 0, -90), (0, 0, 90)))
    faces = []
    n = len(azimuth)
    for ring in range(len(levels) - 1):
        for j in range(n):
            a, b = ring * n + j, ring * n + (j + 1) % n
            c, d = (ring + 1) * n + j, (ring + 1) * n + (j + 1) % n
            faces.extend(((a, b, c), (b, d, c)))
    for j in range(n):
        faces.append((len(vertices) - 2, (j + 1) % n, j))
        a = (len(levels) - 1) * n
        faces.append((len(vertices) - 1, a + j, a + (j + 1) % n))
    vertices, faces = np.asarray(vertices), np.asarray(faces, dtype=np.int64)
    if hole:
        center = vertices[faces].mean(axis=1)
        faces = faces[~((center[:, 0] < -10) & (center[:, 1] > 20) &
                        (center[:, 1] < 65) & (center[:, 2] > 35) & (center[:, 2] < 65))]
    marks = {"Se": vertices[17 * n + 24], "TrL": vertices[17 * n + 48],
             "TrR": vertices[17 * n]}
    return Mesh(vertices, faces), marks


def test_symmetric_head_is_zero_and_coverage_is_a_fraction():
    mesh, marks = head_mesh()
    result = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    assert 0 < result.coverage <= 1
    assert all(0 <= value <= 1 for value in result.region_coverage.values())
    assert result.valid.sum() > 100
    assert np.nanmax(np.abs(result.values_mm)) < 1e-8
    assert np.isnan(result.values_mm[~result.valid]).all()


def test_local_left_bulge_has_opposite_signed_map_on_each_side():
    mesh, marks = head_mesh(bulge=True)
    result = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    local = (mesh.vertices - result.frame.origin) @ np.column_stack(
        (result.frame.left, result.frame.anterior, result.frame.superior))
    front = (local[:, 1] > 25) & (local[:, 2] > 25) & (local[:, 2] < 65)
    left = result.valid & front & (local[:, 0] > 0)
    right = result.valid & front & (local[:, 0] < 0)
    assert left.sum() > 5 and right.sum() > 5
    assert np.nanmax(result.values_mm[left]) > 1.
    assert np.nanmin(result.values_mm[right]) < -1.
    assert np.array_equal(result.region_masks["frontal"], result.valid & (local[:, 1] >= 0))


def test_missing_skin_lowers_coverage_and_is_not_filled():
    mesh, marks = head_mesh(hole=True)
    complete, complete_marks = head_mesh()
    result = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    reference = compute_asymmetry_map(complete, complete_marks, 1., grid_mm=3.)
    assert result.coverage < reference.coverage
    assert result.region_coverage["frontal"] < reference.region_coverage["frontal"]
    assert result.valid.sum() < reference.valid.sum()


def test_low_lateral_ear_protrusion_is_outside_scalp_roi():
    mesh, marks = head_mesh(ear=True)
    result = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    local = (mesh.vertices - result.frame.origin) @ np.column_stack(
        (result.frame.left, result.frame.anterior, result.frame.superior))
    ear = (local[:, 0] > 50) & (np.abs(local[:, 1]) < 20) & (local[:, 2] > 0) & (local[:, 2] < 25)
    assert ear.any()
    assert not result.valid[ear].any()


def test_rigid_motion_and_unit_changes_preserve_map():
    mesh, marks = head_mesh(bulge=True)
    expected = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    rotation = Rotation.from_euler("xyz", [31, -24, 67], degrees=True).as_matrix()
    transform = lambda xyz: np.asarray(xyz) @ rotation.T * 4 + np.array([37., -51., 18.])
    moved = Mesh(transform(mesh.vertices), mesh.faces)
    moved_marks = {key: transform(point) for key, point in marks.items()}
    actual = compute_asymmetry_map(moved, moved_marks, .25, grid_mm=3.)
    assert actual.coverage == pytest.approx(expected.coverage, abs=1e-8)
    assert np.array_equal(actual.valid, expected.valid)
    np.testing.assert_allclose(actual.values_mm[actual.valid], expected.values_mm[expected.valid], atol=1e-7)


def test_viewer_map_layer_and_region_switch_leave_pickable_skin():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from saigak_orto.viewer import SurfaceView

    application = QApplication.instance() or QApplication([])
    mesh, marks = head_mesh(bulge=True)
    result = compute_asymmetry_map(mesh, marks, 1., grid_mm=3.)
    view = SurfaceView()
    view.set_mesh(mesh)
    view.set_asymmetry_map(result, region="all")
    assert view.asymmetry_actor is not None
    assert view.asymmetry_actor.GetPickable() == 0
    assert view.surface.GetPickable() == 1
    assert view.asymmetry_legend.GetVisibility() == 1
    full_cells = view.asymmetry_actor.GetMapper().GetInput().GetNumberOfCells()
    view.set_asymmetry_map(result, region="frontal")
    assert 0 < view.asymmetry_actor.GetMapper().GetInput().GetNumberOfCells() < full_cells
    view.set_asymmetry_visible(False)
    assert view.asymmetry_actor.GetVisibility() == 0
    assert view.asymmetry_legend.GetVisibility() == 0
    view.set_mesh(mesh)
    assert view.asymmetry_actor is None and view.asymmetry_result is None
    view.close()
    del application
