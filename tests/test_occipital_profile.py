"""Posterior suggestions are observed geometry, not clinical landmarks."""

import numpy as np
from scipy.spatial.transform import Rotation

from saigak_orto.demo import make_auto_case
from saigak_orto.geometry import Frame, Mesh, anatomical_frame, load_stl, measure, snap_to_surface
from saigak_orto.occipital_profile import propose_posterior_points


def _case(tmp_path):
    path, landmarks = make_auto_case(tmp_path)
    mesh = load_stl(path)
    return mesh, landmarks, anatomical_frame(landmarks)


def test_synthetic_posterior_proposals_are_on_measured_skin_and_close_sections(tmp_path):
    mesh, landmarks, frame = _case(tmp_path)
    points = propose_posterior_points(mesh, frame)
    assert set(points) == {"occiput", "above"}
    for point in points.values():
        assert np.linalg.norm(point - snap_to_surface(mesh, point)) < 1e-7
        assert (point - frame.origin) @ frame.anterior < 0
    assert (points["above"] - points["occiput"]) @ frame.superior > 10

    through = measure(mesh, landmarks, 1, section_mode="through", occiput=points["occiput"])
    above = measure(mesh, landmarks, 1, section_mode="above", **points)
    assert through.values["length_mm"] > 0
    assert above.values["length_mm"] > 0
    assert abs(through.values["length_mm"] - above.values["length_mm"]) > 1


def test_proposals_are_rigid_motion_equivariant(tmp_path):
    mesh, _, frame = _case(tmp_path)
    expected = propose_posterior_points(mesh, frame)
    rotation = Rotation.from_euler("xyz", [27, -37, 61], degrees=True).as_matrix()
    offset = np.array([80., -45., 29.])
    moved = Mesh(mesh.vertices @ rotation.T + offset, mesh.faces)
    moved_frame = Frame(frame.origin @ rotation.T + offset,
                        frame.left @ rotation.T, frame.anterior @ rotation.T,
                        frame.superior @ rotation.T)
    actual = propose_posterior_points(moved, moved_frame)
    assert set(actual) == set(expected)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name] @ rotation.T + offset, atol=1e-6)


def test_manual_occiput_keeps_its_meridian_and_high_pick_abstains(tmp_path):
    mesh, _, frame = _case(tmp_path)
    automatic = propose_posterior_points(mesh, frame)
    local = (mesh.vertices - frame.origin) @ np.column_stack(
        (frame.left, frame.anterior, frame.superior))
    automatic_height = (automatic["occiput"] - frame.origin) @ frame.superior
    nearby = np.flatnonzero((local[:, 1] < -40) & (np.abs(local[:, 0] - 10) < 2))
    manual = mesh.vertices[nearby[np.argmin(np.abs(local[nearby, 2] - automatic_height))]]
    proposed = propose_posterior_points(mesh, frame, occiput=manual)
    np.testing.assert_array_equal(proposed["occiput"], manual)
    assert "above" in proposed
    assert abs((proposed["above"] - manual) @ frame.left) < 1e-7
    assert (proposed["above"] - manual) @ frame.superior > 0

    height = local[:, 2].max()
    candidates = np.flatnonzero((local[:, 1] < -20) & (np.abs(local[:, 0]) < 3) &
                                (local[:, 2] > .80 * height))
    high = mesh.vertices[candidates[np.argmin(np.abs(local[candidates, 2] - .85 * height))]]
    high_result = propose_posterior_points(mesh, frame, occiput=high)
    assert set(high_result) == {"occiput"}
    np.testing.assert_array_equal(high_result["occiput"], high)


def test_missing_posterior_surface_and_invalid_manual_point_abstain(tmp_path):
    mesh, _, frame = _case(tmp_path)
    assert propose_posterior_points(mesh, frame, occiput=[0, -200, 0]) == {}
    # Preserve the same vertices but remove posterior facets: vertex extrema
    # cannot masquerade as an observed sagittal skin outline.
    keep = mesh.vertices[mesh.faces].mean(axis=1) @ frame.anterior >= 0
    missing = Mesh(mesh.vertices, mesh.faces[keep])
    assert propose_posterior_points(missing, frame) == {}

