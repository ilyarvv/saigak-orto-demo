"""Synthetic checks: these do not establish anatomical landmark accuracy."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.atlas_pose import _cap_directions, pose_candidates
from saigak_orto.demo import phantom
from saigak_orto.geometry import GeometryError, Mesh


def test_candidate_contract_and_similarity_equivariance():
    vertices, faces, _ = phantom()
    baseline = pose_candidates(Mesh(vertices, faces))
    rotation = Rotation.from_rotvec([.63, -.81, .27]).as_matrix()
    translation = np.array([123., -711., 32.])
    factor = 2.7
    transformed = pose_candidates(Mesh(factor * vertices @ rotation.T + translation, faces))
    assert 2 <= len(baseline) <= 24
    assert len(baseline) == len(transformed)
    assert all(a.prior >= b.prior for a, b in zip(baseline, baseline[1:]))
    for original, moved in zip(baseline, transformed):
        np.testing.assert_allclose(original.axes.T @ original.axes, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.cross(original.axes[:, 1], original.axes[:, 0]),
                                   original.axes[:, 2], atol=1e-12)
        np.testing.assert_allclose(moved.origin, factor * rotation @ original.origin + translation, atol=1e-8)
        assert moved.scale == pytest.approx(factor * original.scale, rel=1e-10)
        np.testing.assert_allclose(moved.axes, rotation @ original.axes, atol=1e-8)
        assert moved.prior == pytest.approx(original.prior, abs=1e-9)
        assert moved.strong == original.strong
        assert -1 <= original.prior <= 1


def test_sphere_has_no_strong_anatomical_pose():
    rng = np.random.default_rng(13)
    vertices = rng.normal(size=(4000, 3))
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    candidates = pose_candidates(SimpleNamespace(vertices=vertices))
    assert candidates
    assert not any(candidate.strong for candidate in candidates)


def test_no_plane_keeps_both_anterior_and_superior_alternatives():
    vertices, faces, _ = phantom()
    candidates = pose_candidates(Mesh(vertices, faces))
    first = candidates[0]
    assert any(candidate.axes[:, 1] @ first.axes[:, 1] < 0 for candidate in candidates)
    assert any(candidate.axes[:, 2] @ first.axes[:, 2] < 0 for candidate in candidates)


def test_actual_supporting_cap_detected_but_boundary_is_not_a_cap():
    # Wide box base with a taller domed synthetic shell. The bottom is tiled,
    # so detection cannot depend on the largest triangle's normal.
    n = 14
    x, y = np.meshgrid(np.linspace(-.8, .8, n), np.linspace(-.9, .9, n))
    base = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -1.)))
    faces = []
    for row in range(n - 1):
        for column in range(n - 1):
            a = row * n + column
            faces.extend(((a, a + 1, a + n), (a + 1, a + n + 1, a + n)))
    # Additional points provide head extent on the supporting side.
    points = np.vstack((base, base + [0, 0, 2.3]))
    cap = _cap_directions(points, np.asarray(faces))
    assert len(cap) == 1
    np.testing.assert_allclose(cap[0], [0, 0, 1], atol=1e-12)
    vertices, shell_faces, _ = phantom()
    shell_faces = shell_faces[np.all(vertices[shell_faces, 1] < 60, axis=1)]
    # Removing anterior triangles creates an opening, not planar faces.
    assert _cap_directions(vertices / 100, shell_faces) == []


@pytest.mark.parametrize("vertices", [np.zeros((100, 3)), np.ones((10, 3)),
                                     np.full((100, 3), np.nan)])
def test_invalid_shapes_fail_cleanly(vertices):
    with pytest.raises(GeometryError):
        pose_candidates(SimpleNamespace(vertices=vertices))
