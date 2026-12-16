"""Face configuration checks on generated geometry, not patient accuracy tests."""
import numpy as np

from saigak_orto.atlas_pose import PoseCandidate
from saigak_orto.demo import anatomical_phantom
from saigak_orto.face_context import find_face_context
from saigak_orto.geometry import Mesh


CANONICAL = np.diag([-1., 1., 1.])


def _pose(vertices, axes=CANONICAL):
    origin = vertices.mean(axis=0)
    scale = float(np.sqrt(np.var(vertices, axis=0).sum()))
    return PoseCandidate(origin, scale, axes, 0.)


def _ellipsoid(spike=False):
    heights, angles = np.meshgrid(np.linspace(-1.4, 1.4, 95),
                                  np.linspace(-np.pi, np.pi, 150, endpoint=False),
                                  indexing="ij")
    radius = np.sqrt(1 - (heights / 1.5) ** 2)
    x = 70 * radius * np.sin(angles)
    y = 85 * radius * np.cos(angles)
    if spike:
        y += 25 * np.exp(-((heights + .2) / .13) ** 2 - (angles / .13) ** 2)
    vertices = np.column_stack((x.ravel(), y.ravel(), (65 * heights).ravel()))
    return Mesh(vertices, np.empty((0, 3), dtype=int))


def test_missing_face_abstains():
    mesh = _ellipsoid()
    assert find_face_context(mesh, [_pose(mesh.vertices)]) == []


def test_spurious_nasal_protrusion_without_orbital_pair_abstains():
    mesh = _ellipsoid(spike=True)
    assert find_face_context(mesh, [_pose(mesh.vertices)]) == []


def test_anatomical_configuration_survives_rigid_transform():
    vertices, faces, _ = anatomical_phantom(resolution=90)
    first = find_face_context(Mesh(vertices, faces), [_pose(vertices)])
    assert first
    assert set(first[0].anchors) == {"nose_tip", "orbit_left", "orbit_right", "forehead"}
    assert first[0].orbital_left[0] < first[0].orbital_right[0]
    assert all(any(np.array_equal(anchor, vertex) for vertex in vertices)
               for anchor in first[0].anchors.values())
    angle = .65
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    translation = np.array([35., -90., 22.])
    moved = vertices @ rotation.T + translation
    second = find_face_context(Mesh(moved, faces), [_pose(moved, rotation @ CANONICAL)])
    assert second
    for name, anchor in first[0].anchors.items():
        np.testing.assert_allclose(second[0].anchors[name], anchor @ rotation.T + translation,
                                   atol=1e-7)
