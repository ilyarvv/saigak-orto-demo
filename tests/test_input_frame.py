"""Rotation and STL-order invariance of the intrinsic prediction frame."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.atlas_model import installed_path, predict, read_model
from saigak_orto.geometry import Mesh, snap_to_surface
from saigak_orto.input_frame import canonicalize_mesh
from saigak_orto.reference_head.matching import POSE_TEMPLATE, TEMPLATES_DIR
from saigak_orto.reference_head.surface import read_template


def _reference():
    source = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    return Mesh(source.vertices, source.faces)


def _reexport(mesh, rotation, translation, *, float32):
    rng = np.random.default_rng(23)
    order = rng.permutation(len(mesh.vertices))
    inverse = np.empty(len(order), dtype=int)
    inverse[order] = np.arange(len(order))
    faces = inverse[mesh.faces]
    faces = np.roll(faces, 1, axis=1)
    faces = faces[rng.permutation(len(faces))]
    vertices = mesh.vertices[order] @ rotation.T + translation
    if float32:
        vertices = vertices.astype(np.float32).astype(float)
    return Mesh(vertices, faces)


@pytest.mark.parametrize("factor", [.001, 1., 1000.])
def test_canonical_mesh_is_topologically_stable_after_exact_rigid_reexport(factor):
    mesh = _reference()
    rotation = Rotation.from_euler("xyz", [48, 22, -61], degrees=True).as_matrix()
    translation = np.array([30., -70., 110.])
    scaled = Mesh(mesh.vertices * factor, mesh.faces)
    moved = _reexport(scaled, rotation, translation, float32=False)
    canonical, frame = canonicalize_mesh(mesh)
    second, moved_frame = canonicalize_mesh(moved)
    np.testing.assert_array_equal(canonical.faces, second.faces)
    np.testing.assert_allclose(canonical.vertices, second.vertices / factor, atol=2e-8)
    np.testing.assert_allclose(moved_frame.axes, rotation @ frame.axes, atol=1e-9)
    np.testing.assert_allclose(frame.to_world(frame.to_canonical(mesh.vertices)), mesh.vertices, atol=1e-12)


def test_public_predictions_survive_float32_reexport_and_restore_to_source_surface():
    mesh = _reference()
    rotation = Rotation.from_euler("xyz", [48, 22, -61], degrees=True).as_matrix()
    translation = np.array([30., -70., 110.])
    moved = _reexport(mesh, rotation, translation, float32=True)
    model = read_model(installed_path())
    baseline = predict(mesh, model)
    transformed = predict(moved, model)
    assert set(baseline.points) == set(transformed.points) == {"Se", "TrL", "TrR"}
    for name, point in baseline.points.items():
        assert np.linalg.norm(point - snap_to_surface(mesh, point)) < 1e-4
        assert np.linalg.norm(transformed.points[name] - snap_to_surface(moved, transformed.points[name])) < 1e-4
        assert np.linalg.norm(transformed.points[name] - (point @ rotation.T + translation)) < .05
    assert baseline.orientation and transformed.orientation
    for axis in ("left", "anterior", "superior"):
        np.testing.assert_allclose(transformed.orientation[axis],
                                   rotation @ baseline.orientation[axis], atol=1e-3)
