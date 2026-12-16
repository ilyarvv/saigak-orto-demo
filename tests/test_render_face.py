"""Offline numerical checks for the shaded-STL face evidence path."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto import render_face
from saigak_orto.atlas_pose import PoseCandidate, pose_candidates
from saigak_orto.geometry import Mesh, load_stl, snap_to_surface
from saigak_orto.render_face import MODEL, MODEL_SHA256, SIZE, detect_face, recover_face, _camera_direction, render_cpu, _pick
from saigak_orto.reference_head.matching import POSE_TEMPLATE, TEMPLATES_DIR
from saigak_orto.reference_head.surface import read_template


def _training_scan(number):
    path = Path(__file__).resolve().parents[2] / "сканы для обучения" / "Сканы голов для хакатона" / f"{number}.stl"
    if not path.is_file():
        pytest.skip("Optional private development scan is unavailable")
    return path


def test_bundled_model_is_original_redistributable_yunet():
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == MODEL_SHA256
    assert (MODEL.parent / "face_detection_yunet_LICENSE.txt").read_text(encoding="utf-8").startswith("MIT License")


def test_yunet_loads_from_cyrillic_path(tmp_path, monkeypatch):
    model = tmp_path / "Тест Дом" / MODEL.name
    model.parent.mkdir()
    model.write_bytes(MODEL.read_bytes())
    monkeypatch.setattr(render_face, "MODEL", model)
    detector = render_face._face_detector(0.5)
    assert detector.getInputSize() == (SIZE, SIZE)


def test_training_scan_has_multiview_surface_face_evidence():
    mesh = load_stl(_training_scan(1))
    candidates = detect_face(mesh, pose_candidates(mesh), max_poses=2)
    assert candidates
    result = candidates[0]
    assert result.evidence["view_count"] >= 2
    assert result.score >= .5
    assert set(result.anchors) == {"nose_tip", "orbit_left", "orbit_right", "mouth_left", "mouth_right"}
    for anchor in result.anchors.values():
        assert np.linalg.norm(anchor - snap_to_surface(mesh, anchor)) < 1e-4
    q = {key: (value - result.pose.origin) @ result.pose.axes / result.pose.scale
         for key, value in result.anchors.items()}
    assert q["orbit_left"][0] > q["orbit_right"][0]
    assert q["mouth_left"][0] > q["mouth_right"][0]
    assert min(q["orbit_left"][2], q["orbit_right"][2]) > q["nose_tip"][2]


def test_rendered_screen_right_is_pose_left():
    mesh = load_stl(_training_scan(1))
    pose = pose_candidates(mesh)[0]
    direction = _camera_direction(pose, 0, 0)
    image, owner, bary = render_cpu(mesh, pose, direction)
    assert image.shape == (SIZE, SIZE, 3)
    assert np.count_nonzero(owner >= 0) > 10000
    y, x = np.argwhere(owner >= 0)[len(np.argwhere(owner >= 0)) // 2]
    np.testing.assert_allclose(bary[y, x].sum(), 1, atol=1e-6)
    lifted = _pick(mesh, owner, bary, (x, y))
    assert np.linalg.norm(lifted - snap_to_surface(mesh, lifted)) < 1e-4
    screen_right = np.cross(-direction, pose.axes[:, 2])
    assert screen_right @ pose.axes[:, 0] > .99


def test_subpixel_surface_lift_is_continuous_across_pixel_boundary():
    vertices = np.array([[-10., 0., -10.], [10., 0., -10.],
                         [10., 0., 10.], [-10., 0., 10.]])
    mesh = Mesh(vertices, np.array([[0, 1, 2], [0, 2, 3]]))
    pose = PoseCandidate(np.zeros(3), 10., np.diag([-1., 1., 1.]), 0.)
    direction = pose.axes[:, 1]
    _, owner, bary = render_cpu(mesh, pose, direction)
    first = _pick(mesh, owner, bary, (207.499, 216.75), pose, direction)
    second = _pick(mesh, owner, bary, (207.501, 216.75), pose, direction)
    assert first is not None and second is not None
    assert np.linalg.norm(first - second) < .001
    assert np.linalg.norm(first - snap_to_surface(mesh, first)) < 1e-8
    assert np.linalg.norm(second - snap_to_surface(mesh, second)) < 1e-8


def test_empty_border_cell_does_not_wrap_to_opposite_image_edge():
    mesh = Mesh(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                np.array([[0, 1, 2]]))
    owner = np.full((SIZE, SIZE), -1, dtype=np.int32)
    bary = np.zeros((SIZE, SIZE, 3))
    owner[-1, -1] = 0
    bary[-1, -1, 0] = 1.
    assert _pick(mesh, owner, bary, (1., 1.)) is None


def test_abstains_on_smooth_ellipsoid():
    theta = np.linspace(0, np.pi, 33)
    phi = np.linspace(0, 2 * np.pi, 65)[:-1]
    vertices = np.array([[65 * np.sin(t) * np.cos(p), 85 * np.sin(t) * np.sin(p), 90 * np.cos(t)]
                         for t in theta for p in phi])
    width = len(phi)
    faces = np.array([(i * width + j, i * width + (j + 1) % width,
                       (i + 1) * width + j)
                      for i in range(len(theta) - 1) for j in range(width)]
                     + [(i * width + (j + 1) % width, (i + 1) * width + (j + 1) % width,
                         (i + 1) * width + j)
                        for i in range(len(theta) - 1) for j in range(width)])
    mesh = Mesh(vertices, faces)
    pose = PoseCandidate(np.zeros(3), 120., np.diag([-1., 1., 1.]), 0.)
    assert detect_face(mesh, [pose]) == []
    assert recover_face(mesh) == []


def test_rigid_transform_preserves_detected_surface_anchors():
    mesh = load_stl(_training_scan(1))
    poses = pose_candidates(mesh)[:2]
    original = detect_face(mesh, poses)[0]
    rotation = Rotation.from_euler("xyz", [48, 22, -61], degrees=True).as_matrix()
    translation = np.array([30., -70., 110.])
    moved = Mesh(mesh.vertices @ rotation.T + translation, mesh.faces)
    moved_poses = [PoseCandidate(p.origin @ rotation.T + translation, p.scale,
                                 rotation @ p.axes, p.prior, p.strong) for p in poses]
    transformed = detect_face(moved, moved_poses)[0]
    for name, anchor in original.anchors.items():
        assert np.linalg.norm(transformed.anchors[name] - (anchor @ rotation.T + translation)) < 3.


def test_training_scan_posterior_view_abstains():
    mesh = load_stl(_training_scan(1))
    pose = pose_candidates(mesh)[0]
    posterior = PoseCandidate(pose.origin, pose.scale,
                              pose.axes @ np.diag([-1., -1., 1.]), pose.prior)
    assert detect_face(mesh, [posterior]) == []


def test_sphere_recovery_ignores_misleading_pose_and_preserves_surface_anchors():
    source = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    mesh = Mesh(source.vertices, source.faces)
    baseline = recover_face(mesh)
    assert baseline and baseline[0].evidence["view_count"] >= 2
    assert baseline[0].evidence["method"] == "cpu_yunet_sphere_v1"
    wrong = PoseCandidate(np.zeros(3), 1., np.diag([-1., -1., 1.]), 1.)
    recovered = recover_face(mesh, [wrong])
    assert recovered
    for name, anchor in recovered[0].anchors.items():
        assert np.linalg.norm(anchor - snap_to_surface(mesh, anchor)) < 1e-4, name


def test_sphere_recovery_survives_rigid_transform_without_pose_seeds():
    source = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    mesh = Mesh(source.vertices, source.faces)
    baseline = recover_face(mesh)[0]
    rotation = Rotation.from_euler("xyz", [48, 22, -61], degrees=True).as_matrix()
    translation = np.array([30., -70., 110.])
    moved = Mesh(mesh.vertices @ rotation.T + translation, mesh.faces)
    transformed = recover_face(moved)[0]
    for name, anchor in baseline.anchors.items():
        assert np.linalg.norm(transformed.anchors[name] - (anchor @ rotation.T + translation)) < 3., name
    np.testing.assert_allclose(transformed.pose.axes, rotation @ baseline.pose.axes, atol=.11)


def test_sphere_recovery_abstains_when_face_is_cropped():
    source = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    mesh = Mesh(source.vertices, source.faces)
    face_pose = recover_face(mesh)[0].pose
    q = (mesh.vertices - face_pose.origin) @ face_pose.axes / face_pose.scale
    posterior = mesh.faces[np.all(q[mesh.faces, 1] < .45, axis=1)]
    assert len(posterior) > 100
    assert recover_face(Mesh(mesh.vertices, posterior)) == []
