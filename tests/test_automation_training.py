import json
from types import SimpleNamespace

import numpy as np
import pytest

from saigak_orto.automation import PROFILE_VERSION, canonical_pose, load_model, mesh_features, suggest
from saigak_orto.demo import phantom, write_stl
from saigak_orto.geometry import GeometryError, load_stl, Mesh, measure
from saigak_orto.training import _load, read_manifest, train


def test_ambiguous_sphere_abstains():
    rng = np.random.default_rng(9)
    points = rng.normal(size=(3000, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    result = suggest(SimpleNamespace(vertices=points, faces=np.empty((0, 3), dtype=int)))
    assert result.points == {}
    assert result.orientation is None


def test_phantom_rigid_pose_equivariance_and_shared_measurement():
    vertices, faces, _ = phantom()
    mesh = Mesh(vertices, faces)
    proposal = suggest(mesh)
    assert len(proposal.points) == 3
    assert measure(mesh, proposal.points, 1).values["CI_pct"] > 0
    angle = .72
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    translation = np.array([400., -23., 17.])
    moved = Mesh(vertices @ rotation.T + translation, faces)
    moved_proposal = suggest(moved)
    assert len(moved_proposal.points) == 3
    for name, point in proposal.points.items():
        np.testing.assert_allclose((moved_proposal.points[name] - translation) @ rotation,
                                   point, atol=1e-7)
    np.testing.assert_allclose(mesh_features(mesh)[0], mesh_features(moved)[0], atol=1e-12)


def test_profile_detects_landmarks_on_cropped_phantom(tmp_path):
    vertices, faces, reference_points = phantom()
    faces = faces[np.all(vertices[faces, 2] >= -50, axis=1)]
    path = tmp_path / "cropped-synthetic.stl"
    write_stl(path, vertices, faces)
    mesh = load_stl(path)
    assert len(mesh.boundary_indices) >= 12
    with pytest.raises(GeometryError):
        canonical_pose(mesh)
    proposal = suggest(mesh)
    assert proposal.version == PROFILE_VERSION
    np.testing.assert_allclose(proposal.orientation["superior"], [0, 0, 1], atol=1e-6)
    assert set(proposal.points) == set(reference_points)
    for name, point in proposal.points.items():
        assert np.linalg.norm(point - reference_points[name]) < 12
    assert measure(mesh, proposal.points, 1).values["length_mm"] > 0


def test_profile_abstains_for_symmetric_closed_mesh_without_a_face():
    _vertices, faces, _points = phantom()
    azimuth = np.arange(96) * (2 * np.pi / 96)
    rings = []
    for latitude in np.arange(-24, 25) * (np.pi / 50):
        radius = np.cos(latitude)
        rings.append(np.column_stack((70 * radius * np.cos(azimuth),
                                      82 * radius * np.sin(azimuth),
                                      np.full(96, 94 * np.sin(latitude)))))
    vertices = np.vstack([*rings, [[0, 0, -94], [0, 0, 94]]])
    result = suggest(Mesh(vertices, faces))
    assert result.points == {}
    assert result.orientation is None


def test_split_patient_grouping_and_reserved_file_rejection(tmp_path):
    rows = [{"patient_id": f"p{i}", "scan_id": f"s{i}", "stl": f"m{i}.stl", "annotation": f"a{i}.json"}
            for i in range(9)]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    first = read_manifest(path, 7)
    assert [r["split"] for r in first] == [r["split"] for r in read_manifest(path, 7)]
    assert {r["split"] for r in first} == {"train", "validation", "holdout"}
    rows[0]["split"], rows[1]["split"] = "train", "holdout"
    for row in rows[2:]:
        row["split"] = "train"
    rows[1]["patient_id"] = rows[0]["patient_id"]
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split"):
        read_manifest(path)
    rows[1]["patient_id"] = "reserved"
    rows[1]["stl"] = rows[0]["stl"]
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one split"):
        read_manifest(path)


def test_real_unreviewed_annotation_never_opens_mesh(tmp_path):
    annotation = tmp_path / "annotation.json"
    annotation.write_text(json.dumps({"points": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="physician_reviewed"):
        _load({"annotation": str(annotation), "synthetic": False,
               "stl": str(tmp_path / "does-not-exist.stl")})


def test_seeded_training_keeps_reserved_holdout_unopened(tmp_path):
    vertices, faces, points = phantom()
    write_stl(tmp_path / "train.stl", vertices, faces)
    (tmp_path / "train.json").write_text(json.dumps({
        "points": {key: value.tolist() for key, value in points.items()},
        "mm_per_unit": 1.0}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"synthetic": True, "rows": [
        {"patient_id": "train", "scan_id": "train", "stl": "train.stl",
         "annotation": "train.json", "split": "train"},
        {"patient_id": "reserved", "scan_id": "reserved", "stl": "must-not-open.stl",
         "annotation": "must-not-open.json", "split": "holdout"}]}), encoding="utf-8")
    predictions = []
    for index in range(2):
        args = SimpleNamespace(manifest=manifest, seed=8, augment=1, trees=5,
                               output=tmp_path / f"model-{index}.joblib",
                               report=tmp_path / f"report-{index}.json", no_stability=True)
        report = train(args)
        assert report["patient_counts"]["holdout"] == 1
        assert report["training_eligible_samples"] == 1
        model = load_model(args.output)
        predictions.append(model["estimator"].predict(mesh_features(Mesh(vertices, faces))[0][None]))
    np.testing.assert_array_equal(*predictions)
