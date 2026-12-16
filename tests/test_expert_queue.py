"""Review persistence, conflict safety, and opt-in training fixtures."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from saigak_orto import atlas_train, reviewed_caliper
from saigak_orto.demo import make_case
from saigak_orto.expert_queue import ConflictError, ExpertQueue
from saigak_orto.geometry import load_stl, measure_supraaural
from saigak_orto.storage import load_annotation, save_annotation
from tools.fit_reviewed_caliper import fit_reviewed


TARGETS = {
    "AboveEarL": [-62, 0, 21], "AboveEarR": [62, 0, 21],
    "Glabella": [0, 81, 21], "Opisthocranion": [0, -81, 21],
    "FrontotemporaleL": [-48, 57, 21], "FrontotemporaleR": [48, 57, 21],
    "LambdoidL": [-48, -57, 21], "LambdoidR": [48, -57, 21],
}


def _picks(mesh):
    return {name: mesh.vertices[np.argmin(np.sum((mesh.vertices - target) ** 2, axis=1))]
            for name, target in TARGETS.items()}


def _scan(tmp_path, name="normal"):
    path, points = make_case(tmp_path / name, name)
    return path, points, load_stl(path)


def _sidecar(path, mesh, protocol, *, points=None, lateral=None, section_mode="level3",
             synthetic=False):
    sidecar = path.with_suffix(".json")
    save_annotation(sidecar, scan_id="scan-" + mesh.sha256[:12], sha256=mesh.sha256,
                    points=points or {}, sources=dict.fromkeys(points or {}, "suggested"),
                    mm_per_unit=1., physician_reviewed=False, landmarks_confirmed=False,
                    model_version="fixture", synthetic=synthetic, protocol=protocol,
                    section_mode=section_mode, lateral_points=lateral or {},
                    lateral_sources=dict.fromkeys(lateral or {}, "suggested"))
    return sidecar


def test_section_review_versions_and_conflicts(tmp_path):
    path, points, mesh = _scan(tmp_path)
    sidecar = _sidecar(path, mesh, "section", points=points)
    queue = ExpertQueue(tmp_path / "queue")
    row = queue.submit_case(path, scan_id="scan-" + mesh.sha256[:12], protocol="section",
                            section_mode="level3", status="ok", annotation=sidecar,
                            patient_id="patient-a")
    assert row["status"] == "pending" and row["revision"] == 1
    assert queue.annotation_path(row["case_id"]).is_file()
    with pytest.raises(ConflictError):
        queue.set_status(row["case_id"], "in_review", expected_revision=0)
    row = queue.set_status(row["case_id"], "in_review", expected_revision=1)
    row = queue.confirm_case(row["case_id"], reviewer_id="doctor-1", points=points,
                             mm_per_unit=1., expected_revision=row["revision"], independent=True)
    first = Path(row["annotation_path"])
    assert first.name == "0001.json" and row["review_versions"][0]["independent"]
    assert load_annotation(first)["sources"] == dict.fromkeys(points, "suggested")
    first_bytes = first.read_bytes()

    changed = dict(points)
    distances = np.linalg.norm(mesh.vertices - points["Se"], axis=1)
    changed["Se"] = mesh.vertices[np.argmin(np.where(distances > .5, distances, np.inf))]
    row = queue.confirm_case(row["case_id"], reviewer_id="doctor-1", points=changed,
                             mm_per_unit=1., expected_revision=row["revision"])
    assert len(row["review_versions"]) == 2
    assert first.read_bytes() == first_bytes
    assert load_annotation(row["annotation_path"])["sources"]["Se"] == "corrected"
    row = queue.set_status(row["case_id"], "rejected", reason="Нужна повторная проверка",
                           expected_revision=row["revision"])
    reopened = load_annotation(queue.annotation_path(row["case_id"]))
    assert not reopened["landmarks_confirmed"] and not reopened["physician_reviewed"]
    assert reopened["operator_rejection"] == "Нужна повторная проверка"
    assert len(row["review_versions"]) == 2 and first.read_bytes() == first_bytes
    row = queue.set_status(row["case_id"], "needs_changes", reason="Уточнить Se",
                           expected_revision=row["revision"])
    reopened = load_annotation(queue.annotation_path(row["case_id"]))
    assert reopened["operator_rejection"] == "" and not reopened["physician_reviewed"]


def test_supraaural_draft_from_hidden_above_and_reviewed_training(tmp_path, monkeypatch):
    path, _, mesh = _scan(tmp_path)
    holdout_path, _, holdout_mesh = _scan(tmp_path, "asymmetry")
    picks = _picks(mesh)
    measure_supraaural(mesh, 1., picks)
    sidecar = _sidecar(path, mesh, "supraaural", lateral=picks, section_mode="above")
    queue = ExpertQueue(tmp_path / "queue")
    row = queue.submit_case(path, scan_id="scan-" + mesh.sha256[:12], protocol="supraaural",
                            status="review_required", annotation=sidecar, patient_id="patient-a")
    assert row["section_mode"] == "level3"
    row = queue.save_draft(row["case_id"], sidecar, expected_revision=row["revision"])
    assert row["protocol"] == "supraaural"
    row = queue.confirm_case(row["case_id"], reviewer_id="doctor-1", points=picks,
                             mm_per_unit=1., expected_revision=row["revision"])
    assert load_annotation(row["annotation_path"])["lateral_sources"] == dict.fromkeys(picks, "suggested")

    # A reviewed control scan may be present for scoring; fitting must skip it.
    holdout_picks = _picks(holdout_mesh)
    holdout_sidecar = _sidecar(holdout_path, holdout_mesh, "supraaural", lateral=holdout_picks)
    control = queue.submit_case(holdout_path, scan_id="scan-" + holdout_mesh.sha256[:12],
                                protocol="supraaural", status="ok", annotation=holdout_sidecar,
                                patient_id="patient-b")
    queue.confirm_case(control["case_id"], reviewer_id="doctor-1", points=holdout_picks,
                       mm_per_unit=1., expected_revision=control["revision"])

    patients = {mesh.sha256: "patient-a", holdout_mesh.sha256: "patient-b"}
    model = fit_reviewed(queue, {mesh.sha256: path}, {holdout_mesh.sha256: holdout_path}, patients)
    model_path = tmp_path / "reviewed.json"
    model_path.write_text(json.dumps(model), encoding="utf-8")
    loaded = reviewed_caliper.load_reviewed_caliper_model(model_path)
    assert loaded["source"]["clinical_labels"] == 1
    assert loaded["source"]["reserved_hashes"] == [holdout_mesh.sha256]
    assert loaded["model_id"].startswith("caliper-reviewed-v1-")
    tampered = dict(model)
    tampered["regions"] = dict(model["regions"])
    tampered["regions"]["Glabella"] = {**model["regions"]["Glabella"], "n": 2}
    model_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        reviewed_caliper.load_reviewed_caliper_model(model_path)
    baseline = dict(picks)
    distances = np.linalg.norm(mesh.vertices - picks["AboveEarL"], axis=1)
    baseline["AboveEarL"] = mesh.vertices[np.argmin(np.where(distances > .5, distances, np.inf))]
    measure_supraaural(mesh, 1., baseline)
    monkeypatch.setattr(reviewed_caliper, "predict_caliper_landmarks", lambda *_args, **_kwargs: baseline)
    predicted = reviewed_caliper.predict_reviewed_caliper(mesh, loaded)
    assert set(predicted) == set(picks)
    np.testing.assert_allclose(predicted["AboveEarL"], picks["AboveEarL"])
    measure_supraaural(mesh, 1., predicted)

    changed_sidecar = load_annotation(row["annotation_path"])
    changed_sidecar["physician_reviewed"] = False
    changed_sidecar["lateral_points"]["Glabella"] = list(mesh.vertices[np.argmin(
        np.sum((mesh.vertices - (picks["Glabella"] + [0, 0, 2])) ** 2, axis=1))])
    sidecar.write_text(json.dumps(changed_sidecar), encoding="utf-8")
    first_bytes = Path(row["annotation_path"]).read_bytes()
    row = queue.save_draft(row["case_id"], sidecar, expected_revision=row["revision"])
    assert row["status"] == "in_review" and Path(row["annotation_path"]).name == "draft.json"
    assert (queue.root / "cases" / row["case_id"] / "reviews" / "0001.json").read_bytes() == first_bytes

    # An open correction suspends the case from training until another approval.
    with pytest.raises(ValueError, match="Нет проверенных"):
        fit_reviewed(queue, {mesh.sha256: path}, {holdout_mesh.sha256: holdout_path}, patients)


def test_synthetic_review_never_trains_and_patient_overlap_fails(tmp_path):
    path, _, mesh = _scan(tmp_path)
    holdout_path, _, holdout_mesh = _scan(tmp_path, "asymmetry")
    picks = _picks(mesh)
    sidecar = _sidecar(path, mesh, "supraaural", lateral=picks, synthetic=True)
    queue = ExpertQueue(tmp_path / "queue")
    row = queue.submit_case(path, scan_id="scan-" + mesh.sha256[:12], protocol="supraaural",
                            status="ok", annotation=sidecar)
    queue.confirm_case(row["case_id"], reviewer_id="doctor-1", points=picks,
                       mm_per_unit=1., expected_revision=row["revision"])
    dev, holdout = {mesh.sha256: path}, {holdout_mesh.sha256: holdout_path}
    with pytest.raises(ValueError, match="пациент"):
        fit_reviewed(queue, dev, holdout, {mesh.sha256: "same", holdout_mesh.sha256: "same"})
    with pytest.raises(ValueError, match="Нет проверенных"):
        fit_reviewed(queue, dev, holdout, {mesh.sha256: "a", holdout_mesh.sha256: "b"})


def test_section_atlas_opt_in_reads_reviewed_version(tmp_path, monkeypatch):
    path, points, mesh = _scan(tmp_path)
    sidecar = _sidecar(path, mesh, "section", points=points)
    queue = ExpertQueue(tmp_path / "queue")
    row = queue.submit_case(path, scan_id="scan-" + mesh.sha256[:12], protocol="section",
                            section_mode="level3", status="ok", annotation=sidecar)
    queue.confirm_case(row["case_id"], reviewer_id="doctor-1", points=points,
                       mm_per_unit=1., expected_revision=row["revision"])
    monkeypatch.setattr(atlas_train, "_EXPERT_QUEUE", queue)
    monkeypatch.setattr(atlas_train, "_QUEUE_CASES", {mesh.sha256: queue.get_case(row["case_id"])})
    found = atlas_train.expert_annotation(mesh)
    assert found is not None and found["points"] == {key: list(value) for key, value in points.items()}
    assert atlas_train.expert_annotation(load_stl(_scan(tmp_path, "asymmetry")[0])) is None


def test_simultaneous_status_edits_have_one_winner(tmp_path):
    path = tmp_path / "broken.stl"
    path.write_bytes(b"invalid STL but still queueable")
    queue = ExpertQueue(tmp_path / "queue")
    row = queue.submit_case(path, scan_id="scan-broken", protocol="section",
                            status="rejected", reason="Невозможно открыть")

    def claim(_):
        try:
            return queue.set_status(row["case_id"], "in_review", expected_revision=row["revision"])
        except ConflictError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(claim, range(2)))
    assert sum(value is not None for value in outcomes) == 1
    assert queue.get_case(row["case_id"])["revision"] == row["revision"] + 1
