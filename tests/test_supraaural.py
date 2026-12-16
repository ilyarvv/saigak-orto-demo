"""Supraaural measurements keep their inputs and interpretation distinct."""

import csv
import json
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication, QMessageBox

from saigak_orto.app import Workbench
from saigak_orto.demo import make_case
from saigak_orto.geometry import anatomical_frame
from saigak_orto.reports import CSV_FIELDS, Report, export_csv, export_pdf
from saigak_orto.storage import load_annotation, save_annotation


POINTS = {"Se": [0, 3, 0], "TrL": [2, 0, 0], "TrR": [-2, 0, 0]}
LATERAL = {
    "AboveEarL": [-62, 0, 21], "AboveEarR": [62, 0, 21],
    "Glabella": [0, 81, 21], "Opisthocranion": [0, -81, 21],
    "FrontotemporaleL": [-48, 57, 21], "FrontotemporaleR": [48, 57, 21],
    "LambdoidL": [-48, -57, 21], "LambdoidR": [48, -57, 21],
}


def _save(path, **overrides):
    fields = dict(scan_id="synthetic", sha256="a" * 64, points=POINTS,
                  sources=dict.fromkeys(POINTS, "manual"), mm_per_unit=1,
                  physician_reviewed=False, landmarks_confirmed=False,
                  model_version="manual", synthetic=True)
    fields.update(overrides)
    save_annotation(path, **fields)


def test_legacy_sidecar_defaults_to_section_with_no_lateral_points(tmp_path):
    path = tmp_path / "annotation.json"
    _save(path)
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy.pop("protocol")
    legacy.pop("lateral_points")
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_annotation(path)
    assert loaded["protocol"] == "section"
    assert loaded["lateral_points"] == {}


def test_supraaural_partial_and_complete_points_roundtrip(tmp_path):
    path = tmp_path / "annotation.json"
    _save(path, protocol="supraaural", lateral_points={"AboveEarL": LATERAL["AboveEarL"]})
    assert load_annotation(path)["lateral_points"] == {"AboveEarL": LATERAL["AboveEarL"]}
    with pytest.raises(ValueError):
        _save(path, protocol="supraaural", lateral_points={"AboveEarL": LATERAL["AboveEarL"]},
              landmarks_confirmed=True)
    pair = {key: LATERAL[key] for key in ("AboveEarL", "AboveEarR")}
    _save(path, protocol="supraaural", lateral_points=pair)
    loaded = load_annotation(path)
    assert loaded["protocol"] == "supraaural"
    assert loaded["lateral_points"] == pair
    assert not loaded["landmarks_confirmed"]
    with pytest.raises(ValueError):
        _save(path, protocol="supraaural", lateral_points=pair, landmarks_confirmed=True)
    _save(path, protocol="supraaural", points={}, sources={},
          lateral_points=LATERAL, landmarks_confirmed=True)
    assert load_annotation(path)["landmarks_confirmed"]


def test_single_numpy_pick_survives_save_and_reload(tmp_path):
    path = tmp_path / "annotation.json"
    _save(path, protocol="supraaural", points={}, sources={},
          lateral_points={"AboveEarL": np.asarray(LATERAL["AboveEarL"], dtype=float)})
    assert load_annotation(path)["lateral_points"] == {"AboveEarL": LATERAL["AboveEarL"]}


@pytest.mark.parametrize("lateral", [
    {"unknown": [1, 2, 3]},
    {"AboveEarL": [0, 1]},
    {"AboveEarL": [0, True, 2]},
    {"AboveEarR": [0, float("nan"), 2]},
])
def test_invalid_lateral_points_do_not_replace_sidecar(tmp_path, lateral):
    path = tmp_path / "annotation.json"
    _save(path, protocol="supraaural", lateral_points={"AboveEarL": [1, 2, 3]})
    original = path.read_bytes()
    with pytest.raises((TypeError, ValueError)):
        _save(path, protocol="supraaural", lateral_points=lateral)
    assert path.read_bytes() == original


def test_supra_export_never_exposes_stale_section_metrics_or_thresholds(tmp_path):
    stale = SimpleNamespace(section_mode="level3", values={key: 123 for key in CSV_FIELDS[3:]},
                            category="very severe")
    report = Report(scan_id="synthetic", status="ok", protocol="supraaural",
                    section_mode="supraaural",
                    lateral_points={"AboveEarL": [-62, 0, 21], "AboveEarR": [62, 0, 21]},
                    measurement=stale, synthetic=True)
    csv_path = tmp_path / "draft.csv"
    export_csv(csv_path, report)
    with csv_path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert "Линейная краниометрия" in row["reason"]
    assert all(row[key] == "" for key in CSV_FIELDS[3:])

    pdf_path = tmp_path / "draft.pdf"
    export_pdf(pdf_path, report)
    pdf = QPdfDocument()
    assert pdf.load(str(pdf_path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    compact = "".join(content.split())
    assert "Линейнаякраниометрия" in compact
    assert "AboveEarL" in compact and "AboveEarR" in compact
    assert "(62; 0; 21)" in content and "(-62; 0; 21)" in content
    assert "Пороговые интервалы" not in content
    assert "/ max(D1, D2)" not in content
    assert "very severe" not in content
    assert "123.00" not in content


def test_confirmed_supra_csv_contains_measurements_without_standard_grade(tmp_path):
    values = {key: 12 for key in CSV_FIELDS[3:]}
    report = Report(scan_id="synthetic", status="ok", protocol="supraaural",
                    section_mode="supraaural",
                    measurement=SimpleNamespace(section_mode="supraaural", values=values))
    path = tmp_path / "confirmed.csv"
    export_csv(path, report)
    with path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["CI_pct"] == "12" and row["section_perimeter_mm"] == ""
    assert "Линейная краниометрия" in row["reason"]


def test_switching_from_confirmed_section_to_supra_and_reopening(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "private"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(f"Save warning: {args[-1]}"))
    app = QApplication.instance() or QApplication([])
    path, points = make_case(tmp_path / "fixtures", "normal")
    window = Workbench()
    try:
        assert window.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False)
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("section"))
        window.section_choice.setCurrentIndex(window.section_choice.findData("level3"))
        for key, point in points.items():
            window.on_pick(key, point)
        window.confirm_scale()
        window.confirm_points()
        assert window.confirmed and window.measurement is not None
        original = window.measurement.values.copy()
        original_points = {key: np.asarray(value).copy() for key, value in window.points.items()}

        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        assert window.protocol_choice.currentText() == "Линейная краниометрия"
        assert not window.confirmed and window.measurement is None
        assert not window.confirm_button.isEnabled()
        # The teaching mesh has surface rings around the caliper sites.
        vertices = window.mesh.vertices
        picks = {key: vertices[np.argmin(np.sum((vertices - target) ** 2, axis=1))]
                 for key, target in LATERAL.items()}
        window.on_pick("AboveEarL", picks["AboveEarL"])
        assert window.measurement is None and not window.confirm_button.isEnabled()
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True, auto_suggest=False)
        np.testing.assert_array_equal(window.lateral_points["AboveEarL"], picks["AboveEarL"])
        assert window.measurement is None
        window.on_pick("AboveEarR", picks["AboveEarR"])
        assert window.measurement is None and not window.confirm_button.isEnabled()
        for key in LATERAL.keys() - {"AboveEarL", "AboveEarR"}:
            window.on_pick(key, picks[key])
        assert set(window.lateral_points) == set(LATERAL)
        assert window.measurement is not None, window.reason
        assert window.measurement.section_mode == "supraaural"
        assert window.confirm_button.isEnabled()
        window.confirm_points()
        assert window.confirmed and window.status == "ok"
        supra_values = window.measurement.values.copy()
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True, auto_suggest=False)
        assert window.protocol_choice.currentData() == "supraaural"
        assert set(window.lateral_points) == set(LATERAL)
        assert window.confirmed and window.measurement is not None
        assert window.measurement.values == supra_values

        report = window.report(include_image=False)
        pdf_path = tmp_path / "confirmed-supra.pdf"
        export_pdf(pdf_path, report)
        pdf = QPdfDocument()
        assert pdf.load(str(pdf_path)) == QPdfDocument.Error.None_
        content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
        assert f"{supra_values['CI_pct']:.2f}" in content
        assert "/ min(D1, D2)" in content
        assert "Пороговые интервалы" not in content
        assert "Категория по CVAI" not in content

        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("section"))
        assert window.protocol_choice.currentData() == "section"
        assert not window.confirmed
        for key, value in original_points.items():
            np.testing.assert_array_equal(window.points[key], value)
        assert window.measurement is not None and window.measurement.values == original
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True, auto_suggest=False)
        assert window.protocol_choice.currentData() == "section"
        for key, value in original_points.items():
            np.testing.assert_array_equal(window.points[key], value)
    finally:
        window.close()


def test_auto_caliper_gui_preserves_corrections_and_requires_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "private"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    path, _ = make_case(tmp_path / "fixtures", "normal")
    calls = []

    def propose(mesh, orientation=None):
        calls.append(orientation)
        vertices = mesh.vertices
        return {key: vertices[np.argmin(np.sum((vertices - target) ** 2, axis=1))]
                for key, target in LATERAL.items()}

    monkeypatch.setattr("saigak_orto.app.predict_caliper_landmarks", propose)
    window = Workbench()
    try:
        assert window.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False)
        assert window.protocol == "section"
        window.view.frame = anatomical_frame(POINTS)
        window.auto_suggest_enabled = True
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        deadline = perf_counter() + 10
        while window.suggestion_active and perf_counter() < deadline:
            app.processEvents()
            sleep(.01)
        assert not window.suggestion_active and calls
        assert calls[0] is None  # Viewer frame is not a verified face detector hint.
        assert set(window.lateral_points) == set(LATERAL)
        assert set(window.lateral_sources.values()) == {"estimated"}
        assert window.points == {} and window.view.frame is not None
        assert window.camera_buttons["left"].text() == "Слева"
        assert not window._caliper_camera_pending
        window.view.set_view("left")
        camera = window.view.renderer.GetActiveCamera()
        camera_direction = np.asarray(camera.GetPosition()) - camera.GetFocalPoint()
        window.refresh()
        np.testing.assert_allclose(np.asarray(camera.GetPosition()) - camera.GetFocalPoint(), camera_direction)
        assert window.point_states["AboveEarL"].text() == "Оценка по форме"
        assert window.lateral_buttons["AboveEarL"].text().startswith("Уточнить")
        window.confirm_scale()
        assert window.measurement is not None and window.status == "review_required"
        assert window.report(include_image=False).measurement is None
        window.export(tmp_path / "unconfirmed-auto.pdf")
        with (tmp_path / "unconfirmed-auto.csv").open(encoding="utf-8", newline="") as stream:
            assert next(csv.DictReader(stream))["CI_pct"] == ""
        window.on_pick("AboveEarL", window.lateral_points["AboveEarL"])
        assert window.lateral_sources["AboveEarL"] == "corrected"
        corrected = np.asarray(window.lateral_points["AboveEarL"]).copy()
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True)
        assert window.protocol == "supraaural"
        assert window.view.frame is not None and window.camera_buttons["left"].text() == "Слева"
        np.testing.assert_array_equal(window.lateral_points["AboveEarL"], corrected)
        assert window.lateral_sources["AboveEarL"] == "corrected"
        assert len(calls) == 1  # A complete saved set is not proposed over again.
        window.confirm_points()
        assert window.status == "ok"
        window.export(tmp_path / "confirmed-auto.pdf")
        with (tmp_path / "confirmed-auto.csv").open(encoding="utf-8", newline="") as stream:
            assert next(csv.DictReader(stream))["CI_pct"]
        report = window.report(include_image=False)
        assert report.lateral_sources["AboveEarL"] == "corrected"
        assert report.caliper_model_version
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("section"))
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        assert not window.confirmed
        np.testing.assert_array_equal(window.lateral_points["AboveEarL"], corrected)
        del window.lateral_points["LambdoidR"], window.lateral_sources["LambdoidR"]
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True)
        deadline = perf_counter() + 10
        while window.suggestion_active and perf_counter() < deadline:
            app.processEvents()
            sleep(.01)
        assert not window.suggestion_active and len(calls) == 2
        assert calls[1] is None  # A saved sidecar does not invent a face hint.
        assert set(window.lateral_points) == set(LATERAL)
        assert window.lateral_sources["LambdoidR"] == "estimated"
        np.testing.assert_array_equal(window.lateral_points["AboveEarL"], corrected)
        assert window.lateral_sources["AboveEarL"] == "corrected"
        next_path, _ = make_case(tmp_path / "fixtures", "asymmetry")
        assert window.open_scan(next_path, synthetic=True, allow_saved=False)
        assert window.protocol == "supraaural"
        assert not window.confirmed
        assert window.lateral_points == {}
        deadline = perf_counter() + 10
        while window.suggestion_active and perf_counter() < deadline:
            app.processEvents()
            sleep(.01)
        assert not window.suggestion_active and len(calls) == 3
        assert set(window.lateral_points) == set(LATERAL)
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("section"))
        assert window.store_annotation()
        assert window.open_scan(path, synthetic=True, auto_suggest=False)
        assert window.protocol == "supraaural"
        assert window.open_scan(next_path, synthetic=True, auto_suggest=False)
        assert window.protocol == "section"  # The saved per-scan choice wins.
    finally:
        window.close()


def test_manual_pick_cancels_inflight_caliper_proposal(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "private"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    path, _ = make_case(tmp_path / "fixtures", "normal")
    started, release = Event(), Event()

    def delayed(mesh, orientation=None):
        started.set()
        assert release.wait(10)
        return {key: np.asarray(value, dtype=float) for key, value in LATERAL.items()}

    monkeypatch.setattr("saigak_orto.app.predict_caliper_landmarks", delayed)
    window = Workbench()
    try:
        assert window.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False)
        window.auto_suggest_enabled = True
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        assert started.wait(5)
        chosen = window.mesh.vertices[0]
        window.on_pick("AboveEarL", chosen)
        release.set()
        deadline = perf_counter() + 10
        while window.jobs and perf_counter() < deadline:
            app.processEvents()
            sleep(.01)
        assert not window.jobs
        assert set(window.lateral_points) == {"AboveEarL"}
        assert window.lateral_sources == {"AboveEarL": "manual"}
        np.testing.assert_array_equal(window.lateral_points["AboveEarL"], chosen)
    finally:
        release.set()
        window.close()


def test_caliper_receives_only_detector_face_hint_with_section_context(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "private"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    path, _ = make_case(tmp_path / "fixtures", "normal")
    observed = []

    def predict(_mesh, orientation=None):
        observed.append(orientation)
        return {key: np.asarray(value, dtype=float) for key, value in LATERAL.items()}

    monkeypatch.setattr("saigak_orto.app.predict_caliper_landmarks", predict)
    window = Workbench()
    try:
        assert window.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False)
        frame = anatomical_frame(POINTS)
        face_orientation = {key: np.asarray(getattr(frame, key)) for key in
                            ("origin", "left", "anterior", "superior")}
        anchors = {"nose_tip": np.array([0., 80., 0.]),
                   "orbit_left": np.array([-20., 70., 20.]),
                   "orbit_right": np.array([20., 70., 20.]),
                   "mouth_left": np.array([-15., 75., -25.]),
                   "mouth_right": np.array([15., 75., -25.])}
        proposal = SimpleNamespace(orientation=face_orientation, face_anchors=anchors,
                                   points={}, estimated=(), version="detector-v1", reason="")
        window.revision += 1
        window.jobs[window.revision] = SimpleNamespace(replace=False)
        window.suggestion_active = True
        window.suggestion_done(window.revision, proposal, "")
        assert window.face_orientation is not None
        window.points = POINTS.copy()
        window.sources = dict.fromkeys(POINTS, "manual")
        window.auto_suggest_enabled = True
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        deadline = perf_counter() + 10
        while window.suggestion_active and perf_counter() < deadline:
            app.processEvents()
            sleep(.01)
        assert len(observed) == 1
        hint = observed[0]
        assert set(hint) == {"origin", "left", "anterior", "superior", "face_anchors", "section_points"}
        for key in anchors:
            np.testing.assert_array_equal(hint["face_anchors"][key], anchors[key])
        assert hint["section_points"] == POINTS
    finally:
        window.close()
        app.processEvents()
