import time

import pytest
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

from saigak_orto.app import Workbench


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, title, msg: pytest.fail(f"{title}: {msg}"))
    app = QApplication.instance() or QApplication([])
    w = Workbench()
    w.open_demo("normal")
    yield w, app
    w.close()


def test_toggle_surface_regions_export_and_invalidate_after_scale_change(bench, tmp_path):
    w, app = bench
    assert w.regional and w.regional.asr_pct == pytest.approx(100, abs=.2)
    panel = w.surface_panel
    panel.toggle.setChecked(True)
    timeout = time.monotonic() + 45
    while panel.serial in panel.workers and time.monotonic() < timeout:
        app.processEvents()
        time.sleep(.015)
    assert panel.result is not None, panel.failure
    panel.regions.setCurrentIndex(panel.regions.findData("occipital"))
    assert "%" in panel.caption.text()
    path = w.export(tmp_path / "symmetric.pdf")
    doc = QPdfDocument()
    assert doc.load(str(path)) == QPdfDocument.Error.None_
    content = "".join(doc.getAllText(i).text() for i in range(doc.pageCount()))
    assert "ASR" in content and "PSR" in content
    w.scale_input.setValue(2)
    assert w.regional is None and panel.result is None and panel.toggle.isEnabled()
    assert panel.toggle.isChecked() and "Примените масштаб" in panel.caption.text()


def test_queued_case_can_be_reopened_corrected_and_approved(bench, monkeypatch):
    w, _ = bench
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Эксперт-01", True))
    w.submit_review.click()
    row, = w.reviews.queue.list_cases()
    assert row["status"] == "pending"
    w.open_demo("asymmetry")
    w.reviews.open_case(row)
    assert w.reviews.active["status"] == "in_review" and w.status == "ok"
    w.on_pick("Se", w.points["Se"])
    assert not w.confirmed
    assert w.store_annotation()
    row = w.reviews.active
    w.open_demo("asymmetry")
    w.reviews.open_case(row)
    assert not w.confirmed
    w.confirm_points()
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args: ("Принять разметку", True))
    w.decide_review.click()
    saved = w.reviews.queue.get_case(row["case_id"])
    assert saved["status"] == "approved" and len(saved["review_versions"]) == 1
    assert w.report(False).physician_reviewed


def test_conflict_preserves_local_annotation_and_other_experts_decision(bench, monkeypatch):
    w, _ = bench
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Проверка", True))
    w.submit_review.click()
    initial = w.local_annotation.read_bytes()
    row = w.reviews.active
    w.reviews.queue.set_status(row["case_id"], "needs_changes", reason="Нужен новый скан",
                               expected_revision=row["revision"])
    w.on_pick("Se", w.points["Se"])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _w, _title, msg: warnings.append(msg))
    assert not w.store_annotation()
    assert w.local_annotation.read_bytes() == initial and w._dirty and warnings
    assert w.reviews.queue.get_case(row["case_id"])["status"] == "needs_changes"
    w.reviews.active = None
