"""Closing a migrated draft must persist withdrawals even when inference adds no points."""
from time import monotonic, sleep

import pytest
from PySide6.QtWidgets import QApplication

from saigak_orto.app import Workbench
from saigak_orto.automation import Suggestion
from saigak_orto.demo import make_case
from saigak_orto.storage import load_annotation, save_annotation


@pytest.mark.parametrize("outcome", ["empty", "manual_points_only", "confirmed", "rejected"])
def test_stale_ear_withdrawal_survives_close(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Workbench()
    scan, points = make_case(tmp_path, "normal")
    assert window.open_scan(scan, auto_suggest=False)
    saved = window.local_annotation
    sources = {"Se": "manual", "TrL": "estimated", "TrR": "corrected"}
    confirmed = outcome == "confirmed"
    rejection = "operator rejection" if outcome == "rejected" else ""
    save_annotation(saved, scan_id=window.scan_id, sha256=window.mesh.sha256, points=points,
                    sources=sources, mm_per_unit=1., physician_reviewed=confirmed,
                    landmarks_confirmed=confirmed, model_version="old", operator_rejection=rejection)
    before = saved.read_bytes()
    window.model = {"atlas_id": "new"}
    manual = {name: points[name].tolist() for name in ("Se", "TrR")}
    calls = []
    def abstain(_mesh, model):
        calls.append(model["atlas_id"])
        return Suggestion(manual if outcome == "manual_points_only" else {}, "abstained", "new")
    monkeypatch.setattr("saigak_orto.app.suggest", abstain)
    assert window.open_scan(scan)
    deadline = monotonic() + 15
    while window.suggestion_active and monotonic() < deadline:
        app.processEvents()
        sleep(.02)
    assert not window.suggestion_active
    assert window.close()
    if confirmed or rejection:
        assert not calls and saved.read_bytes() == before
    else:
        assert calls == ["new"]
        draft = load_annotation(saved)
        assert draft["points"] == manual
        assert draft["sources"] == {"Se": "manual", "TrR": "corrected"}
        assert draft["model_version"] == "new"
        assert not draft["landmarks_confirmed"] and not draft["physician_reviewed"]

