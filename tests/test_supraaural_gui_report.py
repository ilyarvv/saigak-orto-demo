"""Exercise the two-view capture through the ordinary GUI export."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtPdf import QPdfDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from saigak_orto.app import Workbench
from saigak_orto.demo import make_case
from saigak_orto.geometry import load_stl
from tools.export_supraaural_example import TARGETS


def _camera_state(camera):
    return (tuple(camera.GetPosition()), tuple(camera.GetFocalPoint()),
            tuple(camera.GetViewUp()), tuple(camera.GetClippingRange()),
            camera.GetViewAngle(), camera.GetParallelScale(), camera.GetRoll())


@pytest.mark.skipif(sys.platform != "win32", reason="Native Windows OpenGL integration test")
def test_gui_export_keeps_camera_and_switches_and_draft_has_no_metrics(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, QT_QPA_PLATFORM="windows", LOCALAPPDATA=str(tmp_path / "profile"),
               PYTHONPATH=str(root))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path)], cwd=root,
                   env=env, check=True, timeout=120)


def check_native_export(tmp_path):
    application = QApplication.instance() or QApplication([])
    stl, _ = make_case(tmp_path, "normal")
    mesh = load_stl(stl)
    picks = {name: mesh.vertices[np.argmin(np.sum((mesh.vertices - target) ** 2, axis=1))]
             for name, target in TARGETS.items()}
    window = Workbench()
    try:
        window.show()
        QTest.qWait(100)
        window.view.start()
        assert window.open_scan(stl, synthetic=True, auto_suggest=False, allow_saved=False)
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        window.lateral_points = picks
        window.lateral_sources = dict.fromkeys(picks, "manual")
        window.mm_per_unit = 1.0
        window.confirmed = True
        window.refresh()
        assert window.status == "ok", window.reason
        window.view.set_view("perspective")
        camera = window.view.renderer.GetActiveCamera()
        before = _camera_state(camera)
        switches = (window.lines_toggle.isChecked(), window.planes_toggle.isChecked(),
                    window.surface_panel.toggle.isChecked())
        report = window.report()
        assert report.source_sha256 == mesh.sha256
        assert isinstance(report.image, dict) and len(report.image) == 2
        assert all(not image.isNull() for image in report.image.values())
        assert _camera_state(camera) == before
        assert switches == (window.lines_toggle.isChecked(), window.planes_toggle.isChecked(),
                            window.surface_panel.toggle.isChecked())
        pdf = window.export(tmp_path / "gui-supra.pdf")
        assert _camera_state(camera) == before
        document = QPdfDocument()
        assert document.load(str(pdf)) == QPdfDocument.Error.None_
        content = "\n".join(document.getAllText(page).text() for page in range(document.pageCount()))
        assert "Вид сверху поверхности STL" in content
        assert "Текущий3D-вид" in "".join(content.split())
        window.confirmed = False
        window.refresh()
        draft = window.export(tmp_path / "gui-draft.pdf")
        with draft.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert row["status"] == "review_required"
        assert row["length_mm"] == "" and row["CVAI_pct"] == ""
        with patch.object(window.view, "capture", side_effect=RuntimeError("unavailable")):
            assert window.report().image is None
            assert window.export(tmp_path / "no-image.pdf").exists()
    finally:
        window.close()


if __name__ == "__main__":
    check_native_export(Path(sys.argv[1]))
