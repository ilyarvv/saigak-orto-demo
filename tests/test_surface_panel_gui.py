"""Real Qt clicks through the exploratory surface map workflow."""

import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from saigak_orto.app import STYLE, Workbench
from saigak_orto.demo import make_case
from saigak_orto.geometry import anatomical_frame
from saigak_orto.surface_panel import SurfacePanel


LATERAL = {
    "AboveEarL": [-62, 0, 21], "AboveEarR": [62, 0, 21],
    "Glabella": [0, 81, 21], "Opisthocranion": [0, -81, 21],
    "FrontotemporaleL": [-48, 57, 21], "FrontotemporaleR": [48, 57, 21],
    "LambdoidL": [-48, -57, 21], "LambdoidR": [48, -57, 21],
}


def wait_for_map(app, panel, timeout=60):
    deadline = perf_counter() + timeout
    while perf_counter() < deadline:
        app.processEvents()
        if panel.result is not None or panel.failure:
            return
        sleep(.02)
    raise AssertionError("Map computation did not finish")


def click_toggle(panel):
    QTest.mouseClick(panel.toggle, Qt.MouseButton.LeftButton,
                     pos=QPoint(8, panel.toggle.height() // 2))


def select_map_regions(app, panel):
    combo = panel.regions
    labels = ("Весь свод", "Лоб", "Затылок")
    assert tuple(combo.itemText(i) for i in range(combo.count())) == labels
    for region in ("frontal", "occipital", "all"):
        combo.showPopup()
        app.processEvents()
        view = combo.view()
        for row in range(combo.count()):
            rect = view.visualRect(combo.model().index(row, 0)).adjusted(4, 3, -4, -3)
            assert view.viewport().rect().contains(rect)
            # Read the rendered row interior, excluding borders and focus outlines.
            image = view.viewport().grab(rect).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            rgb = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.width(), 4)[:, :, :3]
            assert np.count_nonzero(rgb.max(axis=2) < 150) >= 10, labels[row]
            assert np.count_nonzero(rgb.min(axis=2) > 225) >= 10, labels[row]
        index = combo.model().index(combo.findData(region), 0)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.visualRect(index).center())
        assert combo.currentData() == region
        assert panel.view.asymmetry_region == region


def section_and_supraaural_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    path, points = make_case(tmp_path / "fixtures", "normal")
    window = Workbench()
    window.show()
    app.processEvents()
    window.view.start()
    try:
        assert window.open_scan(path, synthetic=True, auto_suggest=False, allow_saved=False)
        panel = window.surface_panel
        assert panel.toggle.isEnabled()
        click_toggle(panel)
        assert panel.toggle.isChecked() and "масштаб" in panel.caption.text().lower()
        window.confirm_scale()
        assert panel.toggle.isChecked() and "ориентиры" in panel.caption.text().lower()
        for key, point in points.items():
            window.on_pick(key, point)
        assert not window.confirmed and window.status == "review_required"
        assert panel.toggle.isEnabled()
        assert panel.toggle.isChecked() and "Сравниваем" in panel.caption.text()
        wait_for_map(app, panel)
        assert panel.result is not None, panel.failure
        assert panel.result.valid.any() and window.view.asymmetry_visible
        assert not window.confirmed and window.report(include_image=False).measurement is None

        first_result = panel.result
        select_map_regions(app, panel)
        assert panel.result is first_result
        window.on_pick("Se", window.mesh.vertices[np.argmin(
            np.sum((window.mesh.vertices - (np.asarray(points["Se"]) + [0, 0, 6])) ** 2, axis=1))])
        assert not window.confirmed and panel.result is None
        assert window.view.asymmetry_result is None
        wait_for_map(app, panel)
        assert panel.result is not first_result
        click_toggle(panel)
        assert not panel.toggle.isChecked() and not window.view.asymmetry_visible

        section_result = panel.result
        window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
        assert panel.toggle.isEnabled() and not window.confirmed
        click_toggle(panel)
        assert panel.result is section_result and "Se, TrL, TrR" in panel.caption.text()
        other_path, _ = make_case(tmp_path / "other", "asymmetry")
        assert window.open_scan(other_path, synthetic=True, auto_suggest=False, allow_saved=False)
        assert not panel.toggle.isChecked() and panel.result is None
        assert window.view.asymmetry_result is None
        assert panel.toggle.isEnabled()
        click_toggle(panel)
        assert panel.toggle.isChecked() and "масштаб" in panel.caption.text().lower()
        window.confirm_scale()
        vertices = window.mesh.vertices
        picks = {key: vertices[np.argmin(np.sum((vertices - target) ** 2, axis=1))]
                 for key, target in LATERAL.items()}
        for key, point in picks.items():
            window.on_pick(key, point)
        assert window.measurement is not None and not window.confirmed
        assert panel.toggle.isEnabled(), panel.caption.text()
        assert panel.toggle.isChecked()
        wait_for_map(app, panel)
        assert panel.result is not None, panel.failure
        assert window.view.asymmetry_visible
        assert "8 краниометрических меток" in panel.caption.text()
        assert window.report(include_image=False).measurement is None
        caliper_result = panel.result
        corrected = vertices[np.argmin(np.sum(
            (vertices - (picks["Glabella"] + [0, 0, 6])) ** 2, axis=1))]
        window.on_pick("Glabella", corrected)
        assert not window.confirmed and panel.result is None
        wait_for_map(app, panel)
        assert panel.result is not caliper_result and window.view.asymmetry_visible
        fallback_result = panel.result
        window.points = {"Se": vertices[0], "TrL": vertices[0], "TrR": vertices[48]}
        window.refresh()
        assert panel.result is fallback_result
        assert panel.toggle.isChecked() and "8 краниометрических меток" in panel.caption.text()
    finally:
        window._dirty = False
        window.close()


def automatic_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = Workbench()
    window.show()
    app.processEvents()
    window.view.start()
    try:
        window.open_demo("auto")
        assert window.suggestion_active
        panel = window.surface_panel
        assert panel.toggle.isEnabled()
        click_toggle(panel)
        assert panel.toggle.isChecked() and "Ожидание" in panel.caption.text()
        deadline = perf_counter() + 90
        while window.suggestion_active and perf_counter() < deadline:
            app.processEvents()
            sleep(.02)
        assert not window.suggestion_active, window.suggestion_text.text()
        assert set(window.points) == {"Se", "TrL", "TrR"}
        assert not window.confirmed
        window.confirm_scale()
        assert panel.toggle.isEnabled(), panel.caption.text()
        assert panel.toggle.isChecked()
        wait_for_map(app, panel)
        assert panel.result is not None, panel.failure
        assert window.status == "review_required" and not window.confirmed
    finally:
        window.close()


@pytest.mark.skipif(os.name != "nt", reason="Real VTK window requires a Windows desktop")
@pytest.mark.parametrize("workflow", ["section", "automatic"])
def test_real_gui_map_workflow_in_desktop_process(tmp_path, workflow):
    env = os.environ.copy()
    env.pop("QT_QPA_PLATFORM", None)
    env["LOCALAPPDATA"] = str(tmp_path / "private")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), workflow, str(tmp_path)],
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr[-3000:]


def test_stale_map_jobs_and_error_state_are_visible_to_operator(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    class View:
        def __init__(self):
            self.map = None
            self.visible = False

        def set_asymmetry_map(self, result, **_kwargs):
            self.map = result
            self.visible = result is not None

        def set_asymmetry_visible(self, visible):
            self.visible = visible

    class Pool:
        def __init__(self):
            self.jobs = []

        def start(self, job):
            self.jobs.append(job)

    view, pool = View(), Pool()
    panel = SurfacePanel(view, pool)
    panel.show()
    app.processEvents()
    try:
        mesh = object()
        frame = anatomical_frame({"Se": [0, 1, 0], "TrL": [1, 0, 0], "TrR": [-1, 0, 0]})
        panel.sync(mesh, frame, 1., True)
        click_toggle(panel)
        assert len(pool.jobs) == 1 and "Сравниваем" in panel.caption.text()
        old = pool.jobs[0]
        shifted = anatomical_frame({"Se": [0, 2, 0], "TrL": [1, 0, 0], "TrR": [-1, 0, 0]})
        # An orientation change must invalidate the request before either job completes.
        panel.sync(mesh, shifted, 1., True)
        assert len(pool.jobs) == 1  # Same normalised frame; no unnecessary recompute.
        moved = anatomical_frame({"Se": [0, 1, 1], "TrL": [1, 0, 0], "TrR": [-1, 0, 0]})
        panel.sync(mesh, moved, 1., True)
        assert len(pool.jobs) == 2
        new = pool.jobs[1]
        old.signals.finished.emit(old.serial, SimpleNamespace(coverage=.9), "")
        app.processEvents()
        assert panel.result is None and panel.serial == new.serial
        new.signals.finished.emit(new.serial, None, "Поверхность непригодна для карты.")
        app.processEvents()
        assert panel.failure.startswith("Поверхность непригодна")
        assert panel.caption.isVisible() and panel.toggle.isChecked()
        assert view.map is None
        click_toggle(panel)
        click_toggle(panel)
        assert len(pool.jobs) == 3 and not panel.failure
        panel.sync(mesh, moved, 2., True)
        assert len(pool.jobs) == 4 and not panel.failure
        panel.sync(mesh, moved, 2., False, "Снимите отказ от скана.", selectable=False)
        assert not panel.toggle.isEnabled() and panel.caption.text() == "Снимите отказ от скана."
        assert not view.visible
        pool.jobs[3].signals.finished.emit(pool.jobs[3].serial, SimpleNamespace(coverage=.9), "")
        app.processEvents()
        assert panel.result is None and view.map is None
    finally:
        panel.shutdown()
        panel.close()


if __name__ == "__main__":
    target = Path(sys.argv[2])
    {"section": section_and_supraaural_workflow,
     "automatic": automatic_workflow}[sys.argv[1]](target)
