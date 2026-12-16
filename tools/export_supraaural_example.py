"""Rebuild the confirmed supraaural teaching report from the normal phantom."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from saigak_orto.app import Workbench
from saigak_orto.demo import make_case
from saigak_orto.geometry import LATERAL_TITLES, load_stl


TARGETS = {
    "AboveEarL": (-62, 0, 21), "AboveEarR": (62, 0, 21),
    "Glabella": (0, 81, 21), "Opisthocranion": (0, -81, 21),
    "FrontotemporaleL": (-48, 57, 21), "FrontotemporaleR": (48, 57, 21),
    "LambdoidL": (-48, -57, 21), "LambdoidR": (48, -57, 21),
}


def export_example(destination: Path):
    application = QApplication.instance() or QApplication([])
    with TemporaryDirectory(prefix="saigak-supra-example-") as directory:
        stl, _ = make_case(Path(directory), "normal")
        mesh = load_stl(stl)
        points = {name: mesh.vertices[np.argmin(np.sum((mesh.vertices - target) ** 2, axis=1))]
                  for name, target in TARGETS.items()}
        assert set(points) == set(LATERAL_TITLES)
        window = Workbench()
        try:
            window.show()
            QTest.qWait(100)
            window.view.start()
            assert window.open_scan(stl, synthetic=True, auto_suggest=False, allow_saved=False)
            window.protocol_choice.setCurrentIndex(window.protocol_choice.findData("supraaural"))
            window.scan_id = "demo-normal-supraaural"
            window.lateral_points = points
            window.lateral_sources = dict.fromkeys(points, "manual")
            window.caliper_model_version = "Ручная разметка синтетического примера"
            window.mm_per_unit = 1.0
            window.confirmed = True
            window.refresh()
            assert window.status == "ok", window.reason
            window.view.set_view("perspective")
            QTest.qWait(100)
            destination.parent.mkdir(parents=True, exist_ok=True)
            window.export(destination)
            return window.report(include_image=False)
        finally:
            window.close()


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "docs" / "examples" / "demo-supraaural.pdf"
    result = export_example(output)
    print(output)
    print(result.measurement.values)
