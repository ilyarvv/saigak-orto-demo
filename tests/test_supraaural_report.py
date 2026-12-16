"""The teaching PDF and CSV expose only the confirmed supraaural measurement."""
import csv

import numpy as np

from PySide6.QtPdf import QPdfDocument
from PySide6.QtGui import QColor, QImage

from saigak_orto.demo import make_case
from saigak_orto.geometry import load_stl, measure_supraaural
from saigak_orto.reports import CSV_FIELDS, Report, _supraaural_image, export_pair, export_pdf
from tools.export_supraaural_example import TARGETS


def test_supraaural_example_has_data_bound_figure_and_no_section_grade(tmp_path):
    path = tmp_path / "demo-supraaural.pdf"
    stl, _ = make_case(tmp_path, "normal")
    mesh = load_stl(stl)
    points = {name: mesh.vertices[np.argmin(np.sum((mesh.vertices - target) ** 2, axis=1))]
              for name, target in TARGETS.items()}
    report = Report(scan_id="synthetic", status="ok", protocol="supraaural",
                    synthetic=True, mm_per_unit=1.0, lateral_points=points,
                    measurement=measure_supraaural(mesh, 1.0, points),
                    source_sha256=mesh.sha256)
    export_pair(path, report)
    assert report.source_sha256 and len(report.source_sha256) == 64
    diagram = _supraaural_image(report)
    assert not diagram.isNull()
    # D1 connects FtL (upper left) to LdR (lower right) in the same view
    # orientation as the GUI top image. This catches a mirrored projection.
    orange = QColor("#d28525").rgb()
    left_count = sum(diagram.pixel(x, y) == orange
                     for x in range(110, 300) for y in range(120, 265))
    right_count = sum(diagram.pixel(x, y) == orange
                      for x in range(360, 590) for y in range(120, 265))
    assert left_count > 20 and right_count == 0
    with path.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        row = next(reader)
        assert reader.fieldnames == list(CSV_FIELDS)
    assert row["status"] == "ok"
    assert row["section_perimeter_mm"] == ""
    assert abs(float(row["length_mm"]) - report.measurement.values["length_mm"]) < 1e-6
    pdf = QPdfDocument()
    assert pdf.load(str(path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    # Qt's PDF text extractor can insert spaces at glyph boundaries in a hash.
    assert report.source_sha256 in "".join(content.split())
    for token in ("надушная", "CI, %", "CVA, мм", "CVAI, %",
                  "EuL", "EuR", "FtL", "FtR", "LdL", "LdR", "Схема ориентиров и измерений"):
        assert token in content
    assert "Пороговые интервалы" not in content
    assert "Категория по CVAI" not in content
    assert "Периметр выбранного сечения" not in content


def test_pending_points_have_no_measured_chords(tmp_path):
    report = Report(scan_id="pending", status="review_required", protocol="supraaural",
                    lateral_points={"AboveEarL": (-60, 0, 20), "AboveEarR": (60, 0, 20)})
    assert not _supraaural_image(report).isNull()
    path = tmp_path / "pending.pdf"
    export_pdf(path, report)
    pdf = QPdfDocument()
    assert pdf.load(str(path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    assert "ИЗМЕРЕНИЕ НЕ ВЫДАНО" in content
    assert "Схема ориентиров и измерений" in content


def test_supraaural_gui_photo_uses_surface_map_caption(tmp_path):
    photo = QImage(80, 80, QImage.Format.Format_RGB32)
    photo.fill(QColor("#8c9da5"))
    report = Report(scan_id="map", status="review_required", protocol="supraaural",
                    image=photo, surface_map_note="Карта асимметрии, весь свод. Серый - нет парного измерения.")
    path = tmp_path / "map.pdf"
    export_pdf(path, report)
    pdf = QPdfDocument()
    assert pdf.load(str(path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    assert "Карта асимметрии, весь свод" in content
    assert content.count("Карта асимметрии") == 1
