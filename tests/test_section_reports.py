"""Synthetic posterior-section persistence and report contracts."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtPdf import QPdfDocument

from saigak_orto.reports import CSV_FIELDS, Report, _section_image, export_csv, export_pdf
from saigak_orto.storage import load_annotation, save_annotation


POINTS = {"Se": [0, 3, 0], "TrL": [2, 0, 0], "TrR": [-2, 0, 0]}
SOURCES = dict.fromkeys(POINTS, "manual")


def _save(path, **overrides):
    options = dict(scan_id="synthetic", sha256="a" * 64, points=POINTS, sources=SOURCES,
                   mm_per_unit=1, physician_reviewed=False, landmarks_confirmed=False,
                   model_version="test", synthetic=True)
    options.update(overrides)
    save_annotation(path, **options)


def test_legacy_annotation_loads_with_level3_defaults(tmp_path):
    path = tmp_path / "annotation.json"
    _save(path)
    legacy = json.loads(path.read_text(encoding="utf-8"))
    for key in ("section_mode", "occiput", "above", "posterior_sources"):
        del legacy[key]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_annotation(path)
    assert loaded["section_mode"] == "level3"
    assert loaded["occiput"] is None and loaded["above"] is None
    assert loaded["posterior_sources"] == {}


def test_custom_selection_roundtrip_and_confirmation_gate(tmp_path):
    path = tmp_path / "annotation.json"
    occiput, above = [0, -4, 1], [0, -4, 2]
    _save(path, section_mode="above", occiput=occiput,
          posterior_sources={"occiput": "estimated"})
    pending = load_annotation(path)
    assert pending["section_mode"] == "above" and pending["occiput"] == occiput
    assert pending["above"] is None and not pending["landmarks_confirmed"]
    assert pending["posterior_sources"] == {"occiput": "estimated"}
    with pytest.raises(ValueError, match="выбранного сечения"):
        _save(path, section_mode="above", occiput=occiput, landmarks_confirmed=True)
    with pytest.raises(ValueError, match="выбранного сечения"):
        _save(path, section_mode="through", landmarks_confirmed=True)
    _save(path, section_mode="above", occiput=occiput, above=above,
          posterior_sources={"occiput": "estimated", "above": "manual"},
          landmarks_confirmed=True, physician_reviewed=True)
    loaded = load_annotation(path)
    assert loaded["occiput"] == occiput and loaded["above"] == above
    assert loaded["posterior_sources"] == {"occiput": "estimated", "above": "manual"}
    assert loaded["landmarks_confirmed"] and loaded["physician_reviewed"]


def test_legacy_posterior_coordinates_default_to_manual(tmp_path):
    path = tmp_path / "annotation.json"
    _save(path, section_mode="through", occiput=[0, -4, 1])
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["posterior_sources"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_annotation(path)["posterior_sources"] == {"occiput": "manual"}


@pytest.mark.parametrize("sources", [{}, {"occiput": "suggested"}, {"above": "manual"}])
def test_explicit_posterior_sources_must_match_coordinates(tmp_path, sources):
    with pytest.raises(ValueError, match="источник"):
        _save(tmp_path / "annotation.json", section_mode="through", occiput=[0, -4, 1],
              posterior_sources=sources)


@pytest.mark.parametrize("bad", [[0, True, 1], [0, float("nan"), 1], [0, 1], "not a point"])
def test_invalid_posterior_coordinates_rejected(tmp_path, bad):
    with pytest.raises((ValueError, TypeError)):
        _save(tmp_path / "annotation.json", section_mode="through", occiput=bad)


@pytest.mark.parametrize("mode,title", [("above", "Выше затылочного бугра"),
                                         ("through", "По затылочному бугру")])
def test_custom_csv_uses_existing_reason_column(tmp_path, mode, title):
    path = tmp_path / "report.csv"
    values = dict.fromkeys(CSV_FIELDS[3:], 12)
    export_csv(path, Report(scan_id="synthetic", status="ok", section_mode=mode,
                            measurement=SimpleNamespace(values=values)))
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(CSV_FIELDS)
        row = next(reader)
    assert title in row["reason"] and row["length_mm"] == "12"
    export_csv(path, Report(scan_id="synthetic", status="rejected", reason="Контур неоднозначен",
                            section_mode=mode, measurement=SimpleNamespace(values=values)))
    with path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert "Контур неоднозначен" in row["reason"] and title in row["reason"]
    assert all(row[key] == "" for key in CSV_FIELDS[3:])


@pytest.mark.parametrize("mode,title", [("above", "Выше затылочного бугра"),
                                         ("through", "По затылочному бугру")])
def test_custom_pdf_names_section_and_selected_points(tmp_path, mode, title):
    path = tmp_path / "report.pdf"
    export_pdf(path, Report(scan_id="synthetic", status="review_required", section_mode=mode,
                            occiput=[0, -4, 1], above=[0, -4, 2], synthetic=True,
                            posterior_sources={"occiput": "estimated", "above": "manual"}))
    pdf = QPdfDocument()
    assert pdf.load(str(path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    assert f"Протокол краниометрии · {title}" in content
    assert "Затылочный" in content and "Точка выше затылочного" in content
    assert "(0; -4; 1)" in content and "(0; -4; 2)" in content
    assert "оценено по геометрии" in content and "поставлено оператором" in content
    assert "Передний конец сечения закреплён на уровне Level 3" in content
    assert "Длина, ширина, диагонали и периметр пересчитаны" in content
    assert "Level 3 · контур" not in content


def test_section_image_uses_selected_plane_frame():
    frame = SimpleNamespace(origin=np.zeros(3), left=np.array([1., 0., 0.]),
                            anterior=np.array([0., 1., 0.]))
    contour = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0], [-2, -2, 0]])
    chords = dict(length=np.array([[0, -2, 0], [0, 2, 0]]),
                  width=np.array([[-2, 0, 0], [2, 0, 0]]),
                  diagonal_1=np.array([[-1, -1, 0], [1, 1, 0]]),
                  diagonal_2=np.array([[1, -1, 0], [-1, 1, 0]]))
    measurement = SimpleNamespace(frame=None, section_frame=frame, contour=contour, chords=chords)
    assert not _section_image(measurement).isNull()
