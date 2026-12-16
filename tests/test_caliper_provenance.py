"""Per-point caliper provenance survives sidecars and appears in PDF reports."""

import json

import pytest
from PySide6.QtPdf import QPdfDocument

from saigak_orto.reports import Report, export_pdf
from saigak_orto.storage import load_annotation, save_annotation


POINTS = {"AboveEarL": [1, 2, 3], "AboveEarR": [4, 5, 6]}
FIELDS = dict(scan_id="synthetic", sha256="a" * 64, points={}, sources={},
              mm_per_unit=None, physician_reviewed=False, landmarks_confirmed=False,
              model_version="landmark-v1", protocol="supraaural", synthetic=True)


def test_roundtrip_and_legacy_manual_default(tmp_path):
    path = tmp_path / "annotation.json"
    save_annotation(path, **FIELDS, lateral_points=POINTS,
                    lateral_sources={"AboveEarL": "suggested", "AboveEarR": "corrected"},
                    caliper_model_version="caliper-v2")
    loaded = load_annotation(path)
    assert loaded["lateral_sources"] == {"AboveEarL": "suggested", "AboveEarR": "corrected"}
    assert loaded["caliper_model_version"] == "caliper-v2"
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy.pop("lateral_sources")
    legacy.pop("caliper_model_version")
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_annotation(path)
    assert loaded["lateral_sources"] == dict.fromkeys(POINTS, "manual")
    assert loaded["caliper_model_version"] is None


@pytest.mark.parametrize("sources", [{}, {"AboveEarL": "suggested"},
                                         {"AboveEarL": "automatic", "AboveEarR": "manual"}])
def test_sources_must_match_present_points_without_replacing_sidecar(tmp_path, sources):
    path = tmp_path / "annotation.json"
    save_annotation(path, **FIELDS, lateral_points=POINTS)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="источник"):
        save_annotation(path, **FIELDS, lateral_points=POINTS, lateral_sources=sources)
    assert path.read_bytes() == original


def test_pdf_names_each_source_and_keeps_physician_review_separate(tmp_path):
    path = tmp_path / "report.pdf"
    export_pdf(path, Report(scan_id="synthetic", status="review_required",
                            protocol="supraaural", lateral_points=POINTS,
                            lateral_sources={"AboveEarL": "suggested", "AboveEarR": "corrected"},
                            caliper_model_version="caliper-v2", physician_reviewed=False))
    pdf = QPdfDocument()
    assert pdf.load(str(path)) == QPdfDocument.Error.None_
    content = "\n".join(pdf.getAllText(page).text() for page in range(pdf.pageCount()))
    compact = "".join(content.split())
    assert "предложеномоделью" in compact
    assert "исправленовручную" in compact
    assert "caliper-v2" in compact
    assert "НЕВЫПОЛНЕНА" in compact
