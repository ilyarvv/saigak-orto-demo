"""Public API and batch export contracts; only synthetic meshes are used."""
import csv
import json
import subprocess
import sys
from unittest.mock import patch

import pytest
from PySide6.QtPdf import QPdfDocument

from saigak_orto.api import API_VERSION, analyze_scan, export_report
from saigak_orto.batch import process_directory
from saigak_orto.demo import make_auto_case, make_case
from saigak_orto.geometry import load_stl
from saigak_orto.storage import load_annotation, save_annotation
from saigak_orto.reports import Report, export_pdf
from types import SimpleNamespace


def _sidecar(stl, path, points, *, confirmed=True, sha256=None, scan_id=None):
    save_annotation(path, scan_id=scan_id or stl.stem, sha256=sha256 or load_stl(stl).sha256,
                    points=points, sources=dict.fromkeys(points, "manual"),
                    mm_per_unit=1.0, physician_reviewed=False,
                    landmarks_confirmed=confirmed, model_version="test", synthetic=True,
                    section_mode="level3")


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return next(csv.DictReader(stream))


def test_single_api_requires_confirmation_and_exports_blank_review(tmp_path):
    stl, points = make_case(tmp_path / "input", "normal")
    unannotated = analyze_scan(stl)
    assert unannotated.api_version == API_VERSION
    assert unannotated.status == "review_required" and unannotated.values == {}
    pdf, csv_path = export_report(unannotated, tmp_path / "review.pdf")
    assert pdf.is_file() and _csv(csv_path)["CI_pct"] == ""

    annotation = tmp_path / "approved.json"
    _sidecar(stl, annotation, points)
    approved = analyze_scan(stl, annotation=annotation)
    assert approved.status == "ok" and approved.values["CI_pct"] > 0
    assert set(approved.regional_values["volumes_ml"]) == {"Q1", "Q2", "Q3", "Q4"}
    _, csv_path = export_report(approved, tmp_path / "approved.pdf")
    assert float(_csv(csv_path)["CI_pct"]) == pytest.approx(approved.values["CI_pct"], abs=1e-7)


def test_invalid_sidecar_and_bad_stl_never_emit_measurements(tmp_path):
    stl, points = make_case(tmp_path, "normal")
    annotation = tmp_path / "wrong.json"
    _sidecar(stl, annotation, points, sha256="a" * 64)
    mismatch = analyze_scan(stl, annotation=annotation)
    assert mismatch.status == "rejected" and mismatch.values == {}
    assert "SHA-256" in mismatch.reason
    damaged = tmp_path / "damaged.stl"
    damaged.write_bytes(b"not stl")
    failed = analyze_scan(damaged)
    assert failed.status == "rejected" and failed.values == {}


def test_batch_continues_and_repeat_does_not_overwrite(tmp_path):
    source, target, sidecars = (tmp_path / name for name in ("input", "output", "annotations"))
    source.mkdir()
    sidecars.mkdir()
    stl, points = make_case(source, "normal")
    _sidecar(stl, sidecars / f"{stl.name}.json", points)
    (source / "damaged.stl").write_bytes(b"broken")
    manifest1, rows1 = process_directory(source, target, annotations=sidecars)
    assert len(rows1) == 2
    assert {row["status"] for row in rows1} == {"ok", "rejected"}
    assert all(row["export_error"] is None for row in rows1)
    assert all((target / row["pdf"]).is_file() for row in rows1)
    assert all((target / row["csv"]).is_file() for row in rows1)
    assert all(row["pdf"].startswith("scan-") and stl.stem not in row["pdf"] for row in rows1)
    rejected = next(row for row in rows1 if row["status"] == "rejected")
    assert _csv(target / rejected["csv"])["CVA_mm"] == ""
    before = {path.name: path.read_bytes() for path in target.iterdir()}
    manifest2, rows2 = process_directory(source, target, annotations=sidecars)
    assert manifest1 != manifest2
    assert {r["pdf"] for r in rows1}.isdisjoint({r["pdf"] for r in rows2})
    assert all((target / name).read_bytes() == contents for name, contents in before.items())
    assert json.loads(manifest2.read_text(encoding="utf-8"))["api_version"] == API_VERSION


def test_same_stem_in_recursive_folders_gets_unique_reports(tmp_path):
    source, target = tmp_path / "input", tmp_path / "output"
    first, _ = make_case(source / "a", "normal")
    second, _ = make_case(source / "b", "normal")
    assert first.name == second.name
    _, rows = process_directory(source, target, recursive=True)
    assert len(rows) == 2
    assert rows[0]["pdf"] != rows[1]["pdf"]
    assert all(row["status"] == "review_required" for row in rows)


def test_export_failure_is_recorded_and_next_scan_continues(tmp_path):
    source, target = tmp_path / "input", tmp_path / "output"
    first, _ = make_case(source, "normal")
    second, _ = make_case(source, "asymmetry")
    from saigak_orto import batch
    original = batch.export_report

    def fail_one(result, path):
        if result.source == first:
            raise OSError("disk full")
        return original(result, path)

    with patch.object(batch, "export_report", side_effect=fail_one):
        manifest, rows = process_directory(source, target)
    failed = next(row for row in rows if row["source"] == first.name)
    passed = next(row for row in rows if row["source"] == second.name)
    assert failed["export_error"] == "disk full" and failed["pdf"] is None
    assert passed["export_error"] is None and (target / passed["pdf"]).is_file()
    assert manifest.is_file()


def test_pdf_regional_section_does_not_change_csv_schema(tmp_path):
    stl, points = make_case(tmp_path / "input", "normal")
    annotation = tmp_path / "approved.json"
    _sidecar(stl, annotation, points)
    result = analyze_scan(stl, annotation=annotation)
    result.report.regional = SimpleNamespace(asr_pct=3.5, psr_pct=7.25,
                                           volumes_ml={name: 12.5 for name in ("Q1", "Q2", "Q3", "Q4")})
    pdf, csv_path = export_report(result, tmp_path / "regional.pdf")
    document = QPdfDocument()
    assert document.load(str(pdf)) == QPdfDocument.Error.None_
    content = "\n".join(document.getAllText(page).text() for page in range(document.pageCount()))
    assert "Объёмная симметрия лба и затылка" in content
    assert "100%" in content and "равные объёмы" in content
    assert "ASR" in content and "PSR" in content
    assert "10.3390/children9060788" in content
    assert "ASR_pct" not in _csv(csv_path)


def test_crown_quality_gate_withholds_confirmed_measurement(tmp_path):
    stl, points = make_case(tmp_path / "input", "normal")
    annotation = tmp_path / "approved.json"
    _sidecar(stl, annotation, points)
    with patch("saigak_orto.api._crown_warning", return_value="Возможна крупная потеря макушки"):
        result = analyze_scan(stl, annotation=annotation)
    assert result.status == "review_required"
    assert result.values == {} and result.regional_values == {}
    assert result.report.measurement is None


def test_raw_scan_suggestion_creates_unconfirmed_gui_sidecar(tmp_path):
    stl, _ = make_auto_case(tmp_path / "input")
    draft = tmp_path / "draft.json"
    result = analyze_scan(stl, suggest=True, mm_per_unit=1.0,
                          section_mode="above", draft_path=draft)
    saved = load_annotation(draft, expected_sha256=load_stl(stl).sha256)
    assert result.draft_path == draft
    assert result.status == "review_required" and result.values == {}
    assert saved["mm_per_unit"] == 1.0
    assert not saved["landmarks_confirmed"] and not saved["physician_reviewed"]
    assert saved["protocol"] == "section"
    assert set(saved["points"]) == {"Se", "TrL", "TrR"}
    with pytest.raises(FileExistsError):
        analyze_scan(stl, suggest=True, mm_per_unit=1.0, draft_path=draft)


def test_batch_suggestion_and_queue_are_isolated(tmp_path):
    from saigak_orto.expert_queue import ExpertQueue

    source, output = tmp_path / "input", tmp_path / "output"
    make_auto_case(source)
    (source / "bad.stl").write_bytes(b"broken")
    queue = ExpertQueue(tmp_path / "queue")
    with patch("saigak_orto.expert_queue.ExpertQueue", return_value=queue):
        manifest, rows = process_directory(source, output, suggest=True,
                                           mm_per_unit=1.0, queue=True)
    assert manifest.is_file() and len(rows) == 2
    good = next(row for row in rows if row["source"].startswith("demo-auto"))
    bad = next(row for row in rows if row["source"] == "bad.stl")
    assert good["draft"] and (output / good["draft"]).is_file()
    assert good["status"] == "review_required" and good["values"] == {}
    assert good["queue_case_id"] and good["queue_error"] is None
    assert bad["draft"] is None and bad["status"] == "rejected"
    assert bad["queue_case_id"] and bad["queue_error"] is None


def test_gui_hashed_sidecar_is_found_in_annotation_folder(tmp_path):
    source, target, sidecars = (tmp_path / name for name in ("input", "output", "annotations"))
    stl, points = make_case(source, "normal")
    sidecars.mkdir()
    mesh_sha = load_stl(stl).sha256
    scan_id = f"scan-{mesh_sha[:12]}"
    import hashlib
    sidecar = sidecars / (hashlib.sha256(scan_id.encode()).hexdigest() + ".json")
    _sidecar(stl, sidecar, points, scan_id=scan_id)
    _, rows = process_directory(source, target, annotations=sidecars)
    assert rows[0]["status"] == "ok" and rows[0]["annotation"] == str(sidecar)
    assert _csv(target / rows[0]["csv"])["scan_id"] == rows[0]["scan_id"]


def test_recursive_duplicate_names_use_matching_nested_sidecars(tmp_path):
    source, target, sidecars = (tmp_path / name for name in ("input", "output", "annotations"))
    first, points = make_case(source / "a", "normal")
    second, _ = make_case(source / "b", "normal")
    (sidecars / "a").mkdir(parents=True)
    (sidecars / "b").mkdir(parents=True)
    _sidecar(first, sidecars / "a" / f"{first.name}.json", points)
    _sidecar(second, sidecars / "b" / f"{second.name}.json", points)
    _, rows = process_directory(source, target, annotations=sidecars, recursive=True)
    assert all(row["status"] == "ok" for row in rows)
    assert {row["annotation"] for row in rows} == {
        str(sidecars / "a" / f"{first.name}.json"), str(sidecars / "b" / f"{second.name}.json")}


def test_two_batch_processes_never_replace_shared_output(tmp_path):
    source, target = tmp_path / "input", tmp_path / "output"
    make_case(source, "normal")
    cmd = [sys.executable, "-m", "saigak_orto.batch", str(source), str(target)]
    # Only check that output exists. Windows child processes may use a different
    # code page from a parent running in Python UTF-8 mode.
    a = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    b = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_a, err_a = a.communicate(timeout=60)
    out_b, err_b = b.communicate(timeout=60)
    assert a.returncode == b.returncode == 0, (err_a, err_b)
    assert out_a and out_b
    manifests = sorted(target.glob("batch-manifest*.json"))
    assert len(manifests) == 2
    rows = [json.loads(path.read_text(encoding="utf-8"))["items"][0] for path in manifests]
    assert rows[0]["pdf"] != rows[1]["pdf"]
    assert all((target / row["pdf"]).is_file() for row in rows)
