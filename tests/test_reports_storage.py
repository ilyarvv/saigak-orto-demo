"""Persistence and export contracts; test fixtures contain no patient data."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from saigak_orto.reports import CSV_FIELDS, Report, export_csv, export_pair
from saigak_orto.storage import load_annotation, save_annotation


class AnnotationTests(unittest.TestCase):
    def test_roundtrip_and_scan_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.json"
            save_annotation(path, scan_id="синтетика.stl", sha256="a" * 64,
                            points={"Se": [1, 2, 3]}, sources={"Se": "manual"},
                            mm_per_unit=1, physician_reviewed=False, landmarks_confirmed=False,
                            model_version="test", synthetic=True)
            result = load_annotation(path, expected_sha256="a" * 64)
            self.assertEqual(result["points"]["Se"], [1, 2, 3])
            self.assertTrue(result["synthetic"])
            with self.assertRaises(ValueError):
                load_annotation(path, expected_sha256="b" * 64)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            result["mm_per_unit"] = float("nan")
            path.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_annotation(path)

    def test_invalid_point_never_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.json"
            path.write_text("original", encoding="utf-8")
            with self.assertRaises(ValueError):
                save_annotation(path, scan_id="fixture", sha256="a" * 64,
                                points={"p": [True, 2, 3]}, sources={"p": "manual"},
                                mm_per_unit=1, physician_reviewed=False,
                                landmarks_confirmed=True, model_version="test")
            self.assertEqual(path.read_text(), "original")

    def test_estimated_source_survives_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.json"
            save_annotation(path, scan_id="fixture", sha256="a" * 64,
                            points={"Se": [1, 2, 3]}, sources={"Se": "estimated"},
                            mm_per_unit=1, physician_reviewed=False, landmarks_confirmed=False,
                            model_version="atlas-v2")
            self.assertEqual(load_annotation(path)["sources"], {"Se": "estimated"})

    def test_operator_rejection_roundtrip_and_legacy_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.json"
            fields = dict(scan_id="fixture", sha256="a" * 64, points={}, sources={},
                          mm_per_unit=None, physician_reviewed=False,
                          landmarks_confirmed=False, model_version="manual")
            save_annotation(path, **fields, operator_rejection="Повреждённый контур")
            self.assertEqual(load_annotation(path)["operator_rejection"], "Повреждённый контур")
            legacy = json.loads(path.read_text(encoding="utf-8"))
            del legacy["operator_rejection"]
            path.write_text(json.dumps(legacy), encoding="utf-8")
            self.assertEqual(load_annotation(path)["operator_rejection"], "")

    def test_invalid_rejection_does_not_replace_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotation.json"
            fields = dict(scan_id="fixture", sha256="a" * 64, points={}, sources={},
                          mm_per_unit=None, physician_reviewed=False,
                          landmarks_confirmed=False, model_version="manual")
            save_annotation(path, **fields, operator_rejection="Проверить STL")
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                save_annotation(path, **fields, operator_rejection="   ")
            self.assertEqual(path.read_bytes(), original)


class CsvTests(unittest.TestCase):
    def test_exact_schema_and_refusal_blanking_even_if_measurements_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            report = Report(scan_id="Синтетика", status="refused", reason="Проверить контур",
                            measurement=SimpleNamespace(values={k: 123 for k in CSV_FIELDS[3:]}))
            export_csv(path, report)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], list(CSV_FIELDS))
            self.assertEqual(rows[1][:3], [report.scan_id, report.status, report.reason])
            self.assertEqual(rows[1][3:], [""] * 8)
            self.assertEqual(len(rows), 2)

    def test_ok_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            values = dict(zip(CSV_FIELDS[3:], (80, 4, 2.5, 150, 120, 160, 156, 430)))
            export_csv(path, Report(scan_id="fixture", status="ok", measurement=SimpleNamespace(values=values)))
            with path.open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["CVA_mm"], "4")
            self.assertEqual(row["section_perimeter_mm"], "430")

    def test_pair_rolls_back_csv_if_final_pdf_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "result.pdf"
            pdf.mkdir()  # A directory in the destination triggers a Windows replace failure.
            csv_path = pdf.with_suffix(".csv")
            csv_path.write_text("previous report", encoding="utf-8")
            report = Report(scan_id="fixture", status="rejected", reason="broken section")
            with patch("saigak_orto.reports.export_pdf", side_effect=lambda path, _: path.write_bytes(b"%PDF-1.5")):
                with self.assertRaises(OSError):
                    export_pair(pdf, report)
            self.assertEqual(csv_path.read_text(encoding="utf-8"), "previous report")


if __name__ == "__main__":
    unittest.main()
