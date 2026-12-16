"""Offline batch CLI for STL reports: python -m saigak_orto.batch."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .api import API_VERSION, analyze_scan, export_report


def _available_pdf(directory: Path, stem: str) -> Path:
    for number in range(1, 100000):
        suffix = "" if number == 1 else f"-{number}"
        candidate = directory / f"{stem}{suffix}.pdf"
        if not candidate.exists() and not candidate.with_suffix(".csv").exists():
            return candidate
    raise OSError("Не удалось выбрать свободное имя отчёта")


def _available_draft(directory: Path, stem: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for number in range(1, 100000):
        suffix = "" if number == 1 else f"-{number}"
        candidate = directory / f"{stem}{suffix}.json"
        if not candidate.exists():
            return candidate
    raise OSError("Не удалось выбрать свободное имя черновика")


def _annotation_for(path: Path, folder: Path | None, relative: Path) -> Path | None:
    if folder is None:
        return None
    candidates = [folder / relative.parent / f"{path.name}.json",
                  folder / relative.parent / f"{path.stem}.json",
                  folder / f"{path.name}.json", folder / f"{path.stem}.json"]
    try:
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        digest = sha.hexdigest()
    except OSError:
        digest = None
    if digest:
        for scan_id in (f"scan-{digest[:12]}", path.stem):
            candidates.append(folder / (hashlib.sha256(scan_id.encode("utf-8")).hexdigest() + ".json"))
    return next((candidate for candidate in candidates if candidate.is_file()), None)


@contextmanager
def _output_lock(path: Path):
    """Serialize output publication across batch processes on the same host."""
    try:
        with path.open("xb") as created:
            created.write(b"0")
    except FileExistsError:
        pass
    with path.open("r+b") as stream:
        if os.name == "nt":
            import msvcrt
            for attempt in range(600):
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 599:
                        raise TimeoutError("Папка отчётов занята")
                    time.sleep(.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def process_directory(source: str | Path, output: str | Path, *, annotations: str | Path | None = None,
                      recursive: bool = False, suggest: bool = False,
                      protocol: str = "section", section_mode: str = "above",
                      mm_per_unit: float | None = None,
                      model_path: str | Path | None = None,
                      queue: bool = False) -> tuple[Path, list[dict]]:
    source = Path(source)
    if not source.is_dir():
        raise ValueError(f"Нет папки STL: {source}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with _output_lock(output / ".batch.lock"):
        return _process_directory_unlocked(source, output, annotations=annotations,
                                           recursive=recursive, suggest=suggest,
                                           protocol=protocol, section_mode=section_mode,
                                           mm_per_unit=mm_per_unit,
                                           model_path=model_path, queue=queue)


def _process_directory_unlocked(source: str | Path, output: str | Path, *, annotations: str | Path | None = None,
                                recursive: bool = False, suggest: bool = False,
                                protocol: str = "section", section_mode: str = "above",
                                mm_per_unit: float | None = None,
                                model_path: str | Path | None = None,
                                queue: bool = False) -> tuple[Path, list[dict]]:
    """Process every STL independently and write a unique technical JSON manifest.

    Repeated runs append new report/manifest names and never replace old output.
    Annotation names are ``file.stl.json`` (preferred) or ``file.json``.
    """
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise ValueError(f"Нет папки STL: {source}")
    annotation_dir = Path(annotations) if annotations is not None else None
    if annotation_dir is not None and not annotation_dir.is_dir():
        raise ValueError(f"Нет папки разметок: {annotation_dir}")
    if suggest and (isinstance(mm_per_unit, bool) or not isinstance(mm_per_unit, (int, float))
                    or not math.isfinite(mm_per_unit) or mm_per_unit <= 0):
        raise ValueError("Для --suggest нужен положительный --mm-per-unit")
    paths = (source.rglob("*") if recursive else source.iterdir())
    scans = sorted((p for p in paths if p.is_file() and p.suffix.lower() == ".stl"),
                   key=lambda p: str(p.relative_to(source)).casefold())
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for path in scans:
        relative = path.relative_to(source).as_posix()
        identity = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]
        public_id = f"scan-{identity}"
        annotation = _annotation_for(path, annotation_dir, path.relative_to(source))
        suggestion_error = None
        if suggest and annotation is None:
            try:
                draft = _available_draft(output / "drafts", public_id)
                result = analyze_scan(path, suggest=True, mm_per_unit=mm_per_unit,
                                      protocol=protocol, section_mode=section_mode,
                                      model_path=model_path, draft_path=draft)
            except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                suggestion_error = str(exc)
                result = analyze_scan(path)
        else:
            result = analyze_scan(path, annotation=annotation)
        row = dict(source=relative, annotation=str(annotation) if annotation is not None else None,
                   scan_id=public_id, sha256=result.sha256,
                   status=result.status, reason=result.reason, warnings=list(result.report.warnings),
                   values=result.values, regional_values=result.regional_values,
                   regional_reason=result.report.regional_reason,
                   draft=str(result.draft_path.relative_to(output)) if result.draft_path else None,
                   suggestion_reason=result.suggestion_reason,
                   suggestion_error=suggestion_error,
                   queue_case_id=None, queue_error=None,
                   pdf=None, csv=None, export_error=None)
        try:
            pdf = _available_pdf(output, public_id)
            public_result = replace(result, report=replace(result.report, scan_id=public_id))
            exported_pdf, exported_csv = export_report(public_result, pdf)
            row["pdf"], row["csv"] = exported_pdf.name, exported_csv.name
        except (OSError, ValueError, RuntimeError, MemoryError) as exc:
            row["export_error"] = str(exc)
        if queue and result.status != "ok":
            try:
                from .expert_queue import ExpertQueue
                queue_annotation = result.draft_path
                if queue_annotation is None and annotation is not None and (
                        result.report.points or result.report.lateral_points or result.report.mm_per_unit is not None):
                    queue_annotation = annotation
                case = ExpertQueue().submit_case(
                    path, scan_id=result.report.scan_id, protocol=result.report.protocol,
                    status=result.status, reason=result.reason,
                    annotation=queue_annotation,
                    section_mode=result.report.section_mode, synthetic=result.report.synthetic)
                row["queue_case_id"] = case["case_id"]
            except (OSError, ValueError, RuntimeError, MemoryError) as exc:
                row["queue_error"] = str(exc)
        rows.append(row)
    manifest = _available_pdf(output, "batch-manifest").with_suffix(".json")
    # _available_pdf checks PDF/CSV occupancy; also protect existing JSON manifests.
    number = 2
    while manifest.exists():
        manifest = output / f"batch-manifest-{number}.json"
        number += 1
    payload = dict(api_version=API_VERSION, manifest_kind="local_technical_mapping",
                   created_utc=datetime.now(timezone.utc).isoformat(),
                   source_directory=str(source.resolve()), count=len(rows), items=rows)
    with manifest.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Папка с STL")
    parser.add_argument("output", type=Path, help="Папка PDF, CSV и manifest")
    parser.add_argument("--annotations", type=Path, help="Папка сохранённых JSON-разметок")
    parser.add_argument("--recursive", action="store_true", help="Обработать вложенные папки")
    parser.add_argument("--suggest", action="store_true", help="Создать неподтверждённые черновики ориентиров")
    parser.add_argument("--mm-per-unit", type=float, help="Миллиметров на единицу STL")
    parser.add_argument("--protocol", choices=("section", "supraaural"), default="section")
    parser.add_argument("--section-mode", choices=("above", "through", "level3"), default="above")
    parser.add_argument("--model", type=Path, help="Локальная модель предложений")
    parser.add_argument("--queue", action="store_true", help="Передать случаи на проверку в локальную очередь")
    args = parser.parse_args(argv)
    try:
        manifest, rows = process_directory(args.input, args.output, annotations=args.annotations,
                                           recursive=args.recursive, suggest=args.suggest,
                                           mm_per_unit=args.mm_per_unit, protocol=args.protocol,
                                           section_mode=args.section_mode, model_path=args.model,
                                           queue=args.queue)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(manifest)
    print(f"STL: {len(rows)}; экспорт не завершён: {sum(row['export_error'] is not None for row in rows)}")
    return 1 if any(row["export_error"] or row["queue_error"] or row["suggestion_error"] for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
