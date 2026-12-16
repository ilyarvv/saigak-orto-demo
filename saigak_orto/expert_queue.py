"""Local, versioned review queue. No STL data or network request is copied here.

The queue stores an editable annotation snapshot and immutable reviewed sidecars.
Every mutation uses an interprocess lock and an optional optimistic revision check.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Mapping

from .geometry import (LANDMARKS, LATERAL_TITLES, SECTION_TITLES,
                       load_stl, measure, measure_supraaural)
from .storage import _validate, data_root, load_annotation

QUEUE_FORMAT = 1
QUEUE_STATUSES = frozenset({"pending", "in_review", "needs_changes", "approved", "rejected"})
SOURCE_STATUSES = frozenset({"ok", "review_required", "rejected"})
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ConflictError(ValueError):
    """A case changed after the caller read its revision."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _atomic_json(path: Path, value: Mapping, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive and path.exists():
            raise ConflictError(f"Версия разметки уже существует: {path.name}")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "r+b") as stream:
        if os.name == "nt":
            import msvcrt
            for attempt in range(100):
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 99:
                        raise TimeoutError("Очередь эксперта занята")
                    time.sleep(.05)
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


def _id(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} должен быть непустой строкой")
    return value.strip()


def _points(value: Mapping, names: set[str]) -> dict[str, list[float]]:
    if not isinstance(value, Mapping) or set(value) != names:
        raise ValueError(f"Ожидаются ориентиры: {', '.join(sorted(names))}")
    result = {}
    for name, xyz in value.items():
        try:
            xyz = tuple(xyz)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: нужны три координаты") from None
        if len(xyz) != 3:
            raise ValueError(f"{name}: нужны три координаты")
        numbers = []
        for coordinate in xyz:
            if isinstance(coordinate, bool) or not isinstance(coordinate, Real):
                raise ValueError(f"{name}: координаты должны быть числами")
            number = float(coordinate)
            if not math.isfinite(number):
                raise ValueError(f"{name}: координаты должны быть конечными")
            numbers.append(number)
        result[name] = numbers
    return result


class ExpertQueue:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else data_root() / "expert_queue"

    def _case_dir(self, case_id: str) -> Path:
        if not isinstance(case_id, str) or not _HEX64.fullmatch(case_id):
            raise ValueError("Некорректный ID случая")
        return self.root / "cases" / case_id

    def _read(self, case_id: str) -> dict:
        path = self._case_dir(case_id) / "case.json"
        with path.open(encoding="utf-8") as stream:
            case = json.load(stream)
        if case.get("format_version") != QUEUE_FORMAT or case.get("case_id") != case_id:
            raise ValueError("Повреждена карточка экспертной очереди")
        return case

    def _check_revision(self, case: dict, expected_revision: int | None) -> None:
        if expected_revision is not None and case["revision"] != expected_revision:
            raise ConflictError(f"Случай обновлён: ожидалась ревизия {expected_revision}, текущая {case['revision']}")

    def submit_case(self, scan_path: str | Path, *, scan_id: str, protocol: str,
                    status: str, reason: str = "", annotation: dict | str | Path | None = None,
                    patient_id: str | None = None, section_mode: str | None = None,
                    synthetic: bool | None = None, expected_revision: int | None = None) -> dict:
        """Queue or refresh one scan/protocol case; `status` is the source result.

        `annotation` is a validated application sidecar or its path. A missing STL
        can still be queued as a rejected case, but cannot enter model training.
        """
        scan_path = Path(scan_path).resolve()
        scan_id = _id(scan_id, "scan_id")
        if protocol not in {"section", "supraaural"}:
            raise ValueError("Неизвестная методика")
        if status not in SOURCE_STATUSES or not isinstance(reason, str):
            raise ValueError("Некорректный статус или причина")
        section_mode = (section_mode or "above") if protocol == "section" else "level3"
        if section_mode not in SECTION_TITLES:
            raise ValueError("Неизвестный режим сечения")
        sha = _digest(scan_path)
        key = sha or "missing:" + str(scan_path).casefold()
        case_id = hashlib.sha256(f"{key}\n{protocol}\n{section_mode}".encode()).hexdigest()
        directory = self._case_dir(case_id)
        if annotation is not None:
            draft = load_annotation(annotation, expected_sha256=sha) if isinstance(annotation, (str, Path)) else _validate(annotation, sha)
            if draft["scan_id"] != scan_id or draft["protocol"] != protocol:
                raise ValueError("Черновик относится к другому скану или методике")
            if protocol == "section" and draft["section_mode"] != section_mode:
                raise ValueError("Режим сечения черновика не совпадает")
            if sha is None:
                raise ValueError("Черновик требует доступного STL")
        else:
            draft = None
        if synthetic is None:
            synthetic = bool(draft and draft["synthetic"])
        if type(synthetic) is not bool or (draft and synthetic != draft["synthetic"]):
            raise ValueError("Признак synthetic не совпадает с разметкой")
        patient_key = hashlib.sha256(_id(patient_id, "patient_id").encode()).hexdigest() if patient_id else None
        with _locked(directory / ".lock"):
            path = directory / "case.json"
            if path.exists():
                case = self._read(case_id)
                self._check_revision(case, expected_revision)
                if case["sha256"] != sha or case["synthetic"] != synthetic:
                    raise ConflictError("Идентичность или происхождение случая изменились")
                if case["scan_id"] != scan_id:
                    raise ConflictError("scan_id случая изменился")
                if patient_key and case.get("patient_key") not in (None, patient_key):
                    raise ConflictError("Ключ пациента изменился")
            else:
                if expected_revision not in (None, 0):
                    raise ConflictError("Случай ещё не создан")
                case = {"format_version": QUEUE_FORMAT, "case_id": case_id,
                        "scan_id": scan_id, "scan_path": str(scan_path), "sha256": sha,
                        "protocol": protocol, "section_mode": section_mode,
                        "synthetic": synthetic, "patient_key": patient_key,
                        "created_at": _now(), "review_versions": [], "revision": 0}
            if draft is not None:
                _atomic_json(directory / "draft.json", draft)
                case["active_annotation"] = "draft.json"
            elif "active_annotation" not in case and sha is not None:
                blank = {"format_version": 1, "scan_id": scan_id, "sha256": sha,
                         "points": {}, "sources": {}, "mm_per_unit": None,
                         "physician_reviewed": False, "landmarks_confirmed": False,
                         "model_version": "Ручная разметка", "synthetic": synthetic,
                         "section_mode": section_mode, "protocol": protocol}
                _atomic_json(directory / "draft.json", _validate(blank, sha))
                case["active_annotation"] = "draft.json"
            case.update(source_status=status, source_reason=reason, scan_path=str(scan_path),
                        patient_key=patient_key or case.get("patient_key"),
                        status="pending", reason=reason, updated_at=_now(), revision=case["revision"] + 1)
            _atomic_json(path, case)
            return dict(case)

    def get_case(self, case_id: str) -> dict:
        case = self._read(case_id)
        active = case.get("active_annotation")
        case["annotation_path"] = str(self._case_dir(case_id) / active) if active else None
        return case

    def annotation_path(self, case_id: str) -> Path | None:
        path = self.get_case(case_id)["annotation_path"]
        return Path(path) if path else None

    def save_draft(self, case_id: str, annotation_path: str | Path, *,
                   expected_revision: int | None = None) -> dict:
        """Persist edits made after opening a queued case, without changing reviews."""
        directory = self._case_dir(case_id)
        with _locked(directory / ".lock"):
            case = self._read(case_id)
            self._check_revision(case, expected_revision)
            if case["sha256"] is None or _digest(Path(case["scan_path"])) != case["sha256"]:
                raise ValueError("STL отсутствует или изменился")
            incoming = load_annotation(annotation_path, expected_sha256=case["sha256"])
            if (incoming["scan_id"] != case["scan_id"] or incoming["protocol"] != case["protocol"] or
                    (case["protocol"] == "section" and incoming["section_mode"] != case["section_mode"]) or
                    incoming["synthetic"] != case["synthetic"]):
                raise ValueError("Разметка не соответствует случаю в очереди")
            active = case.get("active_annotation")
            previous = load_annotation(directory / active, expected_sha256=case["sha256"]) if active else None
            if incoming == previous:
                return self.get_case(case_id)
            incoming["physician_reviewed"] = False
            _atomic_json(directory / "draft.json", _validate(incoming, case["sha256"]))
            case.update(active_annotation="draft.json", status="in_review", updated_at=_now(),
                        revision=case["revision"] + 1)
            _atomic_json(directory / "case.json", case)
            return self.get_case(case_id)

    def list_cases(self, status: str | None = None) -> list[dict]:
        if status is not None and status not in QUEUE_STATUSES:
            raise ValueError("Неизвестный статус очереди")
        cases = []
        for path in (self.root / "cases").glob("*/case.json"):
            try:
                case = self._read(path.parent.name)
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                continue
            if status is None or case["status"] == status:
                case["annotation_path"] = str(path.parent / case["active_annotation"]) if case.get("active_annotation") else None
                cases.append(case)
        return sorted(cases, key=lambda item: (item["updated_at"], item["case_id"]), reverse=True)

    def set_status(self, case_id: str, status: str, *, reason: str = "",
                   reviewer_id: str | None = None, expected_revision: int | None = None) -> dict:
        if status not in QUEUE_STATUSES - {"approved"} or not isinstance(reason, str):
            raise ValueError("Некорректный статус или причина")
        if status in {"needs_changes", "rejected"} and not reason.strip():
            raise ValueError("Для отказа или доработки нужна причина")
        directory = self._case_dir(case_id)
        with _locked(directory / ".lock"):
            case = self._read(case_id)
            self._check_revision(case, expected_revision)
            if status in {"needs_changes", "rejected"} and case.get("active_annotation"):
                current = load_annotation(directory / case["active_annotation"], expected_sha256=case["sha256"])
                current["landmarks_confirmed"] = False
                current["physician_reviewed"] = False
                current["operator_rejection"] = reason if status == "rejected" else ""
                _atomic_json(directory / "draft.json", _validate(current, case["sha256"]))
                case["active_annotation"] = "draft.json"
            elif status == "in_review" and case.get("active_annotation") == "draft.json":
                current = load_annotation(directory / "draft.json", expected_sha256=case["sha256"])
                if current["operator_rejection"]:
                    current["operator_rejection"] = ""
                    _atomic_json(directory / "draft.json", _validate(current, case["sha256"]))
            case.update(status=status, reason=reason, updated_at=_now(), revision=case["revision"] + 1)
            if reviewer_id is not None:
                case["reviewer_key"] = hashlib.sha256(_id(reviewer_id, "reviewer_id").encode()).hexdigest()
            _atomic_json(directory / "case.json", case)
            return dict(case)

    def confirm_case(self, case_id: str, *, reviewer_id: str, points: Mapping,
                     mm_per_unit: float, reason: str = "", section_mode: str | None = None,
                     posterior_points: Mapping | None = None, independent: bool = False,
                     expected_revision: int | None = None) -> dict:
        """Append a reviewed sidecar. Each version is immutable after creation."""
        reviewer_key = hashlib.sha256(_id(reviewer_id, "reviewer_id").encode()).hexdigest()
        if not isinstance(reason, str) or type(independent) is not bool:
            raise ValueError("Некорректная заметка или происхождение эталона")
        directory = self._case_dir(case_id)
        with _locked(directory / ".lock"):
            case = self._read(case_id)
            self._check_revision(case, expected_revision)
            if case["sha256"] is None or _digest(Path(case["scan_path"])) != case["sha256"]:
                raise ValueError("STL отсутствует или изменился")
            mode = section_mode or case["section_mode"]
            if mode != case["section_mode"]:
                raise ValueError("Режим сечения случая нельзя менять при подтверждении")
            active = case.get("active_annotation")
            base = load_annotation(directory / active, expected_sha256=case["sha256"]) if active else None
            if base is None:
                raise ValueError("Нет черновика разметки")
            if case["protocol"] == "section":
                corrected = _points(points, set(LANDMARKS))
                old_points = dict(base["points"])
                old_sources = dict(base["sources"])
                base["points"] = corrected
                base["sources"] = {name: (old_sources.get(name, "manual")
                                           if old_points.get(name) == corrected[name] else "corrected")
                                   for name in corrected}
                posterior = dict(posterior_points) if posterior_points is not None else {
                    name: base[name] for name in ("occiput", "above") if base.get(name) is not None}
                if not set(posterior) <= {"occiput", "above"}:
                    raise ValueError("Некорректные задние ориентиры")
                old_posterior = {name: base.get(name) for name in ("occiput", "above")}
                old_sources = dict(base.get("posterior_sources", {}))
                for name in ("occiput", "above"):
                    base[name] = _points({name: posterior[name]}, {name})[name] if name in posterior else None
                base["posterior_sources"] = {
                    name: old_sources.get(name, "manual") if old_posterior[name] == base[name] else "manual"
                    for name in posterior}
            else:
                corrected = _points(points, set(LATERAL_TITLES))
                old_lateral = dict(base["lateral_points"])
                old_sources = dict(base["lateral_sources"])
                base["lateral_points"] = corrected
                base["lateral_sources"] = {
                    name: old_sources.get(name, "manual") if old_lateral.get(name) == corrected[name] else "corrected"
                    for name in corrected}
            base.update(mm_per_unit=mm_per_unit, landmarks_confirmed=True,
                        physician_reviewed=True, operator_rejection="", section_mode=mode)
            validated = _validate(base, case["sha256"])
            mesh = load_stl(case["scan_path"])
            if case["protocol"] == "section":
                measure(mesh, validated["points"], mm_per_unit, section_mode=mode,
                        occiput=validated["occiput"], above=validated["above"])
            else:
                measure_supraaural(mesh, mm_per_unit, validated["lateral_points"])
            number = len(case["review_versions"]) + 1
            relative = f"reviews/{number:04d}.json"
            _atomic_json(directory / relative, validated, exclusive=True)
            meta = {"version": number, "path": relative, "reviewer_key": reviewer_key,
                    "reviewed_at": _now(), "reason": reason, "independent": independent,
                    "revision_before": case["revision"]}
            case["review_versions"].append(meta)
            case.update(status="approved", reason=reason, reviewer_key=reviewer_key,
                        active_annotation=relative, updated_at=_now(), revision=case["revision"] + 1)
            _atomic_json(directory / "case.json", case)
            return self.get_case(case_id)

