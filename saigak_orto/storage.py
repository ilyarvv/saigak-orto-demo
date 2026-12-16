"""Validated, local-only landmark sidecars. Scan geometry is never stored here."""
from __future__ import annotations

import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import tempfile

from .geometry import LANDMARKS, LATERAL_TITLES, SECTION_TITLES

FORMAT_VERSION = 1
SOURCES = frozenset({"manual", "suggested", "estimated", "corrected"})
POSTERIOR_SOURCES = frozenset({"manual", "estimated"})
PROTOCOLS = frozenset({"section", "supraaural"})
LATERAL_POINTS = frozenset(LATERAL_TITLES)


def data_root() -> Path:
    """Return the per-user application directory, outside the scan folders."""
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return base / "Saigak-Orto"


def annotation_path(scan_id: str) -> Path:
    # Keep arbitrary file names and path separators out of the storage path.
    import hashlib
    if not isinstance(scan_id, str) or not scan_id.strip():
        raise ValueError("scan_id должен быть непустой строкой")
    name = hashlib.sha256(scan_id.encode("utf-8")).hexdigest()
    return data_root() / "annotations" / f"{name}.json"


def _validate(data: dict, expected_sha256: str | None = None) -> dict:
    required = {"format_version", "scan_id", "sha256", "points", "sources", "mm_per_unit",
                "physician_reviewed", "landmarks_confirmed", "model_version", "synthetic"}
    optional = {"section_mode", "occiput", "above", "posterior_sources", "operator_rejection",
                "protocol", "lateral_points", "lateral_sources", "caliper_model_version"}
    if not isinstance(data, dict) or not required <= set(data) or set(data) - required - optional:
        raise ValueError("Некорректная схема файла разметки")
    data = {**data, "section_mode": data.get("section_mode", "level3"),
            "occiput": data.get("occiput"), "above": data.get("above"),
            "operator_rejection": data.get("operator_rejection", ""),
            "protocol": data.get("protocol", "section"),
            "lateral_points": data.get("lateral_points", {}),
            "caliper_model_version": data.get("caliper_model_version")}
    if "lateral_sources" not in data:
        data["lateral_sources"] = ({name: "manual" for name in data["lateral_points"]}
                                   if isinstance(data["lateral_points"], dict) else {})
    if "posterior_sources" not in data:
        data["posterior_sources"] = {name: "manual" for name in ("occiput", "above")
                                     if data[name] is not None}
    if type(data["format_version"]) is not int or data["format_version"] != FORMAT_VERSION:
        raise ValueError("Неподдерживаемая версия файла разметки")
    for key in ("scan_id", "model_version"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Некорректное поле {key}")
    if not isinstance(data["sha256"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", data["sha256"]):
        raise ValueError("Некорректный SHA-256")
    if expected_sha256 is not None and data["sha256"].lower() != expected_sha256.lower():
        raise ValueError("Разметка относится к другому файлу: SHA-256 не совпадает")
    for key in ("physician_reviewed", "landmarks_confirmed", "synthetic"):
        if type(data[key]) is not bool:
            raise ValueError(f"{key} должен быть логическим значением")
    if not isinstance(data["operator_rejection"], str):
        raise ValueError("Некорректная причина отказа")
    if data["operator_rejection"] and not data["operator_rejection"].strip():
        raise ValueError("Причина отказа не может состоять из пробелов")
    if data["operator_rejection"] and data["physician_reviewed"]:
        raise ValueError("Отклонённый скан не может быть отмечен как проверенный врачом")
    if not isinstance(data["protocol"], str) or data["protocol"] not in PROTOCOLS:
        raise ValueError("Неизвестный метод разметки")
    lateral_points = data["lateral_points"]
    if not isinstance(lateral_points, dict) or not set(lateral_points) <= LATERAL_POINTS:
        raise ValueError("Некорректные краниометрические ориентиры")
    for name, coordinates in lateral_points.items():
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 3:
            raise ValueError(f"Точка {name}: ожидаются три координаты")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in coordinates):
            raise ValueError(f"Точка {name}: координаты должны быть конечными числами")
    lateral_sources = data["lateral_sources"]
    if not isinstance(lateral_sources, dict) or set(lateral_sources) != set(lateral_points):
        raise ValueError("Для каждого краниометрического ориентира требуется источник разметки")
    if any(not isinstance(source, str) or source not in SOURCES
           for source in lateral_sources.values()):
        raise ValueError("Неизвестный источник краниометрического ориентира")
    caliper_model_version = data["caliper_model_version"]
    if caliper_model_version is not None and (not isinstance(caliper_model_version, str)
                                               or not caliper_model_version.strip()):
        raise ValueError("Некорректная версия модели антропометрических точек")
    scale = data["mm_per_unit"]
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))
                              or not math.isfinite(scale) or scale <= 0):
        raise ValueError("Масштаб должен быть положительным конечным числом")
    points, sources = data["points"], data["sources"]
    if not isinstance(points, dict) or not isinstance(sources, dict) or set(points) != set(sources):
        raise ValueError("Для каждой точки требуется источник разметки")
    for name, coordinates in points.items():
        if name not in LANDMARKS:
            raise ValueError("Некорректное имя точки")
        if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 3:
            raise ValueError(f"Точка {name}: ожидаются три координаты")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in coordinates):
            raise ValueError(f"Точка {name}: координаты должны быть конечными числами")
        if not isinstance(sources[name], str) or sources[name] not in SOURCES:
            raise ValueError(f"Точка {name}: неизвестный источник")
    if not isinstance(data["section_mode"], str) or data["section_mode"] not in SECTION_TITLES:
        raise ValueError("Неизвестный способ выбора сечения")
    for name in ("occiput", "above"):
        coordinates = data[name]
        if coordinates is not None:
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 3:
                raise ValueError(f"Точка {name}: ожидаются три координаты")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for v in coordinates):
                raise ValueError(f"Точка {name}: координаты должны быть конечными числами")
    posterior_sources = data["posterior_sources"]
    selected_points = {name for name in ("occiput", "above") if data[name] is not None}
    if not isinstance(posterior_sources, dict) or set(posterior_sources) != selected_points:
        raise ValueError("Для каждой затылочной точки требуется источник разметки")
    if any(not isinstance(source, str) or source not in POSTERIOR_SOURCES
           for source in posterior_sources.values()):
        raise ValueError("Неизвестный источник затылочной точки")
    selected = data["occiput"] is not None and (data["section_mode"] != "above" or data["above"] is not None)
    if data["protocol"] == "supraaural":
        selected = set(lateral_points) == LATERAL_POINTS
    elif data["section_mode"] == "level3":
        selected = True
    if data["landmarks_confirmed"] and data["protocol"] == "section" and set(points) != set(LANDMARKS):
        raise ValueError("Для подтверждения нужны все три ориентира")
    if data["landmarks_confirmed"] and not selected:
        raise ValueError("Для подтверждения нужны точки выбранного сечения")
    if data["physician_reviewed"] and (not data["landmarks_confirmed"] or scale is None):
        raise ValueError("Для отметки врача нужны подтверждённые точки и масштаб")
    return data


def save_annotation(path: str | Path, *, scan_id: str, sha256: str, points: dict,
                    sources: dict, mm_per_unit: float | None, physician_reviewed: bool,
                    landmarks_confirmed: bool, model_version: str, synthetic: bool = False,
                    section_mode: str = "level3", occiput=None, above=None,
                    posterior_sources: dict | None = None, operator_rejection: str = "",
                    protocol: str = "section", lateral_points: dict | None = None,
                    lateral_sources: dict | None = None,
                    caliper_model_version: str | None = None) -> None:
    if any(isinstance(v, bool) for xyz in points.values() for v in xyz):
        raise ValueError("Координаты не могут быть логическими значениями")
    saved_lateral = {}
    for name, position in (lateral_points or {}).items():
        try:
            xyz = tuple(position)
        except TypeError as exc:
            raise ValueError(f"Точка {name}: ожидаются три координаты") from exc
        if len(xyz) != 3:
            raise ValueError(f"Точка {name}: ожидаются три координаты")
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in xyz):
            raise ValueError(f"Точка {name}: координаты должны быть числами")
        saved_lateral[name] = [float(v) for v in xyz]
    data = dict(format_version=FORMAT_VERSION, scan_id=scan_id, sha256=sha256,
                points={k: [float(v) for v in xyz] for k, xyz in points.items()},
                sources=dict(sources), mm_per_unit=mm_per_unit,
                physician_reviewed=physician_reviewed, landmarks_confirmed=landmarks_confirmed,
                model_version=model_version, synthetic=synthetic, section_mode=section_mode,
                operator_rejection=operator_rejection, protocol=protocol,
                lateral_points=saved_lateral,
                lateral_sources=({name: "manual" for name in saved_lateral}
                                 if lateral_sources is None else dict(lateral_sources)),
                caliper_model_version=caliper_model_version,
                occiput=None if occiput is None else list(occiput),
                above=None if above is None else list(above),
                posterior_sources=({name: "manual" for name, point in
                                    (("occiput", occiput), ("above", above)) if point is not None}
                                   if posterior_sources is None else dict(posterior_sources)))
    _validate(data)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_annotation(path: str | Path, *, expected_sha256: str | None = None) -> dict:
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Повреждённый JSON разметки") from exc
    return _validate(data, expected_sha256)
