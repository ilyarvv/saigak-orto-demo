"""Opt-in caliper inference from independently stored, reviewed landmarks.

The released geometric predictor is called unchanged. Reviewed distributions
refine its eight proposals only when nearby observed surface supports them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.spatial import cKDTree

from .atlas_pose import _normalise
from .caliper_landmarks import predict_caliper_landmarks
from .geometry import GeometryError, LATERAL_TITLES, measure_supraaural

FORMAT = "caliper-reviewed-v1"


def load_reviewed_caliper_model(path: str | Path) -> dict:
    """Load a trusted local reviewed model; never unpickle external content."""
    raw = Path(path).read_bytes()
    model = json.loads(raw)
    if not isinstance(model, dict) or model.get("format") != FORMAT:
        raise ValueError("Несовместимая модель проверенных ориентиров")
    if not isinstance(model.get("model_id"), str) or not model["model_id"].startswith(FORMAT + "-"):
        raise ValueError("Отсутствует ID модели")
    payload = {key: value for key, value in model.items()
               if key not in {"model_id", "training_exclusions"}}
    if model["model_id"] != model_id(payload):
        raise ValueError("Контрольная сумма модели не совпадает")
    if not isinstance(model.get("source"), dict) or model["source"].get("clinical_labels", 0) < 1:
        raise ValueError("Модель не содержит проверенной разметки")
    regions = model.get("regions")
    if not isinstance(regions, dict) or set(regions) != set(LATERAL_TITLES):
        raise ValueError("Модель должна содержать восемь областей")
    for name, region in regions.items():
        if not isinstance(region, dict) or not isinstance(region.get("n"), int) or region["n"] < 1:
            raise ValueError(f"Нет проверенных меток {name}")
        center = np.asarray(region.get("center"), dtype=float)
        spread = np.asarray(region.get("spread"), dtype=float)
        if (center.shape != (3,) or spread.shape != (3,) or
                not np.isfinite(center).all() or not np.isfinite(spread).all() or np.any(spread < 0)):
            raise ValueError(f"Некорректная область {name}")
    return model


def predict_reviewed_caliper(mesh, model: Mapping, orientation=None) -> dict[str, np.ndarray]:
    """Refine baseline proposals with reviewed point distributions on the STL.

    Geometry validation can still abstain; no reviewed landmark is ever copied
    from a different scan. The caller must mark all output as unconfirmed.
    """
    if not isinstance(model, Mapping) or model.get("format") != FORMAT:
        raise ValueError("Несовместимая модель проверенных ориентиров")
    baseline = predict_caliper_landmarks(mesh, orientation=orientation)
    measured = measure_supraaural(mesh, 1., baseline)
    origin, scale, _, _, _ = _normalise(mesh)
    axes = np.column_stack((measured.frame.left, measured.frame.anterior, measured.frame.superior))
    vertices = np.asarray(mesh.vertices, dtype=float)
    local = (vertices - origin) @ axes / scale
    tree = cKDTree(local)
    candidate = dict(baseline)
    for name in LATERAL_TITLES:
        region = model["regions"][name]
        target = np.asarray(region["center"], dtype=float)
        baseline_local = (np.asarray(baseline[name]) - origin) @ axes / scale
        # A narrow local search prevents a learned prior from moving an endpoint
        # to a different anatomical part on an unfamiliar or cropped scan.
        if np.linalg.norm(target - baseline_local) > .18:
            continue
        distance, index = tree.query(target)
        if np.isfinite(distance) and distance <= .10:
            candidate[name] = vertices[int(index)].copy()
    try:
        measure_supraaural(mesh, 1., candidate)
    except GeometryError:
        return baseline
    return candidate


def model_id(payload: Mapping) -> str:
    """Deterministic ID for a JSON model before the `model_id` field is added."""
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8")
    return FORMAT + "-" + hashlib.sha256(serialized).hexdigest()[:12]
