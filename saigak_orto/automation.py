"""Deterministic geometric landmark proposals in native STL coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .facial_profile import locate, principal_axes
from .geometry import GeometryError, LANDMARKS, snap_to_surface

VERSION = "pca-neck-nose-v1"
FEATURE_VERSION = "canonical-surface-v1"
PROFILE_VERSION = "pca-facial-profile-v2"


@dataclass
class Suggestion:
    points: dict[str, np.ndarray]
    reason: str
    version: str = VERSION
    orientation: dict[str, list[float]] | None = None
    face_anchors: dict[str, np.ndarray] | None = None
    estimated: tuple[str, ...] = ()


@dataclass
class Pose:
    origin: np.ndarray
    axes: np.ndarray  # columns: left, anterior, superior
    scale: float

    def encode(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) @ self.axes / self.scale

    def decode(self, points: np.ndarray) -> np.ndarray:
        return points * self.scale @ self.axes.T + self.origin

    def as_dict(self) -> dict[str, list[float]]:
        return {"origin": self.origin.tolist(), **{
            key: self.axes[:, i].tolist()
            for i, key in enumerate(("left", "anterior", "superior"))}}


def canonical_pose(mesh: Any, principal=None) -> Pose:
    """Use the original coordinate convention for trained v1 weights."""
    origin, scale, centered, eigvals, eigvecs = principal if principal is not None else principal_axes(mesh)
    if eigvals[0] <= 0 or np.min(np.diff(eigvals) / eigvals[1:]) < 0.025:
        raise GeometryError("Оси PCA неоднозначны; нужна ручная ориентация.")
    hypotheses: list[tuple[float, Pose]] = []
    for ai, si in permutations(range(3), 2):
        for anterior_sign, superior_sign in product((-1, 1), repeat=2):
            anterior = eigvecs[:, ai] * anterior_sign
            superior = eigvecs[:, si] * superior_sign
            # The shared protocol uses superior = anterior x left.
            left = np.cross(superior, anterior)
            axes = np.column_stack((left, anterior, superior))
            q = centered @ axes / scale
            low, high = np.quantile(q[:, 2], [0.01, 0.99])
            z = (q[:, 2] - low) / (high - low)
            bottom = q[(z > .02) & (z < .18)]
            middle = q[(z > .35) & (z < .65)]
            top = q[(z > .82) & (z < .98)]
            lower_face = q[(z > .20) & (z < .52)]
            upper_face = q[(z > .56) & (z < .82)]
            if min(map(len, (bottom, middle, top, lower_face, upper_face))) < 12:
                continue
            def width(a: np.ndarray) -> float:
                return float(np.diff(np.quantile(a[:, 0], [.05, .95]))[0])
            neck = width(bottom) / max(width(middle), 1e-9)
            neck_vs_top = width(bottom) / max(width(top), 1e-9)
            nose = float(np.quantile(lower_face[:, 1], .99)
                         - np.quantile(upper_face[:, 1], .95))
            front_back = float(np.quantile(lower_face[:, 1], .99)
                               + np.quantile(lower_face[:, 1], .01))
            if neck > .88 or neck_vs_top > .92 or nose < .025 or front_back < .015:
                continue
            order = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
            sq = q[order[::max(1, len(q) // 2500)]]
            mirrored = sq * np.array([-1., 1., 1.])
            symmetry = float(np.quantile(cKDTree(q).query(mirrored, workers=1)[0], .75))
            if symmetry > .055:
                continue
            score = (1 - neck) + 1.5 * nose + front_back - 2 * symmetry
            hypotheses.append((score, Pose(origin, axes, scale)))
    hypotheses.sort(key=lambda item: item[0], reverse=True)
    if not hypotheses:
        raise GeometryError("Не распознаны однозначные признаки шеи и носа; поставьте ориентиры вручную.")
    if len(hypotheses) > 1 and hypotheses[0][0] - hypotheses[1][0] < .08:
        raise GeometryError("Несколько анатомических ориентаций равновероятны; нужны ручные ориентиры.")
    return hypotheses[0][1]


def mesh_features(mesh: Any, pose: Pose | None = None) -> tuple[np.ndarray, Pose]:
    pose = pose or canonical_pose(mesh)
    q = pose.encode(np.unique(mesh.vertices, axis=0))
    features = list(np.quantile(q, [.01, .1, .25, .5, .75, .9, .99], axis=0).ravel())
    zlo, zhi = np.quantile(q[:, 2], [.01, .99])
    for lo, hi in zip(np.linspace(zlo, zhi, 9)[:-1], np.linspace(zlo, zhi, 9)[1:]):
        band = q[(q[:, 2] >= lo) & (q[:, 2] <= hi)]
        features.extend(np.quantile(band[:, :2], [.05, .5, .95], axis=0).ravel()
                        if len(band) else np.zeros(6))
    return np.asarray(features, dtype=float), pose


def points_from_target(mesh: Any, target: np.ndarray, pose: Pose) -> dict[str, np.ndarray]:
    target = np.asarray(target, dtype=float).reshape(3, 3)
    if not np.isfinite(target).all() or np.max(np.abs(target)) > 3:
        raise GeometryError("Модель вернула недопустимые координаты.")
    world = pose.decode(target)
    return {name: snap_to_surface(mesh, point) for name, point in zip(LANDMARKS, world)}


def suggest(mesh: Any, model: dict[str, Any] | None = None) -> Suggestion:
    if model is not None and "atlas_id" in model:
        from .atlas_model import predict
        return predict(mesh, model)
    from .ear_support import review_ear_support
    return review_ear_support(mesh, _suggest_legacy(mesh, model))


def _suggest_legacy(mesh: Any, model: dict[str, Any] | None) -> Suggestion:
    try:
        principal = principal_axes(mesh)
        if model is not None:
            if model.get("feature_version") != FEATURE_VERSION or model.get("version") != VERSION:
                raise GeometryError("Версия модели несовместима с алгоритмом.")
            try:
                pose = canonical_pose(mesh, principal)
            except GeometryError:
                pass  # The profile heuristic still runs when v1 pose fails.
            else:
                features, _ = mesh_features(mesh, pose)
                target = model["estimator"].predict(features[None, :])[0]
                return Suggestion(points_from_target(mesh, target, pose),
                                  "Точки модели. Проверьте ориентиры и стороны пациента.",
                                  f"{VERSION}/ExtraTrees", pose.as_dict())
        try:
            origin, scale, axes, target = locate(mesh, principal)
        except GeometryError as profile_error:
            try:
                pose = canonical_pose(mesh, principal)
            except GeometryError:
                raise profile_error from None
            q = pose.encode(np.asarray(mesh.vertices))
            low, high = np.quantile(q, [.02, .98], axis=0)
            span = high - low
            tragion_z = low[2] + .28 * span[2]
            target = np.array([
                [0., high[1], low[2] + .48 * span[2]],
                [high[0], 0., tragion_z],
                [low[0], 0., tragion_z]])
            return Suggestion(points_from_target(mesh, target, pose),
                              "Приблизительные точки по форме. Проверьте все три ориентира.",
                              VERSION, pose.as_dict())
        pose = Pose(origin, axes, scale)
        return Suggestion(points_from_target(mesh, target, pose),
                          "Предварительные точки по профилю лица. Проверьте Se, оба tragion и стороны.",
                          PROFILE_VERSION, pose.as_dict())
    except (GeometryError, ValueError, KeyError) as exc:
        return Suggestion({}, str(exc), PROFILE_VERSION)


def load_model(path: str | Path) -> dict[str, Any]:
    """Open numeric atlas weights or a locally trusted legacy joblib file."""
    if Path(path).suffix.lower() == ".npz":
        from .atlas_model import read_model
        return read_model(path)
    import joblib
    model = joblib.load(path)
    if not isinstance(model, dict) or model.get("version") != VERSION or model.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Unsupported model format/version")
    if "estimator" not in model or not hasattr(model["estimator"], "predict"):
        raise ValueError("Missing ExtraTrees estimator")
    return model
