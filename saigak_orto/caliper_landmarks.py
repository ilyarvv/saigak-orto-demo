"""Offline, review-required geometric estimates of the eight caliper endpoints.

The population file contains unlabeled shape-region statistics, not expert
anthropometric labels. No returned point is a confirmed anatomical landmark.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy.spatial import cKDTree

from .atlas_pose import _normalise
from .atlas_landmarks import _sellion
from .atlas_model import installed_path, predict, read_model, surface_sample
from .geometry import GeometryError, LATERAL_TITLES, anatomical_frame, measure_supraaural


CALIPER_MODEL_VERSION = "caliper-population-v1"
_MODEL_PATH = Path(__file__).with_name("models") / "caliper-population.json"


@lru_cache(maxsize=1)
def _face_model():
    path = installed_path()
    if path is None:
        raise GeometryError("Модель ориентации лица недоступна для циркуля.")
    try:
        return read_model(path)
    except (OSError, ValueError) as exc:
        raise GeometryError("Модель ориентации лица повреждена.") from exc


def _axes(orientation):
    if orientation is None:
        return None, None
    if hasattr(orientation, "axes"):
        axes = np.asarray(orientation.axes, dtype=float)
        return axes, None
    if not isinstance(orientation, Mapping):
        raise GeometryError("Некорректная ориентация головы для циркуля.")
    if all(k in orientation for k in ("Se", "TrL", "TrR")):
        frame = anatomical_frame(orientation)
        axes = np.column_stack((frame.left, frame.anterior, frame.superior))
        return axes, np.asarray(orientation["Se"], dtype=float)
    try:
        axes = np.column_stack([np.asarray(orientation[k], dtype=float)
                                for k in ("left", "anterior", "superior")])
    except (KeyError, ValueError, TypeError) as exc:
        raise GeometryError("Некорректная ориентация головы для циркуля.") from exc
    points = orientation.get("section_points")
    se = np.asarray(points["Se"], dtype=float) if isinstance(points, Mapping) and "Se" in points else None
    return axes, se


def _validated_axes(axes):
    if axes.shape != (3, 3) or not np.isfinite(axes).all():
        raise GeometryError("Некорректные оси головы для циркуля.")
    if np.max(np.abs(axes.T @ axes - np.eye(3))) > .06 or np.linalg.det(axes) > -.9:
        raise GeometryError("Оси головы для циркуля не ортонормированы.")
    return axes


def _prior(priors):
    if priors is None:
        try:
            priors = json.loads(_MODEL_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GeometryError("Модель ориентиров циркуля недоступна или повреждена.") from exc
    if not isinstance(priors, Mapping) or priors.get("format") != CALIPER_MODEL_VERSION or not isinstance(priors.get("regions"), Mapping):
        raise GeometryError("Версия модели ориентиров циркуля несовместима.")
    source = priors.get("source", {})
    if (not isinstance(source, Mapping) or source.get("unique_sha256") != 100 or
            source.get("clinical_labels") != 0):
        raise GeometryError("Модель ориентиров циркуля не соответствует обучающему набору.")
    try:
        for name in LATERAL_TITLES:
            region = priors["regions"][name]
            center = np.asarray(region["center"], dtype=float)
            spread = np.asarray(region["spread"], dtype=float)
            if (center.shape != (3,) or spread.shape != (3,) or not np.isfinite(center).all()
                    or not np.isfinite(spread).all() or np.any(spread < 0) or region["n"] < 50):
                raise ValueError(name)
        radii = priors["rotation_invariant_principal_radii"]
        bounds = np.asarray(radii["bounds_05_95"], dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or radii["n"] != 100:
            raise ValueError("principal_radii")
    except (KeyError, TypeError, ValueError) as exc:
        raise GeometryError("Модель ориентиров циркуля повреждена.") from exc
    return priors


def _shape_supported(mesh, scale, prior):
    fitted = prior.get("rotation_invariant_principal_radii")
    if not fitted:
        raise GeometryError("Модель циркуля не содержит распределения формы головы.")
    sample = surface_sample(mesh)
    radii = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(sample.T)), 0)) / scale
    lower, upper = np.asarray(fitted["bounds_05_95"], dtype=float)
    spread = np.asarray(fitted["spread"], dtype=float)
    if lower.shape != (3,) or upper.shape != (3,) or spread.shape != (3,) or not np.isfinite(radii).all():
        raise GeometryError("Модель циркуля содержит некорректные пропорции.")
    margin = np.maximum(4 * spread, .08)
    if np.any(radii < lower - margin) or np.any(radii > upper + margin):
        raise GeometryError("Форма или полнота поверхности выходит за область модели циркуля.")


def _region_mask(q, low, span, name, priors):
    """Wide empirical gate; all extrema are still selected from observed skin."""
    region = priors.get("regions", {}).get(name)
    if region is None:
        return np.ones(len(q), dtype=bool)
    center = np.asarray(region.get("center"), dtype=float)
    spread = np.asarray(region.get("spread"), dtype=float)
    if center.shape != (3,) or spread.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(spread).all():
        raise GeometryError("Некорректные области модели ориентиров циркуля.")
    # Model coordinates are in _normalise scale; use a generous region so the
    # unlabeled fit cannot silently override the observed surface extremum.
    return (np.abs(q - center) <= np.maximum(5 * spread, .15 * span)).all(axis=1)


def _pick(q, allowed, target, scale, objective, *, minimum=10):
    ids = np.flatnonzero(allowed)
    if len(ids) < minimum:
        raise GeometryError("Недостаточно видимой поверхности в области ориентира циркуля.")
    distance = np.sum(((q[ids] - target) / scale) ** 2, axis=1)
    value = objective(q[ids]) - .12 * distance
    return int(ids[np.argmax(value)])


def _support(q, index, span, boundary_tree, surface_tree, mesh):
    # A point on the edge of an open scan cannot be a reliable caliper end.
    if boundary_tree is not None:
        if boundary_tree.query(mesh.vertices[index])[0] < .025 * mesh.diagonal:
            raise GeometryError("Ориентир циркуля близок к открытому краю скана.")
    distances = surface_tree.query(q[index], k=min(12, len(q)))[0]
    if distances[-1] > .09 * float(np.max(span)):
        raise GeometryError("В области ориентира циркуля поверхность слишком разрежена.")


def _paired_width(q, masks, mid, span):
    """Find the widest left/right vault pair at comparable AP and height."""
    sides = []
    for side, mask in ((1, masks[0]), (-1, masks[1])):
        ids = np.flatnonzero(mask)
        if len(ids) < 20:
            raise GeometryError("Не видны обе теменные области для ширины циркуля.")
        order = np.argsort(side * (q[ids, 0] - mid))[-min(700, len(ids)):]
        sides.append(ids[order])
    left, right = sides
    tree = cKDTree(q[right, 1:] / span[1:])
    distance, neighbors = tree.query(q[left, 1:] / span[1:], k=min(24, len(right)),
                                     distance_upper_bound=.105, workers=1)
    if distance.ndim == 1:
        distance, neighbors = distance[:, None], neighbors[:, None]
    valid = np.isfinite(distance)
    if not valid.any():
        raise GeometryError("Нет парной теменной поверхности на общей высоте.")
    li, slot = np.nonzero(valid)
    ri = right[neighbors[li, slot]]
    width = q[left[li], 0] - q[ri, 0]
    # Compare true transverse widths. A very small same-level adjustment only
    # breaks ties; it cannot pull Eu toward a fixed population target.
    score = width / span[0] - .015 * distance[li, slot]
    best = int(np.argmax(score))
    return int(left[li[best]]), int(ri[best])


def _outer_brow(q, eye, side, spacing, span):
    """Observed eye center to same-side outer eyebrow search corridor."""
    lateral = side * (q[:, 0] - eye[0])
    gate = (lateral > .20 * spacing) & (lateral < .72 * spacing)
    target = np.array([eye[0] + side * .35 * spacing,
                       eye[1], eye[2] + .045 * span[2]])
    return target, gate


def predict_caliper_landmarks(mesh, orientation=None, priors=None) -> dict[str, np.ndarray]:
    """Estimate all eight caliper endpoints or abstain with ``GeometryError``.

    ``orientation`` is a section-point mapping, a suggestion orientation mapping,
    or a pose with ``axes``. Returned values are original-coordinate mesh
    vertices; they require operator review before any measurement is accepted.
    """
    prior = _prior(priors)
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 500 or not np.isfinite(vertices).all():
        raise GeometryError("Недостаточно корректной поверхности головы для циркуля.")
    origin, scale, _, _, _ = _normalise(mesh)
    _shape_supported(mesh, scale, prior)
    axes, se = _axes(orientation)
    if axes is None:
        suggestion = predict(mesh, _face_model())
        if suggestion.orientation is None:
            raise GeometryError("Не распознана ориентация лица для циркуля.")
        orientation = dict(suggestion.orientation)
        orientation["face_anchors"] = suggestion.face_anchors or {}
        orientation["section_points"] = suggestion.points
        axes, se = _axes(orientation)
    axes = _validated_axes(np.asarray(axes, dtype=float))
    q = (vertices - origin) @ axes / scale
    low, high = np.quantile(q, [.01, .99], axis=0)
    span = high - low
    if np.min(span) <= 0 or span[0] / span[2] < .45 or span[0] / span[2] > 1.55:
        raise GeometryError("Пропорции поверхности не поддерживают ориентиры циркуля.")
    mid = .5 * (low[0] + high[0])
    try:
        se_index, _, _ = _sellion(q, mid, low, span, None)
        root = q[se_index]
    except GeometryError as exc:
        anchors = orientation.get("face_anchors") if isinstance(orientation, Mapping) else None
        if se is None or not isinstance(anchors, Mapping) or not all(k in anchors for k in ("nose_tip", "orbit_left", "orbit_right")):
            raise GeometryError("Не подтверждена область корня носа для циркуля.") from exc
        nose_q = (np.asarray(anchors["nose_tip"], dtype=float) - origin) @ axes / scale
        orbit_l = (np.asarray(anchors["orbit_left"], dtype=float) - origin) @ axes / scale
        orbit_r = (np.asarray(anchors["orbit_right"], dtype=float) - origin) @ axes / scale
        root = (se - origin) @ axes / scale
        if not (nose_q[2] + .02 * span[2] < root[2] < min(orbit_l[2], orbit_r[2]) + .10 * span[2]
                and abs(root[0] - mid) < .09 * span[0]
                and root[1] > low[1] + .55 * span[1]):
            raise GeometryError("Se и признаки лица не согласуются для циркуля.") from exc
    if se is not None:
        se_q = (se - origin) @ axes / scale
        if abs(se_q[2] - root[2]) > .11 * span[2] or abs(se_q[1] - root[1]) > .15 * span[1]:
            raise GeometryError("Se не находится у корня носа; ориентация для циркуля требует проверки.")
    anchors = orientation.get("face_anchors") if isinstance(orientation, Mapping) else None
    eyes = None
    if isinstance(anchors, Mapping) and all(k in anchors for k in ("orbit_left", "orbit_right")):
        left_eye = (np.asarray(anchors["orbit_left"], dtype=float) - origin) @ axes / scale
        right_eye = (np.asarray(anchors["orbit_right"], dtype=float) - origin) @ axes / scale
        spacing = left_eye[0] - right_eye[0]
        if (.14 * span[0] < spacing < .42 * span[0] and
                abs(left_eye[2] - right_eye[2]) < .10 * span[2]):
            eyes = {"L": left_eye, "R": right_eye}
    face_z = root[2] + .065 * span[2]
    # The glabella lies above the nasal root, between the eyebrows. Ft is
    # projected to the outer lateral brow at a comparable height.
    wanted = {}
    wanted["Glabella"] = (np.array([mid, high[1], face_z]),
                           np.array([.04, .10, .045]) * span,
                           (np.abs(q[:, 0] - mid) < .065 * span[0]) &
                           (np.abs(q[:, 2] - face_z) < .055 * span[2]) &
                           (q[:, 1] > low[1] + .65 * span[1]),
                           lambda p: p[:, 1] / span[1])
    for suffix, side in (("L", 1), ("R", -1)):
        eye = eyes[suffix] if eyes is not None else None
        if eye is None:
            # Without an observed orbital anchor, use a broad anatomical
            # lateral-brow corridor; it remains explicitly unverified.
            ft_x = mid + side * .24 * span[0]
            ft_z = root[2] + .085 * span[2]
            ft_y = root[1] - .08 * span[1]
            x_gate = ((side * (q[:, 0] - mid) > .18 * span[0]) &
                      (side * (q[:, 0] - mid) < .37 * span[0]))
        else:
            eye_spacing = eyes["L"][0] - eyes["R"][0]
            target, x_gate = _outer_brow(q, eye, side, eye_spacing, span)
            ft_x, ft_y, ft_z = target
            # Ft must be lateral to the individual orbital center, not merely
            # lateral to the head midline. The outer brow is above that eye.
        wanted["Frontotemporale" + suffix] = (
            np.array([ft_x, ft_y, ft_z]), np.array([.065, .12, .055]) * span,
            x_gate &
            (np.abs(q[:, 2] - ft_z) < .075 * span[2]) &
            (q[:, 1] > low[1] + .54 * span[1]),
            lambda p, side=side: p[:, 1] / span[1] + .1 * side * p[:, 0] / span[0])
    # Op is the posterior *midline* at approximately glabella height. The
    # broad vault and posterior shell, not the nose or ears, bound the search.
    wanted["Opisthocranion"] = (
        np.array([mid, low[1], face_z]), np.array([.07, .10, .065]) * span,
        (np.abs(q[:, 0] - mid) < .075 * span[0]) &
        (np.abs(q[:, 2] - face_z) < .085 * span[2]) &
        (q[:, 1] < low[1] + .35 * span[1]),
        lambda p: -p[:, 1] / span[1])
    for suffix, side in (("L", 1), ("R", -1)):
        # The lambdoid suture is not visible on an STL. This is a broad
        # posterior-side surface projection, explicitly an estimate.
        ld_z = low[2] + .62 * span[2]
        wanted["Lambdoid" + suffix] = (
            np.array([mid + side * .23 * span[0], low[1] + .13 * span[1], ld_z]),
            np.array([.09, .12, .095]) * span,
            (side * (q[:, 0] - mid) > .13 * span[0]) &
            (side * (q[:, 0] - mid) < .37 * span[0]) &
            (q[:, 1] < low[1] + .38 * span[1]) &
            (np.abs(q[:, 2] - ld_z) < .14 * span[2]),
            lambda p: -p[:, 1] / span[1])
    boundary = getattr(mesh, "boundary_indices", None)
    boundary_tree = cKDTree(vertices[np.asarray(boundary, dtype=int)]) if boundary is not None and len(boundary) else None
    surface_tree = cKDTree(q)
    eu_masks = []
    for name, side in (("AboveEarL", 1), ("AboveEarR", -1)):
        eu_masks.append((side * (q[:, 0] - mid) > .29 * span[0]) &
                        (q[:, 2] > low[2] + .52 * span[2]) &
                        (q[:, 2] < low[2] + .88 * span[2]) &
                        (q[:, 1] > low[1] + .18 * span[1]) &
                        (q[:, 1] < low[1] + .76 * span[1]) &
                        _region_mask(q, low, span, name, prior))
    eu_l, eu_r = _paired_width(q, eu_masks, mid, span)
    points = {"AboveEarL": vertices[eu_l].copy(), "AboveEarR": vertices[eu_r].copy()}
    for index in (eu_l, eu_r):
        _support(q, index, span, boundary_tree, surface_tree, mesh)
    for name in LATERAL_TITLES:
        if name in points:
            continue
        target, width, local, objective = wanted[name]
        allowed = local & _region_mask(q, low, span, name, prior)
        try:
            index = _pick(q, allowed, target, width, objective)
        except GeometryError as exc:
            raise GeometryError(f"Недостаточно поверхности для {name}.") from exc
        _support(q, index, span, boundary_tree, surface_tree, mesh)
        points[name] = vertices[index].copy()
    # The protocol checks side labels, distinct endpoints, and positive spans.
    measure_supraaural(mesh, 1., points)
    return points
