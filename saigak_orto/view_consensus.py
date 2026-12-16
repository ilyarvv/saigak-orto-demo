"""Conservative corroboration of observed landmarks across facial contexts.

The caller's localize_callback must run the ordinary anatomy-gated search on
each supplied context and return only raw STL coordinates it actually found.
This module neither transfers landmarks between views nor fills missing data
from an atlas. It only compares independent observations of the same surface.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


LANDMARKS = ("Se", "TrL", "TrR")
ANCHORS = ("nose_tip", "orbit_left", "orbit_right")
MAX_EXTRA_CONTEXTS = 4


def _point(value):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return array if array.shape == (3,) and np.isfinite(array).all() else None


def _frame(context):
    try:
        pose = context.pose
        axes = np.asarray(pose.axes, dtype=float)
        scale = float(pose.scale)
        anchors = context.anchors
    except (AttributeError, TypeError, ValueError):
        return None
    if (axes.shape != (3, 3) or not np.isfinite(axes).all() or
            not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4) or
            not np.isfinite(scale) or scale <= 0 or not isinstance(anchors, Mapping)):
        return None
    points = {name: _point(anchors.get(name)) for name in ANCHORS}
    if any(point is None for point in points.values()):
        return None
    if (points["orbit_left"] - points["orbit_right"]) @ axes[:, 0] <= .04 * scale:
        return None
    return axes, scale, points


def _same_face(primary, other):
    axes, scale, anchors = primary
    other_axes, other_scale, other_anchors = other
    if not .8 <= other_scale / scale <= 1.25:
        return False
    # All anatomical axes must retain their meaning; this also rejects a
    # left/right exchange and a rear-facing pose before any target is searched.
    if np.min(np.sum(axes * other_axes, axis=0)) < .82:
        return False
    errors = [np.linalg.norm(anchors[name] - other_anchors[name]) / scale
              for name in ANCHORS]
    return max(errors) < .14 and np.median(errors) < .09


def _distinct(a, b):
    # Tiny numerical changes to a pose do not provide a second observation.
    return np.min(np.sum(a * b, axis=0)) < .999


def _plausible(name, point, frame):
    axes, scale, anchors = frame
    nose = anchors["nose_tip"]
    left = anchors["orbit_left"]
    right = anchors["orbit_right"]
    mid = (left + right) / 2
    q = (point - mid) @ axes / scale
    nose_q = (nose - mid) @ axes / scale
    if name == "Se":
        eye_width = (left - right) @ axes[:, 0] / scale
        return (abs(q[0]) < .55 * eye_width and
                q[1] < nose_q[1] + .04 and
                q[2] > nose_q[2] + .01 and q[2] < .20)
    orbit_x = ((left if name == "TrL" else right) - mid) @ axes[:, 0] / scale
    side = 1 if name == "TrL" else -1
    return (side * q[0] > side * orbit_x + .015 and
            q[1] < nose_q[1] - .025 and
            nose_q[2] - .28 < q[2] < .24)


def _bilateral(points, axes):
    if "TrL" not in points or "TrR" not in points:
        return True
    span = (points["TrL"] - points["TrR"]) @ axes
    return span[0] > 0 and np.linalg.norm(span[1:]) < .38 * span[0]


def recover_observed(primary_context, contexts, existing_points, localize_callback, *, primary_observations=None):
    """Return missing landmarks confirmed in at least two distinct contexts.

    ``localize_callback(context)`` returns a mapping of anatomy-gated raw
    points, such as the result of fit_regions/localize_targets. At most four
    compatible, distinct contexts are searched. Any divergent observation for
    a label makes that label abstain. A directly measured primary proposal may
    be supplied as one observation. Existing points are never replaced.
    """
    primary = _frame(primary_context)
    if primary is None or not isinstance(existing_points, Mapping):
        return {}
    existing = {name: _point(existing_points[name]) for name in LANDMARKS
                if name in existing_points}
    if any(point is None for point in existing.values()):
        return {}
    missing = [name for name in LANDMARKS if name not in existing]
    if not missing:
        return {}

    selected = []
    for context in contexts:
        if context is primary_context:
            continue
        frame = _frame(context)
        if (frame is None or not _same_face(primary, frame) or
                not all(_distinct(frame[0], previous[1][0]) for previous in selected) or
                not _distinct(frame[0], primary[0])):
            continue
        selected.append((context, frame))
        if len(selected) == MAX_EXTRA_CONTEXTS:
            break
    if primary_observations:
        selected.insert(0, (primary_context, primary))
    if len(selected) < 2:
        return {}

    observations = {name: [] for name in missing}
    for context, frame in selected:
        found = primary_observations if context is primary_context else localize_callback(context)
        if not isinstance(found, Mapping):
            continue
        for name in missing:
            if name not in found:
                continue
            point = _point(found[name])
            if point is None or not _plausible(name, point, frame):
                # A reported target outside the independently observed facial
                # frame is conflicting evidence, not an absent observation.
                observations[name].append(None)
            else:
                observations[name].append(point)

    recovered = {}
    for name, evidence in observations.items():
        if len(evidence) < 2 or any(point is None for point in evidence):
            continue
        points = np.stack(evidence)
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        if np.max(distances) > .045 * primary[1]:
            continue
        # Return an observed raw point, never the average (which may be off
        # the surface). The medoid is stable when three or four views agree.
        candidate = points[np.argmin(distances.sum(axis=1))].copy()
        if _plausible(name, candidate, primary):
            recovered[name] = candidate
    # Check the pair together, including any existing contralateral ear. A
    # conflict between two new ears cannot be resolved by iteration order.
    if not _bilateral({**existing, **recovered}, primary[0]):
        recovered.pop("TrL", None)
        recovered.pop("TrR", None)
    return recovered
