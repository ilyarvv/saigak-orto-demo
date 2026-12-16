"""Conservative, local triangle visibility checks for proposed ear landmarks.

An ear indentation can legitimately lie behind an outer rim from one view.
Only a point hidden behind another surface over a range of lateral, anterior,
and elevated rays is flagged for explicit operator review. No coordinates are
changed or inferred by this module.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


# Directions face the patient-left/right side and tilt within that hemisphere.
# A single lateral occlusion is insufficient evidence of an inner-wall snap.
_ANGLES = ((0., 0.), (.30, 0.), (-.30, 0.), (.65, 0.), (-.65, 0.),
           (.30, .30), (.30, -.30), (-.30, .30), (-.30, -.30))


def _outer_gap(triangles, point, direction, near):
    """Farthest actual triangle intersection along a ray from ``point``."""
    a = triangles[:, 0]
    edge1 = triangles[:, 1] - a
    edge2 = triangles[:, 2] - a
    pvec = np.cross(direction, edge2)
    det = np.einsum("ij,ij->i", edge1, pvec)
    valid = np.abs(det) > 1e-10
    if not np.any(valid):
        return 0.
    a, edge1, edge2, pvec, det = (value[valid] for value in
                                    (a, edge1, edge2, pvec, det))
    relative = point - a
    inverse = 1. / det
    u = np.einsum("ij,ij->i", relative, pvec) * inverse
    qvec = np.cross(relative, edge1)
    v = qvec @ direction * inverse
    distance = np.einsum("ij,ij->i", edge2, qvec) * inverse
    hit = ((u >= -1e-8) & (v >= -1e-8) & (u + v <= 1. + 1e-8) &
           (distance > near))
    return float(np.max(distance[hit])) if np.any(hit) else 0.


def obscured_ear_points(mesh, pose, points):
    """Return ``{TrL/TrR: minimum_outer_gap}`` for persistently hidden points.

    ``mesh`` contains original triangle vertices; ``pose`` has unit axes
    (patient left, anterior, superior) and a positive ``scale``. The returned
    gap is in native STL units. All nine outward rays must hit other triangles
    at least ``0.025 * pose.scale`` beyond the candidate. A nearby fold or a
    notch visible obliquely is left unflagged. Call only on anatomy-gated raw
    ear points; the result is a source-quality flag, not a replacement point.
    """
    if not isinstance(points, Mapping):
        return {}
    try:
        vertices = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=int)
        axes = np.asarray(pose.axes, dtype=float)
        scale = float(pose.scale)
    except (AttributeError, TypeError, ValueError):
        return {}
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or
            faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces) or
            axes.shape != (3, 3) or not np.isfinite(axes).all() or
            not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4) or
            not np.isfinite(scale) or scale <= 0):
        return {}
    near = .002
    required_gap = .025
    result = {}
    for name, side in (("TrL", 1.), ("TrR", -1.)):
        if name not in points:
            continue
        point = np.asarray(points[name], dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            continue
        # Work in dimensionless head units. Determinants and intersection
        # tolerances then mean the same thing for mm-, m-, or scaled STL data.
        triangles = (vertices[faces] - point) / scale
        origin = np.zeros(3)
        side_axis = side * axes[:, 0]
        gaps = []
        for forward, elevation in _ANGLES:
            direction = side_axis + forward * axes[:, 1] + elevation * axes[:, 2]
            direction /= np.linalg.norm(direction)
            gap = _outer_gap(triangles, origin, direction, near)
            if gap <= required_gap:
                break
            gaps.append(gap)
        else:
            result[name] = float(min(gaps) * scale)
    return result
