"""Geometric posterior skin proposals from observed sagittal triangles.

These are navigation aids, not anatomical labels or clinical measurements.
The occiput proposal is the median height of the broadest near-deepest
posterior plateau between 15% and 65% of height above Level 0. The upper
proposal lies 35% of the remaining vault height above that point, on the
same sagittal (or a valid manually selected lateral) meridian. Each returned
point is interpolated on an actual triangle; absent posterior surface yields
no proposal. The user must check and may replace both points.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from .geometry import Frame, Mesh, snap_to_surface


def _sagittal_segments(local: np.ndarray, faces: np.ndarray, lateral: float,
                       tolerance: float) -> np.ndarray:
    """Measured (anterior, superior) segments at a fixed lateral coordinate."""
    faces = np.asarray(faces, dtype=int)
    x = local[faces, 0] - lateral
    x[np.abs(x) <= tolerance] = 0.
    crosses = (x.min(axis=1) <= 0) & (x.max(axis=1) >= 0)
    triangles = local[faces[crosses]]
    x = x[crosses]
    if not len(triangles):
        return np.empty((0, 2, 2), dtype=float)
    hit = np.zeros((len(triangles), 3, 2), dtype=float)
    valid = np.zeros((len(triangles), 3), dtype=bool)
    for edge, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        start, end = x[:, i], x[:, j]
        delta = end - start
        crosses = (np.abs(delta) > tolerance) & (start * end <= 0)
        fraction = np.divide(-start, delta, out=np.zeros(len(delta)), where=crosses)
        hit[:, edge] = triangles[:, i, 1:] + fraction[:, None] * (
            triangles[:, j, 1:] - triangles[:, i, 1:])
        valid[:, edge] = crosses & (fraction >= -1e-8) & (fraction <= 1 + 1e-8)
    pairs = ((0, 1), (1, 2), (0, 2))
    separation = np.column_stack([np.sum((hit[:, i] - hit[:, j]) ** 2, axis=1)
                                  for i, j in pairs])
    for k, (i, j) in enumerate(pairs):
        separation[~(valid[:, i] & valid[:, j]), k] = -1
    choice = np.argmax(separation, axis=1)
    best = separation[np.arange(len(choice)), choice]
    keep = best > tolerance ** 2
    pair = np.asarray(pairs, dtype=int)[choice[keep]]
    rows = np.flatnonzero(keep)
    return hit[rows[:, None], pair]


def _posterior_outline(segments: np.ndarray, heights: np.ndarray, posterior_limit: float,
                       tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Exterior posterior y at each height, with unsupported bins left empty."""
    if not len(segments):
        return np.full(len(heights), np.nan), np.zeros(len(heights), dtype=bool)
    y0, z0 = segments[:, 0, 0], segments[:, 0, 1]
    y1, z1 = segments[:, 1, 0], segments[:, 1, 1]
    dz = z1 - z0
    intervals = ((heights[None, :] >= np.minimum(z0, z1)[:, None] - tolerance) &
                 (heights[None, :] <= np.maximum(z0, z1)[:, None] + tolerance) &
                 (np.abs(dz)[:, None] > tolerance))
    fraction = np.divide(heights[None, :] - z0[:, None], dz[:, None],
                         out=np.zeros((len(segments), len(heights))),
                         where=np.abs(dz)[:, None] > tolerance)
    depth = np.where(intervals, y0[:, None] + fraction * (y1 - y0)[:, None], np.inf)
    exterior = depth.min(axis=0)
    supported = np.isfinite(exterior) & (exterior < posterior_limit)
    return np.where(supported, exterior, np.nan), supported


def _surface_near_boundary(mesh: Mesh, point: np.ndarray, radius: float) -> bool:
    boundary = mesh.boundary_indices
    if boundary is None or not len(boundary):
        return False
    return bool(cKDTree(mesh.vertices[boundary]).query(point)[0] < radius)


def propose_posterior_points(mesh: Mesh, frame: Frame, *, occiput=None) -> dict[str, np.ndarray]:
    """Suggest observed posterior points in original STL units, omitting weak ones.

    A supplied manual occiput is preserved only if posterior and on the main
    surface. A lateral manual point uses its own meridian when it remains in
    the central 25% of head width. An unusually high/manual side point keeps
    the occiput but gives no automatic upper point.
    """
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if len(vertices) < 80 or not len(faces) or not np.isfinite(vertices).all():
        return {}
    axes = np.column_stack((frame.left, frame.anterior, frame.superior))
    local = (vertices - frame.origin) @ axes
    height = float(local[:, 2].max())
    width = float(np.ptp(local[:, 0]))
    depth = float(np.ptp(local[:, 1]))
    if height <= 0 or min(width, depth) <= 0:
        return {}
    tolerance = mesh.diagonal * 1e-7
    posterior_limit = -0.12 * depth
    result: dict[str, np.ndarray] = {}
    lateral = 0.
    if occiput is not None:
        try:
            selected = np.asarray(occiput, dtype=float)
            if (selected.shape != (3,) or not np.isfinite(selected).all() or
                    np.linalg.norm(selected - snap_to_surface(mesh, selected)) > mesh.diagonal * 1e-5):
                return {}
        except (TypeError, ValueError):
            return {}
        q = (selected - frame.origin) @ axes
        if q[1] >= posterior_limit:
            return {}
        result["occiput"] = selected.copy()
        if abs(q[0]) > .25 * width:
            return result
        lateral = float(q[0])
        occiput_height = float(q[2])
    else:
        occiput_height = np.nan

    segments = _sagittal_segments(local, faces, lateral, tolerance)
    if len(segments) < 12:
        return result
    heights = np.linspace(.10 * height, .82 * height, 145)
    outline, supported = _posterior_outline(segments, heights, posterior_limit, tolerance)
    # Require a measured, continuous posterior profile; sparse scan edges do
    # not establish the location of a posterior plateau or shoulder.
    if supported.mean() < .60:
        return result
    if occiput is None:
        vault = (heights >= .15 * height) & (heights <= .65 * height)
        padded = np.where(supported, outline, np.inf)
        stable = median_filter(padded, size=5, mode="nearest")
        candidates = vault & supported & np.isfinite(stable)
        if candidates.sum() < 12:
            return result
        deepest = float(stable[candidates].min())
        plateau = candidates & (stable <= deepest + .015 * depth)
        indices = np.flatnonzero(plateau)
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        runs = [run for run in runs if len(run) >= 4]
        if not runs:
            return result
        run = max(runs, key=lambda part: (len(part), -float(np.median(stable[part]))))
        k = int(run[len(run) // 2])
        candidate = frame.origin + outline[k] * frame.anterior + heights[k] * frame.superior
        if _surface_near_boundary(mesh, candidate, .045 * height):
            return result
        result["occiput"] = candidate
        occiput_height = float(heights[k])

    # A clearly separate upper level, below the thin crown. High manual
    # occiput picks have no supported remaining upper vault to estimate.
    remaining = height - occiput_height
    if not np.isfinite(remaining) or remaining < .22 * height:
        return result
    target_height = occiput_height + .35 * remaining
    if target_height > .82 * height or target_height - occiput_height < .08 * height:
        return result
    upper_depth, upper_supported = _posterior_outline(
        segments, np.array([target_height]), posterior_limit, tolerance)
    if not upper_supported[0]:
        return result
    candidate = (frame.origin + lateral * frame.left + upper_depth[0] * frame.anterior +
                 target_height * frame.superior)
    if not _surface_near_boundary(mesh, candidate, .045 * height):
        result["above"] = candidate
    return result
