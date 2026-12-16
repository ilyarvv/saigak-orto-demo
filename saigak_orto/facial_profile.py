"""Find a provisional face frame and landmark targets from local surface relief."""

from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree

from .geometry import GeometryError


HEIGHTS = np.linspace(0.16, 0.84, 24)


def principal_axes(mesh):
    vertices = np.asarray(mesh.vertices, dtype=float)
    if len(vertices) < 80 or not np.isfinite(vertices).all():
        raise GeometryError("Недостаточно корректных точек для автоориентации.")
    vertices = np.unique(vertices, axis=0)
    origin = vertices.mean(axis=0)
    centered = vertices - origin
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(vertices))
    if eigenvalues[0] <= eigenvalues[-1] * 0.005:
        raise GeometryError("У поверхности недостаточно глубины для автоориентации.")
    return origin, float(np.sqrt(eigenvalues.sum())), centered, eigenvalues, axes


def _height_profile(q, low, span):
    midpoint = low[0] + span[0] / 2
    lateral = np.abs(q[:, 0] - midpoint) / span[0]
    vertical = (q[:, 2] - low[2]) / span[2]
    # Sort once so each height window only visits the relevant points.
    order = np.argsort(vertical)
    vertical, lateral, depth = vertical[order], lateral[order], q[order, 1]
    starts = np.searchsorted(vertical, HEIGHTS - 0.030)
    ends = np.searchsorted(vertical, HEIGHTS + 0.030)
    center = np.full(len(HEIGHTS), np.nan)
    flanks = center.copy()
    for index, (start, end) in enumerate(zip(starts, ends)):
        x, y = lateral[start:end], depth[start:end]
        mid = y[x < 0.07]
        side = y[(x >= 0.105) & (x <= 0.23)]
        if min(len(mid), len(side)) >= 5:
            center[index] = np.quantile(mid, 0.92)
            flanks[index] = np.quantile(side, 0.92)
    valid = np.isfinite(center)
    if valid.sum() < len(HEIGHTS) * 0.7:
        return None
    return tuple(np.interp(HEIGHTS, HEIGHTS[valid], curve[valid]) for curve in (center, flanks))


def _score(q, symmetry_error, supported_base):
    low, high = np.quantile(q, [0.02, 0.98], axis=0)
    span = high - low
    profile = _height_profile(q, low, span)
    if profile is None:
        return None
    center, flanks = profile
    relief = (center - flanks) / span[1]
    dome = np.median(relief[HEIGHTS > 0.68])
    lower_face_limit = 0.16 if supported_base else 0.27
    candidates = np.flatnonzero((HEIGHTS >= lower_face_limit) & (HEIGHTS <= 0.60))
    nose = int(candidates[np.argmax(relief[candidates])])
    face_relief = float(relief[nose] - max(0.0, dome))
    if face_relief < 0.012:
        return None
    above = np.flatnonzero((HEIGHTS >= HEIGHTS[nose] + 0.06) & (HEIGHTS <= HEIGHTS[nose] + 0.19))
    root = int(above[np.argmin(center[above])])
    recess = float((center[nose] - center[root]) / span[1])
    z = (q[:, 2] - low[2]) / span[2]
    upper = q[(z >= 0.66) & (z <= 0.84), 0]
    lower = q[(z >= 0.05) & (z <= 0.23), 0]
    if min(len(upper), len(lower)) < 5:
        return None
    dome_width = (np.ptp(np.quantile(upper, [0.08, 0.92])) -
                  np.ptp(np.quantile(lower, [0.08, 0.92]))) / span[0]
    aspect_penalty = max(0.0, 0.92 - span[1] / span[0])
    score = (2.8 * face_relief + 0.7 * np.clip(recess, -0.12, 0.18) + 0.20 * dome_width
             - 1.5 * symmetry_error - 0.20 * aspect_penalty)
    return float(score), center[root], HEIGHTS[root], low, span


def _targets(q, root_depth, root_height, low, span):
    midpoint = low[0] + span[0] / 2
    nose_root = low[2] + root_height * span[2]
    ear_height = nose_root - 0.075 * span[2]
    ear_front = low[1] + 0.51 * span[1]
    target = [[midpoint, root_depth, nose_root]]
    for side in (1, -1):
        lateral = side * (q[:, 0] - midpoint)
        points = q[lateral > 0.34 * span[0]]
        location = ((points[:, 1] - ear_front) / (0.11 * span[1])) ** 2
        location += ((points[:, 2] - ear_height) / (0.135 * span[2])) ** 2
        location -= 4.0 * side * (points[:, 0] - midpoint) / span[0]
        target.append(points[int(np.argmin(location))])
    return np.asarray(target)


def _rim_axes(mesh, centered, origin, scale):
    rim_indices = getattr(mesh, "boundary_indices", None)
    if rim_indices is None or len(rim_indices) < 12:
        return None
    rim = (mesh.vertices[rim_indices] - origin) / scale
    rim_center = rim.mean(axis=0)
    offsets = rim - rim_center
    eigenvalues, vectors = np.linalg.eigh(offsets.T @ offsets / len(rim))
    if eigenvalues[1] < 0.025 or eigenvalues[0] > eigenvalues[1] * 0.009:
        return None
    up = vectors[:, 0]
    if np.dot(up, -rim_center) < 0:
        up = -up
    # An artificial base rim is both planar and near a supporting extremum.
    if np.quantile((centered - rim_center) @ up, 0.015) < -0.035:
        return None
    plane = vectors[:, 1:]
    projected = centered @ plane
    _, rotation = np.linalg.eigh(projected.T @ projected / len(projected))
    return np.column_stack((plane @ rotation, up))


def locate(mesh, principal):
    origin, scale, centered, _values, axes = principal
    centered = centered / scale
    rim_axes = _rim_axes(mesh, centered, origin, scale)
    if rim_axes is not None:
        axes = rim_axes
    cloud = centered @ axes
    tree = cKDTree(cloud)
    symmetry = []
    for lateral in range(3):
        other = [axis for axis in range(3) if axis != lateral]
        order = np.lexsort((np.abs(cloud[:, lateral]), np.abs(cloud[:, other[0]]), np.abs(cloud[:, other[1]])))
        reflected = cloud[order[::max(1, len(cloud) // 2400)]].copy()
        reflected[:, lateral] *= -1
        distances = tree.query(reflected, workers=1)[0]
        symmetry.append(float(np.quantile(distances, 0.65)))
    # Use a bounded, rigid-motion-equivariant sample for ranking. Project the
    # final targets against the full original triangle mesh.
    ranking_order = np.lexsort((np.abs(cloud[:, 0]), np.abs(cloud[:, 1]), np.abs(cloud[:, 2])))
    ranking_cloud = centered[ranking_order[::max(1, len(cloud) // 18000)]]
    ranked = []
    for anterior_index, superior_index in permutations(range(3), 2):
        if rim_axes is not None and superior_index != 2:
            continue
        lateral_index = 3 - anterior_index - superior_index
        if symmetry[lateral_index] > min(symmetry) + 0.040:
            continue
        up_signs = (1,) if rim_axes is not None else (-1, 1)
        for front_sign, up_sign in product((-1, 1), up_signs):
            anterior = axes[:, anterior_index] * front_sign
            superior = axes[:, superior_index] * up_sign
            left = np.cross(superior, anterior)
            frame = np.column_stack((left, anterior, superior))
            evidence = _score(ranking_cloud @ frame, symmetry[lateral_index], rim_axes is not None)
            if evidence is not None:
                ranked.append((evidence, frame))
    ranked.sort(key=lambda item: item[0][0], reverse=True)
    if not ranked or ranked[0][0][0] < 0.025:
        raise GeometryError("На поверхности не выделился профиль лица. Поставьте ориентиры вручную.")
    best, frame = ranked[0]
    if len(ranked) > 1 and best[0] - ranked[1][0][0] < 0.010:
        raise GeometryError("Два направления лица почти равнозначны. Поставьте ориентиры вручную.")
    _score_value, root_depth, root_height, low, span = best
    return origin, scale, frame, _targets(centered @ frame, root_depth, root_height, low, span)

