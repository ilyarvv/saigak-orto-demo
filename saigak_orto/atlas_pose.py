"""Rigid-motion equivariant anatomical pose hypotheses, never landmark labels.

Priors are dimensionless geometric ranking scores, not probabilities. A strong
hypothesis only means that several geometric cues agree; it is not clinical
validation. Closed, smoothly filled scans need not contain an identifiable cap.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import GeometryError


@dataclass(frozen=True)
class PoseCandidate:
    origin: np.ndarray
    scale: float
    axes: np.ndarray
    prior: float
    strong: bool = False


def _normalise(mesh):
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 80 or not np.isfinite(vertices).all():
        raise GeometryError("Недостаточно корректных точек для гипотез ориентации.")
    faces = np.asarray(getattr(mesh, "faces", []), dtype=int).reshape(-1, 3)
    if len(faces):
        if faces.min() < 0 or faces.max() >= len(vertices):
            raise GeometryError("Некорректные индексы поверхности.")
        triangles = vertices[faces]
        area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                       triangles[:, 2] - triangles[:, 0]), axis=1)
        good = area > 0
        faces, triangles, area = faces[good], triangles[good], area[good]
        if not len(area):
            raise GeometryError("Поверхность вырождена.")
        weights = area / area.sum()
        origin = np.einsum("i,ij->j", weights, triangles.mean(axis=1))
        triangles = triangles - origin
        sums = triangles.sum(axis=1)
        covariance = (np.einsum("i,ijk,ijl->kl", weights, triangles, triangles)
                      + np.einsum("i,ik,il->kl", weights, sums, sums)) / 12
    else:
        origin = vertices.mean(axis=0)
        covariance = (vertices - origin).T @ (vertices - origin) / len(vertices)
    values, axes = np.linalg.eigh(covariance)
    scale = float(np.sqrt(max(0, values.sum())))
    if not np.isfinite(scale) or scale <= 0 or values[0] <= values[-1] * .002:
        raise GeometryError("Поверхность не поддерживает трёхмерную ориентацию.")
    return origin, scale, (vertices - origin) / scale, faces, axes


def _cap_directions(points, faces):
    """Only actual broad planar face patches; a facial opening is not a cap."""
    if len(faces) < 4:
        return []
    t = points[faces]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    normals = cross / areas[:, None]
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owners = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owners = edges[order], owners[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    a, b = owners[:-1][same], owners[1:][same]
    planar = np.abs(np.einsum("ij,ij->i", normals[a], normals[b])) > 1 - 1e-7
    a, b = a[planar], b[planar]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces), len(faces)))
    _, labels = connected_components(graph, directed=False)
    patch_area = np.bincount(labels, weights=areas)
    candidates = []
    for label in np.flatnonzero(patch_area > .025 * areas.sum()):
        patch = points[np.unique(faces[labels == label])]
        center = patch.mean(axis=0)
        vals, vecs = np.linalg.eigh((patch - center).T @ (patch - center) / len(patch))
        if vals[1] < .025 or vals[0] > .00002 or vals[0] > vals[1] * .001:
            continue
        up = vecs[:, 0]
        if np.dot(up, -center) < 0:
            up = -up
        heights = (points - center) @ up
        # A closure must support nearly the whole head and span both plane axes.
        if np.quantile(heights, .005) < -.025 or np.quantile(heights, .95) < .7:
            continue
        candidates.append(up)
    return candidates


def _sample(points, axes, maximum):
    if len(points) <= maximum:
        return points
    # Absolute PCA coordinates remove arbitrary eigenvector signs. Sorting in
    # scanner xyz would make subsampling change after a rigid transformation.
    q = np.abs(points @ axes)
    order = np.lexsort((q[:, 0], q[:, 1], q[:, 2]))
    return points[order[np.linspace(0, len(order) - 1, maximum).astype(int)]]


def _symmetry_planes(points, axes):
    tree = cKDTree(points)
    sample = _sample(points, axes, 1700)

    def error(normal):
        reflected = sample - 2 * np.outer(sample @ normal, normal)
        distances = tree.query(reflected, workers=1)[0]
        return float(np.quantile(distances, .65))

    planes = []
    for column in range(3):
        normal = axes[:, column].copy()
        best = error(normal)
        # Local angular search retains equivariance and avoids relying on which
        # PCA axis happens to be shortest in an unusually cropped head.
        for angle in (24, 12, 6, 3, 1.5):
            base = normal.copy()
            tangents = axes - np.outer(normal, normal @ axes)
            lengths = np.linalg.norm(tangents, axis=0)
            first = tangents[:, int(np.argmax(lengths))]
            first /= np.linalg.norm(first)
            second = np.cross(normal, first)
            for phase in np.arange(8) * (np.pi / 4):
                candidate = (base * np.cos(np.deg2rad(angle))
                             + (first * np.cos(phase) + second * np.sin(phase)) * np.sin(np.deg2rad(angle)))
                value = error(candidate)
                if value < best:
                    best, normal = value, candidate
        planes.append((best, normal))
    return sorted(planes, key=lambda item: item[0])


def _evidence(q, symmetry):
    low, high = np.quantile(q, [.02, .98], axis=0)
    span = high - low
    if np.min(span) < .05:
        return -1., False
    height = (q[:, 2] - low[2]) / span[2]
    lateral = np.abs(q[:, 0]) / span[0]
    front = q[:, 1] > low[1] + .48 * span[1]
    levels = np.linspace(.17, .85, 19)
    relief, depths = [], []
    for level in levels:
        # Openings and damaged face patches must not substitute posterior
        # samples for a missing facial surface and invent a giant nose.
        band = (np.abs(height - level) < .047) & front
        center = q[band & (lateral < .085), 1]
        sides = q[band & (lateral > .14) & (lateral < .30), 1]
        if min(len(center), len(sides)) < 5:
            relief.append(np.nan)
            depths.append(np.nan)
        else:
            depths.append(np.quantile(center, .90))
            relief.append((depths[-1] - np.quantile(sides, .90)) / span[1])
    relief, depths = np.asarray(relief), np.asarray(depths)
    valid = np.isfinite(relief)
    if valid.sum() < 12:
        return float(-.12 - 1.5 * symmetry), False
    relief = np.interp(levels, levels[valid], relief[valid])
    depths = np.interp(levels, levels[valid], depths[valid])
    nose_ids = np.flatnonzero((levels >= .24) & (levels <= .66))
    nose = int(nose_ids[np.argmax(relief[nose_ids])])
    face = float(relief[nose] - max(0., np.median(relief[levels > .70])))
    above = (levels >= levels[nose] + .06) & (levels <= levels[nose] + .19)
    recess = float((depths[nose] - np.min(depths[above])) / span[1]) if above.any() else 0.
    widths = []
    for bottom, top in ((.08, .28), (.67, .86)):
        side = q[(height > bottom) & (height < top), 0]
        widths.append(float(np.ptp(np.quantile(side, [.08, .92]))) if len(side) >= 5 else span[0])
    dome = (widths[1] - widths[0]) / span[0]
    # Values normally occupy approximately [-.3, .7], explicitly clipped so
    # atlas distance can use a small, predictable weight for this weak prior.
    score = (2.8 * face + .7 * np.clip(recess, -.12, .18)
             + .20 * dome - 1.5 * symmetry - .20 * max(0., .85 - span[1] / span[0]))
    agreement = face > .045 and recess > .025 and dome > .035 and symmetry < .065
    return float(np.clip(score, -1., 1.)), bool(agreement)


def pose_candidates(mesh) -> list[PoseCandidate]:
    """Return at most 24 hypotheses; ``q=(xyz-origin) @ axes / scale``.

    Axes are orthonormal columns left, anterior, superior, with
    ``superior = cross(anterior, left)`` (determinant -1 by convention).
    The highest prior comes first. ``strong`` is conservative geometric evidence
    for weak supervision and never a claim that landmarks have been labelled.
    """
    origin, scale, points, faces, pca = _normalise(mesh)
    sample = _sample(points, pca, 18000)
    symmetry_planes = _symmetry_planes(points, pca)
    caps = _cap_directions(points, faces)
    ranked = []
    for symmetry, lateral in symmetry_planes:
        symmetry_penalty = min(.35, 5.0 * (symmetry - symmetry_planes[0][0]))
        # Use a projected principal direction as the angular sweep's zero.
        projected = pca - np.outer(lateral, lateral @ pca)
        index = int(np.argmax(np.linalg.norm(projected, axis=0)))
        first = projected[:, index] / np.linalg.norm(projected[:, index])
        second = np.cross(lateral, first)
        up_directions = [(first * np.cos(angle) + second * np.sin(angle), False)
                         for angle in np.arange(12) * (np.pi / 6)]
        for cap in caps:
            if abs(cap @ lateral) < .20:
                up = cap - lateral * (cap @ lateral)
                up_directions.append((up / np.linalg.norm(up), True))
        for (up, cap), sign in product(up_directions, (-1, 1)):
            anterior = np.cross(lateral, up) * sign
            left = np.cross(up, anterior)
            frame = np.column_stack((left, anterior, up))
            score, agreement = _evidence(sample @ frame, symmetry)
            # A broad measured planar closure constrains pitch even when a
            # tilted frame happens to produce a larger midline depth contrast.
            cap_alignment = max((up @ direction for direction in caps), default=0.)
            cap_score = .55 * cap_alignment if caps else 0.
            score = float(np.clip(score - symmetry_penalty + cap_score + (.09 if cap else 0.), -1., 1.))
            ranked.append((score, frame, agreement, cap))
    ranked.sort(key=lambda item: item[0], reverse=True)
    # Suppress nearly identical frames, including overlap between PCA seeds.
    kept = []
    for item in ranked:
        if all(not (item[1][:, 1] @ old[1][:, 1] > .985 and item[1][:, 2] @ old[1][:, 2] > .985)
               for old in kept):
            kept.append(item)
        if len(kept) == 24:
            break
    best = kept[0]
    alternatives = [item[0] for item in ranked
                    if item[1][:, 1] @ best[1][:, 1] < .70 or item[1][:, 2] @ best[1][:, 2] < .70]
    margin = best[0] - max(alternatives, default=-1.)
    return [PoseCandidate(origin.copy(), scale, frame, score,
                          bool(i == 0 and agreement and score > .12 and margin > .025))
            for i, (score, frame, agreement, _cap) in enumerate(kept)]
