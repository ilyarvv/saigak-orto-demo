"""Geometric face registration before estimating protocol landmarks.

This module identifies a *configuration* of visible facial regions, not a
sellion or tragion. Scores are dimensionless geometric evidence, never a
probability of anatomical accuracy. Missing frontal coverage yields no result.

The frontal depth-map approach follows the coarse-to-fine, multiple-feature
registration strategy in Li et al., J Anat 2017 (doi:10.1111/joa.12576) and
Guo et al., BMC Bioinformatics 2013 (doi:10.1186/1471-2105-14-232). Neither
study validates this particular geometry-only heuristic on the present scans.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .atlas_pose import PoseCandidate


@dataclass(frozen=True)
class FaceContext:
    """A ranked facial frame and four observed surface anchors in STL units."""

    pose: PoseCandidate
    score: float
    nose_tip: np.ndarray
    orbital_left: np.ndarray
    orbital_right: np.ndarray
    forehead: np.ndarray
    evidence: dict[str, float]

    @property
    def anchors(self) -> dict[str, np.ndarray]:
        return {"nose_tip": self.nose_tip, "orbit_left": self.orbital_left,
                "orbit_right": self.orbital_right, "forehead": self.forehead}


def _depth_map(q: np.ndarray):
    """A supported anterior envelope on a scale-free frontal lattice."""
    low, high = np.quantile(q, [.015, .985], axis=0)
    span = high - low
    if np.min(span) < .05:
        return None
    mid = (low[0] + high[0]) / 2
    u = (q[:, 0] - mid) / span[0]
    v = (q[:, 2] - low[2]) / span[2]
    w = (q[:, 1] - low[1]) / span[1]
    # Restrict the search to front-facing observations. The KD tree is used
    # only for local interpolation, with a physical support radius.
    ids = np.flatnonzero((w > .46) & (np.abs(u) < .34) & (v > .10) & (v < .89))
    if len(ids) < 350:
        return None
    coordinates = np.column_stack((u[ids], v[ids]))
    tree = cKDTree(coordinates)
    us = np.linspace(-.27, .27, 55)
    vs = np.linspace(.14, .85, 72)
    uu, vv = np.meshgrid(us, vs)
    distances, neighbours = tree.query(np.column_stack((uu.ravel(), vv.ravel())), k=8, workers=1)
    supported = (distances[:, 0] < .019) & ((distances < .035).sum(axis=1) >= 3)
    # The upper quantile suppresses isolated sharp protrusions while retaining
    # the nasal envelope. Unsupported cells are never interpreted as valleys.
    # Use a robust upper sample only among genuinely nearby observations.
    local = distances < .035
    count = local.sum(axis=1)
    samples = np.sort(np.where(local, w[ids[neighbours]], -np.inf), axis=1)
    rank = np.clip(8 - count + np.floor(.75 * np.maximum(count - 1, 0)).astype(int), 0, 7)
    depth = samples[np.arange(len(samples)), rank]
    depth[~supported] = 0
    depth = depth.reshape(uu.shape)
    mask = supported.reshape(uu.shape)
    weight = gaussian_filter(mask.astype(float), 1.1)
    smooth = gaussian_filter(np.where(mask, depth, 0), 1.1) / np.maximum(weight, 1e-8)
    observed = weight > .72
    return us, vs, smooth, observed, (mid, low, span), ids


def _patch(depth, observed, us, vs, u, v, radius_u=.022, radius_v=.028):
    region = ((np.abs(us[None, :] - u) <= radius_u) &
              (np.abs(vs[:, None] - v) <= radius_v))
    valid = region & observed
    if valid.sum() < max(5, .60 * region.sum()):
        return None
    return float(np.median(depth[valid]))


def _evaluate(q: np.ndarray):
    mapping = _depth_map(q)
    if mapping is None:
        return None
    us, vs, depth, observed, (mid, low, span), ids = mapping
    patch = lru_cache(maxsize=None)(
        lambda u, v, radius_u=.022, radius_v=.028:
        _patch(depth, observed, us, vs, u, v, radius_u, radius_v))
    # Test the whole plausible nasal strip; a single frontal extremum is not
    # enough evidence. Both flanks and both upper orbital regions must exist.
    options = []
    for z in np.arange(.25, .65, .025):
        for x in (-.035, 0., .035):
            nose = patch(x, z)
            flank_l = patch(x - .16, z, .028, .035)
            flank_r = patch(x + .16, z, .028, .035)
            if None in (nose, flank_l, flank_r):
                continue
            projection = nose - .5 * (flank_l + flank_r)
            if projection < .035:
                continue
            for dz in (.09, .135, .18):
                eye_z = z + dz
                if eye_z > .80:
                    continue
                for offset in (.105, .145, .185):
                    eyes = [patch(x + side * offset, eye_z,
                                  .028, .033) for side in (-1, 1)]
                    if None in eyes:
                        continue
                    # Orbital depth is evaluated against *both* cheek and brow
                    # at the same lateral coordinate. A featureless ellipsoid
                    # with one stuck-on spike cannot supply this pair.
                    cheeks = [patch(x + side * offset,
                                     eye_z - .085, .027, .025) for side in (-1, 1)]
                    brows = [patch(x + side * offset,
                                   eye_z + .075, .027, .025) for side in (-1, 1)]
                    if None in cheeks or None in brows:
                        continue
                    orbital = [min(cheeks[i] - eyes[i], brows[i] - eyes[i]) for i in range(2)]
                    # The brow can be very flat in textureless scans. Require
                    # the pair to show some local relief in either direction.
                    if min(orbital) < .003:
                        continue
                    forehead = patch(x, eye_z + .105, .045, .028)
                    if forehead is None:
                        continue
                    nose_to_eyes = nose - .5 * sum(eyes)
                    if nose_to_eyes < .035:
                        continue
                    symmetry = abs(eyes[0] - eyes[1])
                    score = (2.0 * min(projection, .20) +
                             1.4 * min(orbital) + .35 * nose_to_eyes -
                             .6 * symmetry - .04 * abs(x) - .04 * abs(offset - .145))
                    options.append((score, x, z, offset, eye_z, projection,
                                    min(orbital), nose_to_eyes, forehead))
    if not options:
        return None
    best = max(options, key=lambda item: item[0])
    score, x, z, offset, eye_z, projection, orbital, nose_to_eyes, forehead = best
    # The returned anchors are actual vertices, not grid positions.
    norm = np.column_stack(((q[:, 0] - mid) / span[0],
                            (q[:, 2] - low[2]) / span[2]))
    front = (q[:, 1] - low[1]) / span[1] > .46
    def anchor(u, v, radius=.045):
        d = np.linalg.norm((norm - [u, v]) / [radius, radius], axis=1)
        candidates = np.flatnonzero((d < 1.5) & front)
        if not len(candidates):
            return None
        return int(candidates[np.argmax(q[candidates, 1] / span[1] - .025 * d[candidates])])
    # Positive pose-x is patient left; expose the paired anchors in that order.
    positions = [anchor(x, z), anchor(x + offset, eye_z),
                 anchor(x - offset, eye_z), anchor(x, eye_z + .105, .07)]
    if any(i is None for i in positions):
        return None
    return float(score), positions, {
        "nasal_projection": float(projection), "paired_orbital_relief": float(orbital),
        "nose_to_orbits": float(nose_to_eyes), "orbital_symmetry_error": float(abs(
            depth[np.argmin(abs(vs-eye_z)), np.argmin(abs(us-(x-offset)))] -
            depth[np.argmin(abs(vs-eye_z)), np.argmin(abs(us-(x+offset)))])),
    }


def _rotated(pose, yaw, pitch):
    a = np.deg2rad(yaw)
    b = np.deg2rad(pitch)
    yaw_matrix = np.array([[np.cos(a), -np.sin(a), 0],
                           [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    pitch_matrix = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)],
                             [0, np.sin(b), np.cos(b)]])
    return pose.axes @ yaw_matrix @ pitch_matrix


def find_face_context(mesh, poses) -> list[FaceContext]:
    """Rank observable facial configurations from arbitrary pose candidates.

    ``poses`` need only expose ``origin``, ``scale``, ``axes`` and optionally
    ``prior``/``strong``. Returns ``[]`` on inadequate paired facial evidence.
    Returned anchors are vertices in original STL coordinates; no target Se or
    Tr coordinates enter this function.
    """
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 350:
        return []
    poses = list(poses)
    ranked = []
    for pose in poses[:24]:
        if not np.isfinite(pose.axes).all() or pose.scale <= 0:
            continue
        q = (vertices - pose.origin) @ pose.axes / pose.scale
        result = _evaluate(q)
        if result is not None:
            ranked.append((result[0] + .04 * float(getattr(pose, "prior", 0)), pose,
                           pose.axes, result))
    if not ranked:
        return []
    ranked.sort(key=lambda row: row[0], reverse=True)
    # Local angular refinement covers the 30-degree sweep of atlas_pose while
    # letting facial evidence, rather than PCA alone, select the final frame.
    for _, pose, _, _ in ranked[:3]:
        for yaw, pitch in product((-10., 0., 10.), repeat=2):
            if yaw == pitch == 0:
                continue
            axes = _rotated(pose, yaw, pitch)
            q = (vertices - pose.origin) @ axes / pose.scale
            result = _evaluate(q)
            if result is not None:
                ranked.append((result[0] + .04 * float(getattr(pose, "prior", 0)),
                               pose, axes, result))
    ranked.sort(key=lambda row: row[0], reverse=True)
    results = []
    for score, source, axes, (_, indices, evidence) in ranked:
        if any(np.dot(axes[:, 1], prior.pose.axes[:, 1]) > .995 and
               np.dot(axes[:, 2], prior.pose.axes[:, 2]) > .995 for prior in results):
            continue
        pose = PoseCandidate(np.asarray(source.origin).copy(), float(source.scale),
                             axes.copy(), float(getattr(source, "prior", 0)),
                             bool(getattr(source, "strong", False)))
        results.append(FaceContext(pose, float(score), *(vertices[i].copy() for i in indices), evidence))
        if len(results) == 5:
            break
    return results
