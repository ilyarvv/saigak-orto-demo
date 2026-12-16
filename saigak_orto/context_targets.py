"""Anchor-constrained proposals for sellion and the superior tragal notch.

These are surface-evidence proposals, not clinically validated measurements.
See Kato et al., Children 9 (2022), 788, and Goto et al., Int. J. Ind.
Ergon. 73 (2019), 102828 for the landmark definitions and scan context.
Returned coordinates are vertices in the mesh's original coordinate system.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .geometry import GeometryError


NAMES = ("Se", "TrL", "TrR")


def _point(value, name):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise GeometryError(f"Invalid {name} anchor.")
    return point


def _input(mesh, pose, anchors, prior):
    vertices = np.asarray(mesh.vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 200 or not np.isfinite(vertices).all():
        raise GeometryError("Invalid or insufficient mesh vertices.")
    get = pose.get if isinstance(pose, Mapping) else lambda name: getattr(pose, name)
    origin = _point(get("origin"), "origin")
    axes = np.asarray(get("axes"), dtype=float)
    scale = float(get("scale"))
    if (axes.shape != (3, 3) or not np.isfinite(axes).all() or
            not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5) or
            not np.allclose(np.cross(axes[:, 1], axes[:, 0]), axes[:, 2], atol=1e-5) or
            not np.isfinite(scale) or scale <= 0):
        raise GeometryError("Invalid anatomical pose.")
    if not isinstance(anchors, Mapping):
        raise GeometryError("Anchors must be a mapping of raw coordinates.")
    try:
        raw_anchors = {key: _point(anchors[key], key) for key in
                       ("nose_tip", "orbit_left", "orbit_right")}
    except KeyError as exc:
        raise GeometryError(f"Missing required anchor: {exc.args[0]}.") from exc
    if "forehead" in anchors:
        raw_anchors["forehead"] = _point(anchors["forehead"], "forehead")
    for key in ("ear_region_left", "ear_region_right"):
        if key in anchors:
            raw_anchors[key] = _point(anchors[key], key)
    q = (vertices - origin) @ axes / scale
    a = {key: (point - origin) @ axes / scale for key, point in raw_anchors.items()}
    if a["orbit_left"][0] <= a["orbit_right"][0]:
        raise GeometryError("Orbit anchors do not agree with the patient-left axis.")
    if prior is None:
        p = {}
    elif isinstance(prior, Mapping):
        p = {name: np.asarray(prior[name], dtype=float) for name in NAMES if name in prior}
    else:
        array = np.asarray(prior, dtype=float)
        if array.shape != (3, 3):
            raise GeometryError("Prior must be a mapping or a (3, 3) canonical array.")
        p = dict(zip(NAMES, array))
    p = {name: point for name, point in p.items() if point.shape == (3,) and np.isfinite(point).all()}
    low, high = np.quantile(q, [.005, .995], axis=0)
    span = high - low
    if np.min(span) < 1e-8 or np.min(span) < np.max(span) * .08:
        raise GeometryError("Mesh has insufficient three-dimensional extent.")
    return vertices, q, a, p, low, span


def _sellion(q, a, prior, span):
    nose = a["nose_tip"]
    eyes = (a["orbit_left"] + a["orbit_right"]) / 2
    eye_width = a["orbit_left"][0] - a["orbit_right"][0]
    rise = eyes[2] - nose[2]
    if eye_width < .10 * span[0] or not .025 * span[2] < rise < .60 * span[2]:
        return None, "Nose and orbit anchors do not bound a plausible nasal root."
    # The actual nose/orbit plane limits the sagittal strip. The pose is only
    # an approximate upright: pitched heads can place the root well above the
    # orbit level, even when the nose-orbit height difference is small.
    plane_normal = np.cross(a["orbit_left"] - a["orbit_right"], nose - eyes)
    norm = np.linalg.norm(plane_normal)
    if norm < .005 * eye_width * rise:
        return None, "Nose and orbit anchors do not define a facial plane."
    plane_normal /= norm
    z_lo = nose[2] + .25 * rise
    z_hi = eyes[2] + .14 * span[2]
    if "forehead" in a:
        z_hi = min(z_hi, a["forehead"][2] - .03 * span[2])
    if z_hi <= z_lo + .045 * span[2]:
        return None, "Nose and forehead anchors leave no nasal-root interval."
    z = np.linspace(nose[2] - .035 * span[2],
                    max(eyes[2] + .27 * span[2], z_hi + .17 * span[2]), 145)
    # Sampling width follows head size, rather than the often tiny nose/orbit
    # separation. This covers the native spacing of sparse 20k-vertex meshes.
    half_band = .013 * span[2]
    x_mid = eyes[0] + (nose[0] - eyes[0]) * np.clip((eyes[2] - z) / rise, 0, 1)
    center = np.full(len(z), np.nan)
    face_depth = np.full(len(z), np.nan)
    for i, height in enumerate(z):
        band = ((np.abs(q[:, 2] - height) < half_band) &
                (np.abs(q[:, 0] - x_mid[i]) < .14 * eye_width) &
                (q[:, 1] > min(nose[1], eyes[1]) - .18 * span[1]))
        level = q[band]
        if len(level) < 4:
            continue
        signed = (level - eyes) @ plane_normal
        plane_near = np.abs(signed) < .48 * span[1]
        level = level[plane_near]
        if len(level) < 4:
            continue
        center[i] = np.quantile(level[:, 1], .90)
        face_depth[i] = float(np.median(np.abs(signed[plane_near])))
    valid = np.isfinite(center)
    search = (z >= z_lo) & (z <= z_hi)
    if valid[search].mean() < .72 or not valid[(z > z_hi) & (z < z_hi + .15 * span[2])].any():
        return None, "Nasal root or forehead surface is missing."
    # Only small gaps are interpolated; an unobserved central strip cannot be
    # promoted to a sellion. Quantile sampling resists stray anterior points.
    values = gaussian_filter1d(np.interp(z, z[valid], center[valid]), 1.1)
    options = []
    for i in np.flatnonzero(search & valid):
        below = np.flatnonzero((z > z[i] - .22 * span[2]) &
                               (z < z[i] - .045 * span[2]) & valid)
        above = np.flatnonzero((z > z[i] + .045 * span[2]) &
                               (z < z[i] + .18 * span[2]) & valid)
        if min(len(below), len(above)) < 4 or valid[max(i-2, 0):i+3].mean() < .8:
            continue
        b = below[np.argmax(values[below])]
        f = above[np.argmax(values[above])]
        nasal_rise = values[b] - values[i]
        forehead_rise = values[f] - values[i]
        chord = values[b] + (values[f] - values[b]) * (z[i] - z[b]) / (z[f] - z[b])
        depth = chord - values[i]
        if (nasal_rise < .012 * span[1] or forehead_rise < .006 * span[1] or
                depth < .012 * span[1]):
            continue
        score = depth / span[1] + .25 * min(nasal_rise, forehead_rise) / span[1]
        if prior is not None:
            score -= .002 * min(abs(z[i] - prior[2]) / span[2], 1)
        options.append((score, i, nasal_rise / span[1], forehead_rise / span[1], depth / span[1]))
    if not options:
        return None, "No observed nasofrontal concavity between nose and forehead."
    _, i, nasal, forehead, depth = max(options)
    near = np.flatnonzero((np.abs(q[:, 2] - z[i]) < 1.5 * half_band) &
                          (np.abs(q[:, 0] - x_mid[i]) < .14 * eye_width) &
                          (np.abs(q[:, 1] - values[i]) < .05 * span[1]))
    if len(near) < 2:
        return None, "Nasal root vertex support is insufficient."
    target = np.array([x_mid[i], values[i], z[i]])
    index = near[np.argmin(np.sum(((q[near] - target) / span) ** 2, axis=1))]
    return (index, float(np.clip(.34 + 5 * depth, .34, .92)),
            {"root_chord_depth": depth, "nasal_rise": nasal,
             "forehead_rise": forehead, "facial_plane_distance": face_depth[i]}), None


@njit(cache=False)
def _triangle_envelope(projected, faces, size):
    """Side-view z-buffer. Only measured triangles can cover a grid cell."""
    depth = np.full((size, size), -np.inf)
    for face in faces:
        a, b, c = projected[face[0]], projected[face[1]], projected[face[2]]
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(size - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(size - 1, int(np.floor(max(a[1], b[1], c[1]))))
        bx, by = b[0] - a[0], b[1] - a[1]
        cx, cy = c[0] - a[0], c[1] - a[1]
        det = bx * cy - by * cx
        if abs(det) < 1e-9:
            continue
        for row in range(y0, y1 + 1):
            for col in range(x0, x1 + 1):
                dx, dy = col - a[0], row - a[1]
                u, v = (dx * cy - dy * cx) / det, (bx * dy - by * dx) / det
                if u >= -1e-8 and v >= -1e-8 and u + v <= 1 + 1e-8:
                    h = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                    depth[row, col] = max(depth[row, col], h)
    return depth


def _triangle_point(q, faces, yz, side, expected_x, span):
    """Exact outer intersection of an accepted ear triangle at one grid cell."""
    triangles = q[faces]
    a = triangles[:, 0, 1:]
    b = triangles[:, 1, 1:] - a
    c = triangles[:, 2, 1:] - a
    w = np.asarray(yz) - a
    determinant = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    valid = np.abs(determinant) > 1e-12
    u = np.divide(w[:, 0] * c[:, 1] - w[:, 1] * c[:, 0], determinant,
                  out=np.zeros(len(faces)), where=valid)
    v = np.divide(b[:, 0] * w[:, 1] - b[:, 1] * w[:, 0], determinant,
                  out=np.zeros(len(faces)), where=valid)
    inside = valid & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    if not inside.any():
        return None
    x = (triangles[:, 0, 0] + u * (triangles[:, 1, 0] - triangles[:, 0, 0]) +
         v * (triangles[:, 2, 0] - triangles[:, 0, 0]))
    chosen = np.max(side * x[inside]) * side
    # The precise triangle must be the same outer layer used by the anatomical
    # relief test. Otherwise the grid mixed overlaid surfaces or a crop seam.
    if abs(chosen - expected_x) > .03 * span[0]:
        return None
    return np.array([chosen, yz[0], yz[1]])


def _ear(q, a, side, prior, span, faces=None, exact=False):
    eyes = (a["orbit_left"] + a["orbit_right"]) / 2
    nose = a["nose_tip"]
    rise = eyes[2] - nose[2]
    # Orbits identify the face side of the ear; nose height bounds its lower
    # search. This is intentionally a broad candidate region, not a label.
    y_lo, y_hi = eyes[1] - .67 * span[1], eyes[1] - .17 * span[1]
    z_lo, z_hi = nose[2] - .23 * span[2], eyes[2] + .21 * span[2]
    mid = (a["orbit_left"][0] + a["orbit_right"][0]) / 2
    region = a.get("ear_region_left" if side == 1 else "ear_region_right")
    lateral = side * (q[:, 0] - mid)
    ids = np.flatnonzero((lateral > .27 * span[0]) & (q[:, 1] > y_lo) & (q[:, 1] < y_hi) &
                         (q[:, 2] > z_lo) & (q[:, 2] < z_hi))
    if len(ids) < 100:
        return None, "Auricular surface is missing or too sparse."
    local = q[ids]
    ys = np.linspace(y_lo, y_hi, 115)
    zs = np.linspace(z_lo, z_hi, 115)
    yy, zz = np.meshgrid(ys, zs)
    if faces is None:
        tree = cKDTree(local[:, 1:] / span[1:])
        spacing = tree.query(local[:, 1:] / span[1:], k=2, workers=1)[0][:, 1]
        if np.median(spacing) > .012:
            return None, "Fine tragus and notch relief is unresolved."
        queries = np.column_stack((yy.ravel(), zz.ravel())) / span[1:]
        distance, neighbors = tree.query(queries, k=6, workers=1)
        weights = np.exp(-.5 * (distance / .007) ** 2)
        weights[distance > .018] = 0
        observed = ((distance[:, 0] < .010) & (weights.sum(axis=1) > .35)).reshape(yy.shape)
        outer = (weights * lateral[ids[neighbors]]).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-9)
        outer = outer.reshape(yy.shape)
    else:
        # A sparse but continuous ear can appear perforated if coverage is
        # estimated only from vertex spacing. Intersect the original measured
        # triangles, excluding facets too coarse to resolve local ear relief.
        inside = np.zeros(len(q), dtype=bool)
        inside[ids] = True
        triangles = faces[inside[faces].all(axis=1)]
        corners = q[triangles] / span
        edges = corners - np.roll(corners, 1, axis=1)
        triangles = triangles[(np.sum(edges * edges, axis=2) < .055**2).all(axis=1)]
        projected = np.column_stack(((q[:, 1]-y_lo)/(ys[1]-ys[0]),
                                     (q[:, 2]-z_lo)/(zs[1]-zs[0]), lateral))
        outer = _triangle_envelope(projected, triangles, len(ys))
        observed = np.isfinite(outer)
        outer[~observed] = np.nan
    # Without a registered ear, the whole side window supplies the search
    # evidence. With a matched region, the local windows below establish
    # coverage at the actual notch; missing neck or cheek cells are irrelevant.
    if region is None and observed.mean() < .50:
        return None, "Auricular patch has insufficient observed coverage."
    if region is not None:
        # With an observed tragal ridge, search its immediate upper attachment.
        # Posterior conchal depth and the inferior ridge must both be visible.
        near = np.hypot((yy-region[1]) / span[1], (zz-region[2]) / span[2]) < .042
        choices = []
        for r, c in np.argwhere(near & observed):
            if r < 7 or c < 8 or r + 6 >= len(zs) or c + 5 >= len(ys):
                continue
            if observed[r-6:r+6, c-7:c+5].mean() < .96:
                continue
            h = outer[r, c]
            below = np.max(outer[r-6:r-1, c-2:c+3]) - h
            behind = h - np.quantile(outer[r-2:r+3, c-7:c-2], .20)
            above = np.quantile(outer[r+2:r+6, c-2:c+3], .85) - h
            if not np.isfinite(below + behind + above) or min(below, behind) < .004 * span[0] or above < .002 * span[0]:
                continue
            target = np.array([mid + side*h, yy[r,c], zz[r,c]])
            deviation = np.linalg.norm((target-region) / span)
            score = min(below, behind, .025 * span[0]) / span[0] - .70 * deviation
            choices.append((score, r, c, below, behind, above, deviation))
        if choices:
            best = max(choices)
            # Adjacent grid cells can exchange rank after a minute rigid-fit
            # perturbation. If their scores differ by less than the relief
            # resolution, use proximity to the independently matched tragal
            # region to select within that same physical fold. Never switch
            # to a distant structure or relax any observed-relief gate.
            local_ties = [item for item in choices
                          if best[0] - item[0] <= .003 and
                          max(abs(best[1] - item[1]), abs(best[2] - item[2])) <= 1]
            _, r, c, below, behind, above, _ = min(
                local_ties, key=lambda item: (item[6], -item[0], item[1], item[2]))
            target = np.array([mid + side*outer[r,c], yy[r,c], zz[r,c]])
            if exact and faces is not None:
                point = _triangle_point(q, triangles, target[1:], side, target[0], span)
                if point is not None:
                    return (point, .70, {"notch_depth": below/span[0], "concha_contrast": behind/span[0],
                                          "superior_rise": above/span[0]}), None
            else:
                selected = ids[np.argmin(np.linalg.norm((q[ids]-target) / span, axis=1))]
                if np.linalg.norm((q[selected]-target) / span) < .02:
                    return (selected, .70, {"notch_depth": below/span[0], "concha_contrast": behind/span[0],
                                            "superior_rise": above/span[0]}), None
    # A compact tragus is a lateral ridge with conchal hollow posterior to it.
    # Its landmark is the supported depression immediately superior to its
    # anterior ridge, rather than the auricular margin or a coarse ear peak.
    options = []
    dy, dz = ys[1] - ys[0], zs[1] - zs[0]
    for row in range(8, len(zs)-13):
        if not nose[2] - .12 * span[2] < zs[row] < eyes[2] + .08 * span[2]:
            continue
        for col in range(10, len(ys)-10):
            if region is not None and (abs(ys[col] - region[1]) > .09 * span[1]
                                       or abs(zs[row] - region[2]) > .09 * span[2]):
                continue
            if not observed[row-5:row+11, col-9:col+9].mean() > .92 or not observed[row, col]:
                continue
            peak = outer[row, col]
            if peak < np.max(outer[row-2:row+3, col-2:col+3]) - .001 * span[0]:
                continue
            posterior = outer[row-3:row+4, col-9:col-3]
            anterior = outer[row-3:row+4, col+3:col+9]
            concha = peak - np.quantile(posterior, .20)
            front_fall = peak - np.quantile(anterior, .40)
            if not np.isfinite(concha + front_fall) or concha < .012 * span[0] or front_fall < .005 * span[0]:
                continue
            # A notch must lie above the tragus within a few percent of head
            # height, then rise again into an observed superior ear ridge.
            for dr in range(3, 11):
                r = row + dr
                notch = outer[r, col-2:col+4]
                nc = col - 2 + int(np.argmin(notch))
                if not observed[r, nc]:
                    continue
                depression = peak - outer[r, nc]
                superior = np.max(outer[r+3:r+9, nc-3:nc+4]) - outer[r, nc]
                if not np.isfinite(depression + superior) or depression < .007 * span[0] or superior < .006 * span[0]:
                    continue
                if prior is not None:
                    prior_penalty = .002 * min(np.linalg.norm((np.array([side * outer[r,nc]+mid, yy[r,nc], zz[r,nc]])-prior)/span), 1)
                else:
                    prior_penalty = 0.
                score = (min(concha, .04*span[0]) + min(depression, .03*span[0]) +
                         min(superior, .03*span[0])) / span[0] - prior_penalty
                if region is not None:
                    score -= .16 * np.linalg.norm(([ys[nc], zs[r]] - region[1:]) / span[1:])
                options.append((score, r, nc, row, concha/span[0], depression/span[0], superior/span[0]))
    if not options:
        return None, "No resolved tragus, concha, and superior notch conjunction."
    _, row, col, peak_row, concha, depression, superior = max(options)
    target = np.array([mid + side * outer[row, col], yy[row, col], zz[row, col]])
    if exact and faces is not None:
        point = _triangle_point(q, triangles, target[1:], side, target[0], span)
        if point is None:
            return None, "Notch grid cell lacks a matching original triangle."
        return (point, float(np.clip(.3 + 5 * min(concha, depression, superior), .3, .88)),
                {"concha_contrast": concha, "notch_depth": depression,
                 "superior_rise": superior, "tragus_height": float(zs[peak_row])}), None
    near = ids[(np.abs(q[ids, 1] - target[1]) < 2.5 * dy) &
               (np.abs(q[ids, 2] - target[2]) < 2.5 * dz) &
               (np.abs(lateral[ids] - outer[row, col]) < .025 * span[0])]
    if len(near) < 2:
        return None, "Superior tragal notch lacks a supported surface vertex."
    index = near[np.argmin(np.sum(((q[near] - target) / span) ** 2, axis=1))]
    return (index, float(np.clip(.3 + 5 * min(concha, depression, superior), .3, .88)),
            {"concha_contrast": concha, "notch_depth": depression,
             "superior_rise": superior, "tragus_height": float(zs[peak_row])}), None


def ear_attachment_evidence(mesh, pose, anchors, point, side):
    """Evaluate observed tragal ridge, concha and upper edge at a surface point.

    This uses the same bounded side-view samples as the direct search, but
    never searches for or moves the point. It lets two independent landmark
    methods be compared on their local physical support.
    """
    if side not in (-1, 1):
        raise GeometryError("Ear side must be -1 or 1.")
    vertices, q, a, _, _, span = _input(mesh, pose, anchors, None)
    p = _point(point, "ear point")
    qp = (p - pose.origin) @ pose.axes / pose.scale
    eyes = (a["orbit_left"] + a["orbit_right"]) * .5
    nose = a["nose_tip"]
    y_lo, y_hi = eyes[1] - .67 * span[1], eyes[1] - .17 * span[1]
    z_lo, z_hi = nose[2] - .23 * span[2], eyes[2] + .21 * span[2]
    mid = eyes[0]
    lateral = side * (q[:, 0] - mid)
    ids = np.flatnonzero((lateral > .27 * span[0]) & (q[:, 1] > y_lo) & (q[:, 1] < y_hi) &
                         (q[:, 2] > z_lo) & (q[:, 2] < z_hi))
    if len(ids) < 100:
        return None
    ys, zs = np.linspace(y_lo, y_hi, 115), np.linspace(z_lo, z_hi, 115)
    r, c = int(np.argmin(abs(zs - qp[2]))), int(np.argmin(abs(ys - qp[1])))
    if r < 7 or c < 8 or r + 6 >= len(zs) or c + 5 >= len(ys):
        return None
    tree = cKDTree(q[ids, 1:] / span[1:])
    # Only the 12 x 12 support window used below is needed. In this local
    # lattice the candidate cell is (6, 7).
    yy, zz = np.meshgrid(ys[c-7:c+5], zs[r-6:r+6])
    queries = np.column_stack((yy.ravel(), zz.ravel())) / span[1:]
    distance, neighbors = tree.query(queries, k=6, workers=1)
    weights = np.exp(-.5 * (distance / .007) ** 2)
    weights[distance > .018] = 0
    observed = ((distance[:, 0] < .010) & (weights.sum(axis=1) > .35)).reshape(yy.shape)
    outer = ((weights * lateral[ids[neighbors]]).sum(axis=1) /
             np.maximum(weights.sum(axis=1), 1e-9)).reshape(yy.shape)
    if not observed[6, 7]:
        return None
    h = outer[6, 7]
    below_region = outer[0:5, 5:10][observed[0:5, 5:10]]
    behind_region = outer[4:9, 0:5][observed[4:9, 0:5]]
    above_region = outer[8:12, 5:10][observed[8:12, 5:10]]
    if min(map(len, (below_region, behind_region, above_region))) < 18:
        return None
    below = (np.max(below_region) - h) / span[0]
    behind = (h - np.quantile(behind_region, .20)) / span[0]
    above = (np.quantile(above_region, .85) - h) / span[0]
    return {"coverage": float(observed.mean()),
            "inferior_ridge": float(below), "conchal_hollow": float(behind),
            "superior_ridge": float(above),
            "surface_offset": float(abs(side * (qp[0] - mid) - h) / span[0])}


def localize_targets(mesh, pose, anchors, prior=None):
    """Return ``(raw_points, quality)`` using raw nose/orbit context.

    ``pose`` has ``origin``, positive ``scale``, and orthonormal ``axes`` columns
    patient left, anterior, superior. ``anchors`` holds raw ``nose_tip``,
    ``orbit_left``, ``orbit_right`` and optionally ``forehead`` points. A prior
    may only break ties between candidates passing anatomical evidence gates.
    Unsupported labels are omitted and explained in ``quality['abstentions']``.
    """
    vertices, q, a, p, _low, span = _input(mesh, pose, anchors, prior)
    points = {}
    quality = {name: 0.0 for name in NAMES}
    quality.update(method="anchor_constrained_surface_relief_v1", evidence={}, abstentions={})
    for name, finder in (("Se", lambda: _sellion(q, a, p.get("Se"), span)),
                         ("TrL", lambda: _ear(q, a, 1, p.get("TrL"), span)),
                         ("TrR", lambda: _ear(q, a, -1, p.get("TrR"), span))):
        found, reason = finder()
        if found is None and name != "Se" and getattr(mesh, "faces", None) is not None:
            side = 1 if name == "TrL" else -1
            found, reason = _ear(q, a, side, p.get(name), span, faces=mesh.faces)
        if found is None:
            quality["abstentions"][name] = reason
        else:
            index, confidence, evidence = found
            points[name] = vertices[index].copy()
            quality[name] = confidence
            quality["evidence"][name] = evidence
    return points, quality


def recover_visible_notches(mesh, pose, anchors, hidden, prior=None):
    """Recover only flagged ears from an original, visible triangle section.

    ``hidden`` maps TrL/TrR to the earlier point in STL coordinates. The same
    strict notch/concha/ridge tests run against an exact outer triangle
    envelope. A candidate must remain within 10% of head scale of that earlier
    point and must pass the independent multi-angle visibility check. A caller
    may require corroboration from another face view before replacing a point.
    Normal localization never calls this path.
    """
    if not isinstance(hidden, Mapping) or not hidden:
        return {}
    try:
        _, q, a, p, _, span = _input(mesh, pose, anchors, prior)
        faces = np.asarray(mesh.faces, dtype=int)
    except (GeometryError, AttributeError, TypeError, ValueError):
        return {}
    if faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces):
        return {}
    from .surface_visibility import obscured_ear_points

    recovered = {}
    for name, side in (("TrL", 1), ("TrR", -1)):
        if name not in hidden:
            continue
        original = np.asarray(hidden[name], dtype=float)
        if original.shape != (3,) or not np.isfinite(original).all():
            continue
        found, _ = _ear(q, a, side, p.get(name), span, faces=faces, exact=True)
        if found is None:
            continue
        qpoint = found[0]
        candidate = qpoint * pose.scale @ pose.axes.T + pose.origin
        if np.linalg.norm(candidate - original) > .10 * pose.scale:
            continue
        if obscured_ear_points(mesh, pose, {name: candidate}):
            continue
        recovered[name] = candidate
    return recovered
