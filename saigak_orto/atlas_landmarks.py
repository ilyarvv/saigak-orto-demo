"""Conservative, local geometric landmark proposals in an existing head frame.

This is an offline surface-relief heuristic, not a clinical landmark detector.
A frame or atlas prior alone is insufficient evidence: a nasal-root depression
or a compact auricular relief is required for each returned point. Returned points
are observed surface vertices in the original mesh coordinates. Confidence is
an evidence score in [0, 1], not an estimated clinical accuracy probability.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, maximum_filter
from scipy.spatial import cKDTree

from .geometry import GeometryError, LANDMARKS


def _reject(message):
    raise GeometryError(message + " Поставьте ориентиры вручную.")


def _profile(q, mid, low, span):
    """Anterior midline and adjacent cheek envelopes, with explicit coverage."""
    heights = np.linspace(low[2] + .10 * span[2], low[2] + .87 * span[2], 170)
    curves = np.full((2, len(heights)), np.nan)
    lateral = np.abs(q[:, 0] - mid)
    front = q[:, 1] > low[1] + .48 * span[1]
    for j, z in enumerate(heights):
        section = (np.abs(q[:, 2] - z) < .014 * span[2]) & front
        for k, strip in enumerate((lateral < .038 * span[0],
                                   (lateral > .105 * span[0]) & (lateral < .235 * span[0]))):
            values = q[section & strip, 1]
            if len(values) >= 4:
                curves[k, j] = np.quantile(values, .90)
    good = np.isfinite(curves).all(axis=0)
    if good.sum() < .68 * len(heights):
        _reject("Недостаточно поверхности лица для локализации Se.")
    # A missing portion longer than 4% head height must not become an invented
    # profile valley. Short sampling gaps can be interpolated.
    for k in range(2):
        valid = np.isfinite(curves[k])
        curves[k] = gaussian_filter1d(np.interp(heights, heights[valid], curves[k, valid]), 1.5)
    return heights, curves[0], curves[1], good


def _sellion(q, mid, low, span, prior):
    heights, front, cheeks, coverage = _profile(q, mid, low, span)
    relief = front - cheeks
    options = []
    # A root is a profile minimum with nasal projection below it and forehead
    # support above it, rather than the most anterior point (the nose tip).
    for j in range(3, len(heights) - 3):
        z = heights[j]
        if not low[2] + .22 * span[2] < z < low[2] + .76 * span[2]:
            continue
        below = np.flatnonzero((heights >= z - .22 * span[2]) &
                               (heights <= z - .035 * span[2]) & coverage)
        above = np.flatnonzero((heights >= z + .025 * span[2]) &
                               (heights <= z + .14 * span[2]) & coverage)
        if min(len(below), len(above)) < 4:
            continue
        nose = below[np.argmax(relief[below])]
        projection = float(relief[nose]) / span[1]
        recess = float(front[nose] - front[j]) / span[1]
        forehead = float(np.max(front[above]) - front[j]) / span[1]
        # Approximate frames may pitch the face. A root can be a depression
        # relative to the nasal/forehead chord even when its absolute anterior
        # coordinate is not a local minimum. Smooth ellipsoids are concave in
        # this projection and fail this positive chord-depth test.
        t = (z - heights[nose]) / (heights[above] - heights[nose])
        chord_depth = float(np.max((1 - t) * front[nose] + t * front[above]) - front[j]) / span[1]
        # Verify actual observations near all three profile features.
        support = coverage[max(0, j-4):j+5].mean()
        if projection < .014 or recess < .012 or chord_depth < .008 or support < .78:
            continue
        evidence = min(projection / .055, 1) + min(recess / .07, 1) + min(chord_depth / .035, 1)
        # Saturated feature scores give long ties on a deep nasal bridge. Prefer
        # the deepest relative depression between the nose and forehead.
        score = evidence + 5.0 * chord_depth + 1.5 * np.clip(forehead, -.1, .1)
        if prior is not None:
            score -= .10 * min(abs(z - prior[2]) / (.12 * span[2]), 1)
        options.append((score, j, evidence, projection, recess, forehead, chord_depth))
    if not options:
        _reject("Не выделена впадина корня носа между носом и лбом.")
    _, j, evidence, projection, recess, forehead, chord_depth = max(options)
    target = np.array([mid, front[j], heights[j]])
    region = (np.abs(q[:, 0] - mid) < .05 * span[0]) & (q[:, 1] > low[1] + .5 * span[1])
    ids = np.flatnonzero(region)
    distance = np.sum(((q[ids] - target) / (span * [.025, .04, .02])) ** 2, axis=1)
    index = ids[np.argmin(distance)]
    return index, float(np.clip(.30 + .20 * evidence, 0, .95)), {
        "nasal_projection": projection, "root_recess": recess, "forehead_rise": forehead,
        "root_chord_depth": chord_depth,
    }


def _lateral_envelope(q, side, mid, low, span):
    """Sample the outer lateral surface on a regular anterior/superior grid.

    Projected neighbours are used only within a bounded physical radius; missing
    data remain unsupported. A broad/fine difference removes smooth head shape
    without assuming ears coincide with the maximum lateral coordinate.
    """
    lateral = side * (q[:, 0] - mid)
    ids = np.flatnonzero(lateral > .22 * span[0])
    if len(ids) < 100:
        _reject("Недостаточно боковой поверхности для поиска уха.")
    y = np.linspace(low[1] + .14 * span[1], low[1] + .85 * span[1], 108)
    z = np.linspace(low[2] + .10 * span[2], low[2] + .83 * span[2], 112)
    yy, zz = np.meshgrid(y, z)
    # Scale projection axes by head dimensions so anisotropy does not distort
    # the sampling support. This is a bounded envelope, not a nearest extreme.
    projected = q[ids, 1:] / span[1:]
    tree = cKDTree(projected)
    query = np.column_stack((yy.ravel(), zz.ravel())) / span[1:]
    distance, neighbours = tree.query(query, k=min(12, len(ids)), workers=1)
    usable = distance <= .022
    supported = usable.sum(axis=1) >= 2
    values = np.max(np.where(usable, lateral[ids[neighbours]], -np.inf), axis=1)
    values[~supported] = 0
    shape = yy.shape
    mask = supported.reshape(shape).astype(float)
    grid = values.reshape(shape)
    # Normalized smoothing never treats a hole as zero lateral coordinate.
    fine_weight = gaussian_filter(mask, 1.0)
    broad_weight = gaussian_filter(mask, (7.0, 7.0))
    fine = gaussian_filter(grid, 1.0) / np.maximum(fine_weight, 1e-9)
    broad = gaussian_filter(grid, (7.0, 7.0)) / np.maximum(broad_weight, 1e-9)
    observed = (fine_weight > .72) & (broad_weight > .85)
    return yy, zz, fine, (fine - broad) / span[0], observed, ids


def _compact_tragus(q, ids, side, mid, span, coarse):
    """Optional fine-scale refinement; an unresolvable concha is not a failure.

    The coarse envelope deliberately pools over a few millimetres. Re-sample
    this small patch without that maximum pooling, then require a compact
    anterior ridge with a supported posterior depression at two scales. This
    does not identify a tragus from an arbitrary lateral maximum or a prior.
    """
    region = ((np.abs(q[ids, 1] - coarse[1]) < .15 * span[1]) &
              (q[ids, 2] > coarse[2] - .13 * span[2]) &
              (q[ids, 2] < coarse[2] + .11 * span[2]))
    local = ids[region]
    if len(local) < 35:
        return None
    tree = cKDTree(q[local, 1:] / span[1:])
    # Resolve the feature only when native support is appreciably finer than
    # its anticipated 1--4% head-dimension footprint.
    spacing = tree.query(q[local, 1:] / span[1:], k=2, workers=1)[0][:, 1]
    if np.median(spacing) > .012:
        return None
    ys = np.arange(coarse[1] - .13 * span[1], coarse[1] + .13 * span[1], .004 * span[1])
    zs = np.arange(coarse[2] - .105 * span[2], coarse[2] + .085 * span[2], .004 * span[2])
    yy, zz = np.meshgrid(ys, zs)
    queries = np.column_stack((yy.ravel(), zz.ravel())) / span[1:]
    distance, neighbours = tree.query(queries, k=4, workers=1)
    weights = np.exp(-.5 * (distance / .006) ** 2)
    weights[distance > .016] = 0
    observed = ((distance[:, 0] < .010) & (weights.sum(axis=1) > .4)).reshape(yy.shape)
    lateral = side * (q[local, 0] - mid)
    fine = (np.sum(weights * lateral[neighbours], axis=1) /
            np.maximum(weights.sum(axis=1), 1e-9)).reshape(yy.shape)
    fine = gaussian_filter(fine, .7)
    residuals = [(fine - gaussian_filter(fine, sigma)) / span[0] for sigma in (3., 4.5)]
    detail = residuals[0]
    stable_support = gaussian_filter(observed.astype(float), 4.5) > .94
    peaks = ((detail == maximum_filter(detail, size=5)) & observed & stable_support &
             (detail > .004) & (yy > coarse[1] - .02 * span[1]))
    options = []
    for row, col in np.argwhere(peaks):
        # A crop boundary or interpolated gap cannot supply a conchal trough.
        if row < 4 or col < 7 or row > len(zs) - 5 or col > len(ys) - 7:
            continue
        posterior = ((yy < yy[row, col] - .012 * span[1]) &
                     (yy > yy[row, col] - .055 * span[1]) &
                     (np.abs(zz - zz[row, col]) < .020 * span[2]) & observed)
        anterior = ((yy > yy[row, col] + .012 * span[1]) &
                    (yy < yy[row, col] + .045 * span[1]) &
                    (np.abs(zz - zz[row, col]) < .014 * span[2]) & observed)
        if min(posterior.sum(), anterior.sum()) < 8:
            continue
        contrasts = []
        supported = True
        for residual in residuals:
            trough = float(np.quantile(residual[posterior], .15))
            rise = float(residual[row, col] - trough)
            front_fall = float(residual[row, col] - np.quantile(residual[anterior], .35))
            if trough > -.0015 or rise < .007 or front_fall < .003:
                supported = False
                break
            contrasts.append(rise)
        if not supported:
            continue
        components, _ = label((detail > .38 * detail[row, col]) & observed)
        component = components == components[row, col]
        height = float(np.ptp(zz[component]) / span[2])
        depth = float(np.ptp(yy[component]) / span[1])
        if not .008 < height < .095 or not .008 < depth < .080:
            continue
        # Return the upper shoulder of this compact ridge. The broad superior
        # helix and the global anterior auricular edge are excluded above.
        target = np.array([mid + side * fine[row, col], yy[row, col],
                           zz[row, col] + .20 * height * span[2]])
        score = min(contrasts) - .02 * abs(target[1] - coarse[1]) / span[1]
        options.append((score, target, min(contrasts)))
    if not options:
        return None
    _, target, contrast = max(options, key=lambda item: item[0])
    nearby = local[(np.abs(q[local, 1] - target[1]) < .020 * span[1]) &
                   (np.abs(q[local, 2] - target[2]) < .020 * span[2])]
    if not len(nearby):
        return None
    index = nearby[np.argmin(np.sum(((q[nearby] - target) / (span * [.025, .010, .010])) ** 2, axis=1))]
    return index, contrast


def _tragion(q, side, mid, low, span, root_z, prior):
    yy, zz, outer, relief, observed, ids = _lateral_envelope(q, side, mid, low, span)
    region = ((zz > root_z - .29 * span[2]) & (zz < root_z + .10 * span[2]) &
              (yy > low[1] + .25 * span[1]) & (yy < low[1] + .74 * span[1]))
    # Border-touching components are not accepted as reconstructed ears.
    allowed = observed & region
    components, count = label((relief > .009) & allowed)
    options = []
    for component in range(1, count + 1):
        cells = components == component
        n = int(cells.sum())
        if n < 10:
            continue
        peak = float(relief[cells].max())
        h = float(np.ptp(zz[cells]) / span[2])
        d = float(np.ptp(yy[cells]) / span[1])
        if peak < .015 or not .028 < h < .28 or not .020 < d < .27:
            continue
        weights = np.maximum(relief[cells] - .007, 0)
        cy = float(np.average(yy[cells], weights=weights))
        cz = float(np.average(zz[cells], weights=weights))
        # Include the falling anterior flank, but exclude the broad scalp and
        # the helix's outermost lateral peak. Tragion is at the anterior upper
        # attachment region, not the ear's tip or superior helix extremum.
        rows = np.flatnonzero((zz[:, 0] >= cz) &
                              (zz[:, 0] <= cz + .30 * h * span[2]))
        edge_options = []
        for row in rows:
            occupied = np.flatnonzero(cells[row])
            if not len(occupied):
                continue
            end = int(occupied.max())
            start = int(occupied.min())
            limit = min(end + 9, relief.shape[1] - 2)
            edge = end
            level = max(.0035, .24 * peak)
            while edge < limit and observed[row, edge + 1] and relief[row, edge + 1] > level:
                edge += 1
            if edge >= relief.shape[1] - 2 or not observed[row, edge + 1]:
                continue
            fall = float(relief[row, max(start, edge - 3)] - relief[row, edge + 1])
            if fall < .004:
                continue
            target_z = cz + .12 * h * span[2]
            score = fall / max(peak, .015) - .25 * abs(zz[row, edge] - target_z) / (h * span[2])
            edge_options.append((score, row, edge))
        if not edge_options:
            continue
        _, row, col = max(edge_options)
        target = np.array([mid + side * outer[row, col], yy[row, col], zz[row, col]])
        # Ensure anterior margin has genuine relief behind it and observed
        # surface in front; otherwise a crop edge can mimic an auricle.
        if yy[row, col] - cy < .10 * d * span[1]:
            continue
        score = min(peak / .045, 1) + min(h / .10, 1) + min(d / .10, 1)
        if prior is not None:
            score -= .12 * min(np.linalg.norm((target - prior) / span) / .20, 1)
        options.append((score, target, peak, h, d))
    if not options:
        _reject("Не выделен передний верхний край рельефа " + ("левого" if side > 0 else "правого") + " уха.")
    score, target, peak, h, d = max(options, key=lambda item: item[0])
    # Snap to an observed outer-side vertex near the anterior edge. Squared
    # lateral distance matches the envelope; it never rewards lateral extrema.
    candidates = ids[(np.abs(q[ids, 1] - target[1]) < .035 * span[1]) &
                     (np.abs(q[ids, 2] - target[2]) < .035 * span[2])]
    if len(candidates) < 3:
        _reject("Поверхность у переднего края уха недостаточно полна.")
    distance = np.sum(((q[candidates] - target) / (span * [.035, .018, .018])) ** 2, axis=1)
    index = candidates[np.argmin(distance)]
    confidence = float(np.clip(.25 + .21 * score, 0, .92))
    evidence = {"ear_relief": peak, "ear_height_fraction": h, "ear_depth_fraction": d,
                "tragion_detail": "auricular_margin", "tragus_prominence": 0.0}
    refinement = _compact_tragus(q, ids, side, mid, span, target)
    if refinement is not None:
        index, prominence = refinement
        evidence.update(tragion_detail="compact_tragus", tragus_prominence=float(prominence))
        confidence = min(.95, confidence + .08)
    else:
        confidence = min(.62, confidence * .72)
    return index, confidence, evidence


def localize(mesh, origin, axes, scale, prior=None):
    """Return ``(raw_points, quality)`` or raise :class:`GeometryError`.

    ``axes`` columns are patient left, anterior, superior, and must satisfy
    ``anterior × left = superior``. ``scale`` is a positive scalar. ``prior`` is
    optional canonical-space ``(Se, TrL, TrR)`` data; it weakly ranks candidates
    that already pass the same geometric evidence gates as unassisted search.
    Per-landmark ``quality['Se'/'TrL'/'TrR']`` values are scalar evidence scores.
    Missing prior rows may contain NaNs. Unsupported landmarks are omitted and
    have a zero evidence score plus a reason in ``quality['abstentions']``. A
    finite ear prior can delimit the height search if Se is unavailable, but
    still cannot bypass the required ear relief. No atlas-only point is emitted.
    If no landmark is supported, GeometryError is raised.
    """
    try:
        vertices = np.asarray(mesh.vertices, dtype=float)
        origin = np.asarray(origin, dtype=float)
        axes = np.asarray(axes, dtype=float)
        scale = float(scale)
    except (AttributeError, TypeError, ValueError) as exc:
        raise GeometryError("Некорректная поверхность или каноническая система координат.") from exc
    if (vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 200 or
            not np.isfinite(vertices).all() or origin.shape != (3,) or not np.isfinite(origin).all() or
            axes.shape != (3, 3) or not np.isfinite(axes).all() or not np.isfinite(scale) or scale <= 0):
        raise GeometryError("Некорректная поверхность или каноническая система координат.")
    if (not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5) or
            not np.allclose(np.cross(axes[:, 1], axes[:, 0]), axes[:, 2], atol=1e-5)):
        raise GeometryError("Оси должны задавать ортонормированный анатомический базис.")
    if prior is not None:
        try:
            prior = np.asarray(prior, dtype=float)
        except (TypeError, ValueError) as exc:
            raise GeometryError("Атласный prior должен иметь форму (3, 3).") from exc
        if prior.shape != (3, 3) or np.isinf(prior).any():
            raise GeometryError("Атласный prior должен иметь форму (3, 3), без бесконечных значений.")
    priors = ([None, None, None] if prior is None else
              [row if np.isfinite(row).all() else None for row in prior])
    vertices = np.unique(vertices, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        q = (vertices - origin) @ axes / scale
    if len(vertices) < 200 or not np.isfinite(q).all():
        raise GeometryError("Недостаточно конечных уникальных точек поверхности.")
    low, high = np.quantile(q, [.005, .995], axis=0)
    span = high - low
    if np.min(span) < 1e-8 or np.min(span) < np.max(span) * .08:
        raise GeometryError("Недостаточный объём поверхности для анатомических ориентиров.")
    mid = float((low[0] + high[0]) / 2)
    result = {}
    quality = {name: 0.0 for name in LANDMARKS}
    quality.update(method="local_surface_relief_v1", evidence={}, abstentions={})
    root_z = None
    try:
        se, se_confidence, se_evidence = _sellion(q, mid, low, span, priors[0])
        result["Se"] = vertices[se].copy()
        quality["Se"] = se_confidence
        quality["evidence"]["Se"] = se_evidence
        root_z = q[se, 2]
    except GeometryError as exc:
        quality["abstentions"]["Se"] = str(exc)
    for name, side, p in (("TrL", 1, 1), ("TrR", -1, 2)):
        if root_z is None and priors[p] is None:
            quality["abstentions"][name] = "Нет подтверждённого корня носа или конечного prior для области уха."
            continue
        # The height prior only defines a broad search neighbourhood. The
        # component, dimensions and anterior falling flank must be observed.
        search_height = root_z if root_z is not None else priors[p][2] + .065 * span[2]
        try:
            index, confidence, evidence = _tragion(q, side, mid, low, span, search_height, priors[p])
        except GeometryError as exc:
            quality["abstentions"][name] = str(exc)
            continue
        result[name] = vertices[index].copy()
        quality[name] = confidence
        quality["evidence"][name] = evidence
    if not result:
        _reject("Поверхность не содержит достаточных анатомических признаков для ориентиров.")
    return result, quality
