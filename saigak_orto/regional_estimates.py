"""Conservative, surface-supported proposals for unresolved face landmarks.

This is an offline fallback after landmark localization.  A proposed tragion is
an auricular attachment *region* estimate, not a resolved superior tragal
notch.  The caller must preserve that distinction in reports and the viewer.
Coordinates and uncertainty radii are in native STL units.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.spatial import cKDTree

from .atlas_landmarks import _lateral_envelope, _tragion
from .context_targets import _input, _sellion, _triangle_envelope, ear_attachment_evidence
from .geometry import GeometryError, snap_to_surface


NAMES = ("Se", "TrL", "TrR")


def _boundary_near(mesh, point, radius):
    boundary = getattr(mesh, "boundary_indices", None)
    if boundary is None or len(boundary) == 0:
        return False
    vertices = np.asarray(mesh.vertices)
    edge = vertices[np.asarray(boundary, dtype=int)]
    return bool(np.min(np.linalg.norm(edge - point, axis=1)) < radius)


def _surface_support(q, point, span, side):
    """Reject a side crop or an isolated spike around an auricular candidate."""
    lateral = side * (q[:, 0] - point[0])
    near = ((np.abs(q[:, 1] - point[1]) < .065 * span[1]) &
            (np.abs(q[:, 2] - point[2]) < .075 * span[2]) &
            (lateral > -.060 * span[0]) & (lateral < .035 * span[0]))
    if near.sum() < 45:
        return False
    local = q[near]
    # Genuine ear tissue surrounds the attachment in both height and depth.
    return (np.ptp(local[:, 1]) > .075 * span[1] and
            np.ptp(local[:, 2]) > .080 * span[2] and
            np.count_nonzero(local[:, 2] > point[2] + .025 * span[2]) >= 8 and
            np.count_nonzero(local[:, 2] < point[2] - .025 * span[2]) >= 8)


def _supported_replacement(mesh, pose, anchors, candidate, previous, side):
    """Require an anatomical gain before replacing a hidden measured point."""
    if (previous.shape != (3,) or not np.isfinite(previous).all() or
            np.linalg.norm(candidate - previous) > .13 * pose.scale):
        return False
    evidence = ear_attachment_evidence(mesh, pose, anchors, candidate, side)
    if evidence is None or evidence["coverage"] <= .96:
        return False
    resolved = (evidence["inferior_ridge"] > .004 and
                evidence["conchal_hollow"] > .004 and
                evidence["superior_ridge"] > .002)
    old = ear_attachment_evidence(mesh, pose, anchors, previous, side)
    # A broad matched-ear region may still be a useful *estimated* relocation
    # when the old hidden point has no posterior conchal hollow. It must gain
    # actual hollow relief; this route never upgrades the point to localized.
    gained_hollow = (evidence["conchal_hollow"] > 0 and old is not None and
                     evidence["conchal_hollow"] - old["conchal_hollow"] > .003)
    return resolved or gained_hollow


def _auricular_envelope_transfer(mesh, q, low, span, mid, source, target_side,
                                  target_region, pose):
    """Estimate an unresolved side from both observed ear outlines.

    The corresponding height and offset from the anterior auricular relief
    edge are carried across; the receiving point is still selected from its
    own outer surface. This is only a coarse attachment estimate.
    """
    if target_region is None or getattr(mesh, "faces", None) is None:
        return None
    edges = []
    heights = []
    source_fraction = None
    for side in (-target_side, target_side):
        yy, zz, _, relief, observed, _ = _lateral_envelope(q, side, mid, low, span)
        components, count = label((relief > .009) & observed)
        options = []
        for component in range(1, count + 1):
            cells = components == component
            if (cells.sum() < 80 or relief[cells].max() < .02 or
                    np.ptp(yy[cells]) < .04 * span[1] or
                    np.ptp(zz[cells]) < .04 * span[2]):
                continue
            bottom, top = float(zz[cells].min()), float(zz[cells].max())
            if source_fraction is None:
                fraction = (source[2] - bottom) / (top - bottom)
                if not .15 < fraction < .75:
                    continue
                height = source[2]
            else:
                height = bottom + source_fraction * (top - bottom)
            row = int(np.argmin(abs(zz[:, 0] - height)))
            if not cells[row].any():
                continue
            options.append((float(relief[cells].sum()), float(yy[row, cells[row]].max()),
                            height, (source[2] - bottom) / (top - bottom)))
        if not options:
            return None
        _, front, height, fraction = max(options)
        edges.append(front)
        heights.append(height)
        if source_fraction is None:
            source_fraction = fraction
    offset = source[1] - edges[0]
    if not -.03 * span[1] < offset < .13 * span[1]:
        return None
    target = np.array([edges[1] + min(offset, .04 * span[1]), heights[1]])
    if (abs(target[0] - target_region[1]) > .10 * span[1] or
            abs(target[1] - target_region[2]) > .12 * span[2]):
        return None
    distance = np.linalg.norm((q[:, 1:] - target) / span[1:], axis=1)
    near = np.flatnonzero((distance < .012) & (target_side * (q[:, 0] - mid) > .27 * span[0]))
    if not len(near):
        return None
    # Prefer the observed outer layer at this position, then the closest
    # vertex on that layer. No reflected point is ever emitted.
    outward = target_side * (q[near, 0] - mid)
    outer = near[outward > outward.max() - .012 * span[0]]
    index = int(outer[np.argmin(distance[outer])])
    candidate_q = q[index]
    if len(near) < 3:
        from .context_targets import _triangle_point
        candidate_q = _triangle_point(q, mesh.faces, target, target_side, q[index, 0], span)
        if candidate_q is None:
            return None
    if not _surface_support(q, candidate_q, span, target_side):
        return None
    point = candidate_q * pose.scale @ pose.axes.T + pose.origin
    if _boundary_near(mesh, point, .085 * span[2] * pose.scale):
        return None
    return point


def _lateral_patch(q, side, center_yz, span, cells):
    """Observed outer-ear relief on a regular depth/height lattice."""
    mid = float(np.median(q[:, 0]))
    lateral = side * (q[:, 0] - mid)
    ids = np.flatnonzero(lateral > .20 * span[0])
    if len(ids) < 150:
        return None
    grid = np.arange(-(cells // 2), cells // 2 + 1)
    yy, zz = np.meshgrid(center_yz[0] + grid * .006 * span[1],
                         center_yz[1] + grid * .006 * span[2])
    tree = cKDTree(q[ids, 1:] / span[1:])
    distances, neighbors = tree.query(np.column_stack((yy.ravel(), zz.ravel())) / span[1:], k=4)
    usable = distances < .014
    supported = (distances[:, 0] < .009) & (usable.sum(axis=1) >= 2)
    height = np.max(np.where(usable, lateral[ids[neighbors]], -np.inf), axis=1)
    height[~supported] = 0
    height = height.reshape(yy.shape)
    mask = supported.reshape(yy.shape)
    weight = gaussian_filter(mask.astype(float), 1)
    smooth = gaussian_filter(height, 1) / np.maximum(weight, 1e-8)
    broad = gaussian_filter(height, 5) / np.maximum(gaussian_filter(mask.astype(float), 5), 1e-8)
    return (smooth - broad) / span[0], weight > .75


def _bilateral_guidance(q, source, target_side, span):
    """Align the observed opposite-ear relief patch in depth and height."""
    center = source[1:]
    source_map = _lateral_patch(q, -target_side, center, span, 23)
    target_map = _lateral_patch(q, target_side, center, span, 43)
    if source_map is None or target_map is None:
        return None
    src, src_valid = source_map
    dst, dst_valid = target_map
    if src_valid.mean() < .94 or np.std(src[src_valid]) < .0025:
        return None
    from numpy.lib.stride_tricks import sliding_window_view
    patches = sliding_window_view(dst, src.shape)
    masks = sliding_window_view(dst_valid, src.shape)
    valid = masks.mean(axis=(-2, -1)) > .94
    # Compare local patterns after removing their DC level. A mirrored point
    # alone has no authority: the receiving ear must show a matching pattern.
    template = src - np.mean(src[src_valid])
    centered = patches - patches.mean(axis=(-2, -1), keepdims=True)
    numerator = np.sum(centered * template, axis=(-2, -1))
    denominator = np.linalg.norm(template) * np.linalg.norm(centered, axis=(-2, -1))
    correlation = numerator / np.maximum(denominator, 1e-9)
    correlation[~valid] = -np.inf
    if not np.isfinite(correlation).any():
        return None
    row, col = np.unravel_index(np.argmax(correlation), correlation.shape)
    score = float(correlation[row, col])
    if score < .35:
        return None
    shift = np.array([col, row], dtype=float) - (patches.shape[0] - 1) / 2
    yz = center + shift * .006 * span[1:]
    return yz, score


def _matched_ear_surface(mesh, q, span, mid, side, source, region):
    """Transfer a landmark only where a corresponding physical ear patch is visible."""
    faces = getattr(mesh, "faces", None)
    if faces is None or not len(faces):
        return None
    # Compare both physical relief maps at the same resolution, spacing and
    # orientation. The query is centred on the directly found contralateral
    # ear, so differing triangle densities do not reweight either ear.
    size, half_patch = 55, 10
    step = .007 * span[1:]
    middle = size // 2
    pixels = (q[:, 1:] - source[1:]) / step + middle
    center = np.logical_and(pixels >= -6, pixels <= size + 5).all(axis=1)
    maps = []
    for sign in (-side, side):
        depth = sign * (q[:, 0] - mid)
        selected = (center & (depth > .23 * span[0]))[faces].all(axis=1)
        local_faces = faces[selected]
        edges = q[local_faces] / span
        edges = edges - np.roll(edges, 1, axis=1)
        local_faces = local_faces[(np.sum(edges * edges, axis=2) < .055**2).all(axis=1)]
        surface = _triangle_envelope(np.column_stack((pixels, depth)), local_faces, size)
        valid = np.isfinite(surface)
        if not valid.any():
            return None
        # Remove broad curvature, retaining the local concha and tragal ridge.
        values = np.where(valid, surface, 0.)
        smoothed = gaussian_filter(values, 1) / np.maximum(gaussian_filter(valid.astype(float), 1), 1e-6)
        broad = gaussian_filter(values, 4) / np.maximum(gaussian_filter(valid.astype(float), 4), 1e-6)
        maps.append(((smoothed - broad) / span[0], valid, surface))
    from scipy.signal import correlate
    from scipy.ndimage import minimum_filter
    src, observed, _ = maps[0]
    dst, valid, depth = maps[1]
    sl = slice(middle-half_patch, middle+half_patch+1)
    if not observed[sl, sl].all():
        return None
    patch = src[sl, sl].copy()
    patch -= patch.mean()
    # With no fine relief on either side, smooth temporal skin cannot provide
    # a correspondence even if the two patches share overall head curvature.
    if np.std(patch) < .0025:
        return None
    window = np.ones_like(patch)
    total = correlate(dst, window, mode="same")
    variance = np.maximum(0., correlate(dst**2, window, mode="same") - total**2 / patch.size)
    scores = correlate(dst, patch, mode="same") / np.maximum(np.sqrt(variance) * np.linalg.norm(patch), 1e-10)
    full = minimum_filter(valid.astype(np.uint8), size=patch.shape, mode="constant", cval=0).astype(bool)
    zz, yy = np.indices(scores.shape)
    full &= (np.hypot(yy-middle, zz-middle) < middle-half_patch) & (np.sqrt(variance/patch.size) > .0025)
    if region is not None:
        region_pixel = (region[1:]-source[1:]) / step + middle
        full &= np.hypot(yy-region_pixel[0], zz-region_pixel[1]) < half_patch
    scores[~full] = -np.inf
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    score = scores[row, col]
    if score < .60:
        return None
    alternate = scores[np.hypot(yy-col, zz-row) > half_patch]
    if len(alternate) and alternate.max() > score-.06:
        return None
    yz = source[1:] + (np.array([col, row]) - middle) * step
    target = np.r_[mid + side * depth[row, col], yz]
    index = int(np.argmin(np.linalg.norm((q-target) / span, axis=1)))
    if np.linalg.norm((q[index]-target)/span) > .025:
        return None
    return index, {"ear_patch_correlation": float(score), "precision": "auricular_attachment_region"}


def _sagittal_profile(q, faces, x, heights, front_limit, span):
    """Intersect original triangles with a sagittal plane, preserving gaps."""
    triangles = q[np.asarray(faces, dtype=int)]
    crossings = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = triangles[:, i], triangles[:, j]
        dx = b[:, 0] - a[:, 0]
        valid = (a[:, 0] - x) * (b[:, 0] - x) <= 0
        valid &= np.abs(dx) > 1e-10
        t = np.divide(x - a[:, 0], dx, out=np.zeros_like(dx), where=valid)
        p = a[valid] + t[valid, None] * (b[valid] - a[valid])
        crossings.append(p[:, 1:])
    points = np.vstack(crossings)
    points = points[(points[:, 0] > front_limit) &
                    (points[:, 1] > heights[0] - .02 * span[2]) &
                    (points[:, 1] < heights[-1] + .02 * span[2])]
    result = np.full(len(heights), np.nan)
    half_bin = max(.009 * span[2], .75 * (heights[1] - heights[0]))
    for k, height in enumerate(heights):
        sample = points[np.abs(points[:, 1] - height) <= half_bin, 0]
        if len(sample) >= 2:
            result[k] = float(np.quantile(sample, .90))
    return result


def _triangle_sellion(mesh, vertices, q, a, span, pose):
    """Independent nasal-root estimate from three actual sagittal sections."""
    faces = np.asarray(getattr(mesh, "faces", []))
    if faces.ndim != 2 or faces.shape[1:] != (3,) or len(faces) < 100:
        return None, "Nasal-root triangle sections are unavailable."
    nose = a["nose_tip"]
    eyes = (a["orbit_left"] + a["orbit_right"]) * .5
    rise = eyes[2] - nose[2]
    width = a["orbit_left"][0] - a["orbit_right"][0]
    mid = .5 * (nose[0] + eyes[0])
    zlo = nose[2] + .20 * rise
    zhi = eyes[2] + .12 * span[2]
    if "forehead" in a:
        zhi = min(zhi, a["forehead"][2] - .025 * span[2])
    if zhi <= zlo + .035 * span[2]:
        return None, "Nose and forehead do not bound a nasal-root section."
    heights = np.linspace(nose[2] - .055 * span[2], zhi + .17 * span[2], 125)
    planes = [mid, mid - .055 * width, mid + .055 * width]
    curves = [_sagittal_profile(q, faces, x, heights, eyes[1] - .28 * span[1], span)
              for x in planes]
    search = (heights >= zlo) & (heights <= zhi)
    if any(np.isfinite(curve[search]).mean() < .76 for curve in curves):
        return None, "Nasal-root sagittal sections lack paired surface coverage."
    filled = []
    for curve in curves:
        known = np.isfinite(curve)
        if known.sum() < 20:
            return None, "Nasal-root section is too sparse."
        filled.append(np.interp(heights, heights[known], curve[known]))
    central, left, right = filled
    options = []
    for k in np.flatnonzero(search):
        if any(np.isfinite(curve[max(0, k-2):k+3]).mean() < .8 for curve in curves):
            continue
        below = np.flatnonzero((heights > heights[k] - .22 * span[2]) &
                               (heights < heights[k] - .045 * span[2]))
        above = np.flatnonzero((heights > heights[k] + .035 * span[2]) &
                               (heights < heights[k] + .16 * span[2]))
        if min(len(below), len(above)) < 3:
            continue
        b = below[np.argmax(central[below])]
        f = above[np.argmax(central[above])]
        chord = central[b] + (central[f] - central[b]) * (heights[k] - heights[b]) / (heights[f] - heights[b])
        depth = chord - central[k]
        nasal = central[b] - central[k]
        forehead = central[f] - central[k]
        if depth < .010 * span[1] or nasal < .010 * span[1] or forehead < .004 * span[1]:
            continue
        # The recess must be shared by the two near-midline sections; a slit,
        # spike or cut edge on a single plane is not a nasal root.
        paired = []
        for curve in (left, right):
            chord_side = curve[b] + (curve[f] - curve[b]) * (heights[k] - heights[b]) / (heights[f] - heights[b])
            paired.append(chord_side - curve[k])
        if min(paired) < .004 * span[1]:
            continue
        if max(abs(left[k] - central[k]), abs(right[k] - central[k])) > .12 * span[1]:
            continue
        options.append((depth + .25 * min(paired), k, depth, min(paired)))
    if not options:
        return None, "No paired nasofrontal recess is present in the triangle sections."
    _, k, depth, paired = max(options)
    target_q = np.array([mid, central[k], heights[k]])
    target = target_q * pose.scale @ pose.axes.T + pose.origin
    candidate = snap_to_surface(mesh, target)
    if np.linalg.norm(candidate - target) > .025 * span[2] * pose.scale:
        return None, "Nasal-root section is not supported by a nearby triangle."
    return (candidate, {"root_chord_depth": float(depth / span[1]),
                        "paired_chord_depth": float(paired / span[1]),
                        "basis": "three_observed_sagittal_triangle_sections"}), None


def propose_missing(mesh, context, localized: Mapping[str, object] | None = None, *,
                    matched_ears=None, hidden_measured=None):
    """Return ``(points, metadata)`` for supported missing Se/TrL/TrR.

    ``context`` is a :class:`FaceContext` or an object exposing ``pose`` and
    ``anchors`` with observed nose, paired orbit, and optional forehead points.
    ``localized`` names are excluded. No position is emitted from a template or
    a mirrored ear alone: the proposed site must be present on the scan with
    local surface support. Optional matched_ears are the ipsilateral reference
    patches accepted by fit_regions after independent nasal registration.

    ``metadata['uncertainty_stl_units']`` gives conservative search-region
    radii, not calibrated statistical confidence intervals. Empty results and
    per-landmark abstention reasons are normal outcomes.
    """
    localized = {} if localized is None else dict(localized)
    hidden_measured = {} if hidden_measured is None else dict(hidden_measured)
    metadata = {"method": "registered_surface_proposal_v1", "classification": "estimated",
                "uncertainty_stl_units": {}, "evidence": {}, "abstentions": {}}
    points = {}
    try:
        pose = context.pose
        anchors = context.anchors
        vertices, q, a, _prior, low, span = _input(mesh, pose, anchors, None)
    except (AttributeError, TypeError, ValueError, GeometryError) as exc:
        metadata["abstentions"] = {name: str(exc) for name in NAMES if name not in localized}
        return points, metadata

    face_score = float(getattr(context, "score", 0.0))
    if not np.isfinite(face_score) or face_score <= 0:
        metadata["abstentions"] = {name: "Observed facial configuration is unverified."
                                    for name in NAMES if name not in localized}
        return points, metadata

    eyes = (a["orbit_left"] + a["orbit_right"]) * .5
    eye_width = a["orbit_left"][0] - a["orbit_right"][0]
    nose = a["nose_tip"]
    if (eye_width < .10 * span[0] or not .025 * span[2] < eyes[2] - nose[2] < .60 * span[2]):
        metadata["abstentions"] = {name: "Face anchors do not bound plausible anatomy."
                                    for name in NAMES if name not in localized}
        return points, metadata

    if "Se" not in localized:
        found, reason = _sellion(q, a, None, span)
        if found is None:
            triangle_result, triangle_reason = _triangle_sellion(mesh, vertices, q, a, span, pose)
            if triangle_result is None:
                metadata["abstentions"]["Se"] = triangle_reason or reason
            else:
                candidate, evidence = triangle_result
                if _boundary_near(mesh, candidate, .055 * span[2] * pose.scale):
                    metadata["abstentions"]["Se"] = "Nasal-root region intersects a scan crop boundary."
                else:
                    points["Se"] = candidate.copy()
                    metadata["uncertainty_stl_units"]["Se"] = float(.055 * span[2] * pose.scale)
                    metadata["evidence"]["Se"] = evidence
        else:
            index, _, evidence = found
            candidate = vertices[index]
            if _boundary_near(mesh, candidate, .055 * span[2] * pose.scale):
                metadata["abstentions"]["Se"] = "Nasal-root region intersects a scan crop boundary."
            else:
                points["Se"] = candidate.copy()
                metadata["uncertainty_stl_units"]["Se"] = float(.035 * span[2] * pose.scale)
                metadata["evidence"]["Se"] = {**evidence, "basis": "observed_nasofrontal_concavity"}

    # A verified sellion sets a broad vertical neighborhood.  When it is not
    # visible, the two observed orbits and nose still bound the auricular level.
    if "Se" in points:
        root_z = float((points["Se"] - pose.origin) @ pose.axes[:, 2] / pose.scale)
    elif "Se" in localized:
        root = np.asarray(localized["Se"], dtype=float)
        root_z = float((root - pose.origin) @ pose.axes[:, 2] / pose.scale) if root.shape == (3,) and np.isfinite(root).all() else eyes[2]
    else:
        root_z = float(eyes[2] + .045 * span[2])

    mid = float((low[0] + np.quantile(q[:, 0], .995)) * .5)
    for name, side in (("TrL", 1), ("TrR", -1)):
        if name in localized:
            continue
        strict_replacement = name in hidden_measured
        old_point = np.asarray(hidden_measured[name], dtype=float) if strict_replacement else None
        side_name = "left" if side == 1 else "right"
        if matched_ears and side_name in matched_ears:
            # The correspondence is measured on this ear, and estimates its
            # attachment even if the exact notch cannot be resolved.
            candidate = np.asarray(matched_ears[side_name])
            local = (candidate - pose.origin) @ pose.axes / pose.scale
            relief = ear_attachment_evidence(mesh, pose, anchors, candidate, side)
            has_ear_relief = (relief is not None and relief["coverage"] > .94 and
                              relief["inferior_ridge"] > 0 and
                              relief["conchal_hollow"] > .002 and
                              relief["superior_ridge"] > .002 and
                              relief.get("surface_offset", 0.) < .01)
            replacement_supported = (not strict_replacement or
                                     _supported_replacement(mesh, pose, anchors,
                                                            candidate, old_point, side))
            if (side * (local[0] - mid) > .25 * span[0] and local[1] < eyes[1] - .15 * span[1]
                    and has_ear_relief and replacement_supported
                    and _surface_support(q, local, span, side)
                    and not _boundary_near(mesh, candidate, .085 * span[2] * pose.scale)):
                points[name] = candidate.copy()
                metadata["uncertainty_stl_units"][name] = float(.085 * span[2] * pose.scale)
                metadata["evidence"][name] = {"basis": "ipsilateral_reference_ear_patch",
                                               "precision": "auricular_attachment_region"}
                continue
        opposite = "TrR" if side == 1 else "TrL"
        source_raw = localized.get(opposite, hidden_measured.get(opposite))
        if (source_raw is not None and not strict_replacement and matched_ears and
                side_name in matched_ears and
                ("right" if side == 1 else "left") in matched_ears):
            source_raw = np.asarray(source_raw, dtype=float)
            source_relief = ear_attachment_evidence(mesh, pose, anchors, source_raw, -side)
            if (source_relief is not None and source_relief["coverage"] > .96 and
                    source_relief["inferior_ridge"] > .004 and
                    source_relief["conchal_hollow"] > .003 and
                    source_relief["superior_ridge"] > .002):
                source = (source_raw - pose.origin) @ pose.axes / pose.scale
                candidate = _auricular_envelope_transfer(
                    mesh, q, low, span, mid, source, side,
                    a.get("ear_region_" + side_name), pose)
                if candidate is not None:
                    points[name] = candidate.copy()
                    metadata["uncertainty_stl_units"][name] = float(.10 * span[2] * pose.scale)
                    metadata["evidence"][name] = {
                        "basis": "bilateral_auricular_envelope",
                        "precision": "auricular_attachment_region"}
                    continue
        # A localized opposite ear may guide ranking, but cannot create a
        # candidate where ipsilateral auricular relief is absent.
        prior = None
        if opposite in localized:
            other = np.asarray(localized[opposite], dtype=float)
            if other.shape == (3,) and np.isfinite(other).all():
                prior = (other - pose.origin) @ pose.axes / pose.scale
                prior = prior.copy()
                prior[0] = 2 * mid - prior[0]
        bilateral_score = None
        if prior is not None:
            correspondence = _bilateral_guidance(q, (other - pose.origin) @ pose.axes / pose.scale,
                                                  side, span)
            if correspondence is not None:
                prior[1:] = correspondence[0]
                bilateral_score = correspondence[1]
        try:
            index, _, evidence = _tragion(q, side, mid, low, span, root_z, prior)
        except (GeometryError, ValueError) as exc:
            source = (other - pose.origin) @ pose.axes / pose.scale if prior is not None else None
            region = a.get("ear_region_left" if side == 1 else "ear_region_right")
            fit = _matched_ear_surface(mesh, q, span, mid, side, source, region) if source is not None else None
            if fit is None:
                metadata["abstentions"][name] = str(exc)
                continue
            index, evidence = fit
        transfer_used = "ear_patch_correlation" in evidence
        if transfer_used:
            bilateral_score = evidence["ear_patch_correlation"]
        elif bilateral_score is not None and bilateral_score >= .62:
            # The relief correlation aligns the observed opposite-ear patch.
            # Its centre follows the actual landmark rather than the outer
            # auricular maximum. The independently detected auricular region
            # must agree before accepting this finer surface point.
            offset = np.linalg.norm((prior[1:] - q[index, 1:]) / span[1:])
            if offset < .09:
                lateral = side * (q[:, 0] - mid)
                neighborhood = np.flatnonzero(
                    (lateral > .27 * span[0]) &
                    (np.abs(q[:, 1] - prior[1]) < .026 * span[1]) &
                    (np.abs(q[:, 2] - prior[2]) < .026 * span[2]))
                if len(neighborhood) >= 6:
                    distance = np.linalg.norm((q[neighborhood] - prior) /
                                              (span * np.array([.07, .018, .018])), axis=1)
                    refined = int(neighborhood[np.argmin(distance)])
                    if distance.min() < 1.8 and _surface_support(q, q[refined], span, side):
                        index = refined
                        transfer_used = True
        candidate = vertices[index]
        if strict_replacement and matched_ears and side_name in matched_ears:
            region = np.asarray(matched_ears[side_name])
            if (np.linalg.norm(candidate - region) > .13 * pose.scale or
                    not _supported_replacement(mesh, pose, anchors, candidate, old_point, side)):
                metadata["abstentions"][name] = "Matched ear lacks a supported superior tragal attachment."
                continue
        if _boundary_near(mesh, candidate, .085 * span[2] * pose.scale):
            metadata["abstentions"][name] = "Auricular region intersects a scan crop boundary."
            continue
        if not _surface_support(q, q[index], span, side):
            metadata["abstentions"][name] = "Auricular tissue around the attachment is incomplete."
            continue
        points[name] = candidate.copy()
        metadata["uncertainty_stl_units"][name] = float(.085 * span[2] * pose.scale)
        metadata["evidence"][name] = {**evidence,
                                       "basis": "observed_auricular_relief",
                                       "contralateral_guidance": bilateral_score is not None,
                                       "bilateral_relief_correlation": bilateral_score,
                                       "bilateral_transfer_used": transfer_used,
                                       "precision": "auricular_attachment_region"}
    return points, metadata
