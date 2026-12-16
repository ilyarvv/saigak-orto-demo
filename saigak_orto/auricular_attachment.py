"""Inspect the upper anterior conchal wall on the measured lateral ear surface."""
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage

from .context_targets import _triangle_envelope
from .reference_head.matching import load_patches


_GRID = 101
_STEP = .009  # Cell spacing in units of pose.scale.


@lru_cache(maxsize=1)
def _ear_templates():
    """The bundled public relief patch supplies only a broad auricular region."""
    patch = load_patches()["ear_coarse"]
    return tuple(
        cv2.resize(ndimage.rotate(patch, angle, reshape=False, order=1, mode="nearest"),
                   (size, size))
        for size in (43, 53, 63) for angle in (-20, 0, 20)
    )


def _coarse_bowl(detail, valid, rows, cols):
    mid = _GRID // 2
    distance = np.hypot(rows - mid, cols - mid)
    ranked = []
    image = np.asarray(detail, dtype=np.float32)
    for template in _ear_templates():
        size = len(template)
        correlation = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        correlation = np.pad(correlation, size // 2, constant_values=-2.)
        # Filling holes supports filtering at their edges. Do not match a
        # broad template predominantly to unobserved data.
        covered = ndimage.uniform_filter(valid.astype(float), size) > .80
        rank = np.where((distance < 22) & valid & covered,
                        correlation - .002 * distance, -2.)
        row, col = np.unravel_index(rank.argmax(), rank.shape)
        ranked.append((rank[row, col], correlation[row, col], row, col, size))
    rank, correlation, row, col, size = max(ranked)
    return (row, col, size) if rank > 0 and correlation >= .45 else None


def _concha_wall(relief, valid, rows, cols, coarse):
    """Trace the upper anterior limit of a contiguous posterior depression."""
    row, col, width = coarse
    broad = ndimage.gaussian_filter(relief, 1.6)
    posterior = np.hypot((rows - row) / (.18 * width),
                         (cols - col + .11 * width) / (.13 * width)) < 1
    if not (posterior & valid).any():
        return None
    low = np.unravel_index(np.argmin(np.where(posterior & valid, broad, np.inf)), broad.shape)
    if broad[low] >= -.013:
        return None
    region = np.hypot((rows - row) / (.34 * width),
                      (cols - col + .07 * width) / (.25 * width)) < 1
    labels, _ = ndimage.label(region & valid & (broad < .27 * broad[low]))
    if labels[low] == 0:
        return None
    rr, cc = np.where(labels == labels[low])
    if len(rr) < 24 or np.ptp(rr) < 5 or np.ptp(cc) < 4:
        return None
    upper = int(np.rint(np.quantile(rr, .77)))
    front = np.quantile(cc[np.abs(rr - upper) <= 2], .92)
    return upper, int(np.rint(front + 2))


def _relief_extreme(image, rows, cols, maximum=True):
    """Look for a ridge or depression across a strip on the side-view grid."""
    height, width = image.shape
    # Callers use only interior cells. The padded edge makes slice dimensions
    # uniform even when offsets point outside the lattice.
    pad = max(max(abs(i) for i in rows), max(abs(i) for i in cols))
    data = np.pad(image, pad, mode="edge")
    samples = [data[pad + r:pad + r + height, pad + c:pad + c + width]
               for r in rows for c in cols]
    return np.maximum.reduce(samples) if maximum else np.minimum.reduce(samples)


def _fold_cell(depth):
    valid = np.isfinite(depth)
    if not valid.any():
        return None
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    smooth = ndimage.gaussian_filter(depth[tuple(nearest)], 1.1)
    rows, cols = np.indices(depth.shape)
    coarse = _coarse_bowl(smooth - ndimage.gaussian_filter(smooth, 6), valid, rows, cols)
    if coarse is None:
        return None
    relief = smooth - ndimage.gaussian_filter(smooth, 10)
    wall = _concha_wall(relief, valid, rows, cols, coarse)
    if wall is None:
        return None
    below = _relief_extreme(relief, (-3, -5, -7), (-1, 1)) - relief
    above = _relief_extreme(relief, (3, 5, 7), (-2, 0, 2)) - relief
    hollow = relief - _relief_extreme(relief, (-2, 0, 2), (-4, -7, -10), maximum=False)
    rim = _relief_extreme(relief, (0, 4), (-12, -18)) - relief + hollow
    covered = valid & (ndimage.uniform_filter(valid.astype(float), 11) > .95)
    mid = _GRID // 2
    complete = (covered & (below > .015) & (above > .010) &
                (hollow > .014) & (rim > .035))
    if (complete[mid, mid] and abs(depth[mid, mid]) < .018 and
            np.hypot(mid - wall[0], mid - wall[1]) < 13):
        return mid, mid
    # A wall may be oblique, fragmented or almost flat. Each fine candidate
    # must have a conchal depression and an outer rim on its posterior side.
    strength = (.40 * np.minimum(below, .05) + .35 * np.minimum(hollow, .065) +
                .25 * np.minimum(above, .045) + .15 * np.minimum(rim, .06))
    r, c, width = coarse
    template_edge = (r + round(.10 * width), c + round(.09 * width))
    for anchor, radius, penalty in ((wall, 5.5, .0028), (template_edge, 8., .002)):
        distance = np.hypot(rows - anchor[0], cols - anchor[1])
        allowed = (covered & (distance <= radius) & (hollow > .006) &
                   (rim > .025) & (below > .002) & (above > .002))
        if allowed.any():
            score = np.where(allowed, strength - penalty * distance, -np.inf)
            row, col = np.unravel_index(score.argmax(), score.shape)
            # From a visible upper anterior shoulder, stepping down and back
            # can enter the cavity while increasing all local depth contrasts.
            # Preserve that shoulder when a posterior wall and both adjacent
            # ridges are already visible at the seed.
            if (row <= mid and col < mid and covered[mid, mid] and
                    abs(depth[mid, mid]) < .018 and hollow[mid, mid] > .012 and
                    min(below[mid, mid], above[mid, mid]) > .004 and rim[mid, mid] > .035):
                return mid, mid
            return row, col
    return None


def _attachment_depth(q, faces, side):
    """Measured ipsilateral triangles on the head-radius-normalized lattice."""
    mid = _GRID // 2
    local = (np.all(np.abs(q[:, 1:]) < _STEP * (mid + 5), axis=1) &
             (side * q[:, 0] > -.25))
    faces = faces[local[faces].all(axis=1)]
    if not len(faces):
        return None
    # Long bridging facets cannot resolve a small tragal ridge.
    corners = q[faces]
    edges = corners - np.roll(corners, 1, axis=1)
    faces = faces[(np.sum(edges * edges, axis=2) < .15**2).all(axis=1)]
    if not len(faces):
        return None
    projected = np.column_stack((mid + q[:, 1] / _STEP, mid + q[:, 2] / _STEP,
                                 side * q[:, 0]))
    return _triangle_envelope(projected, faces, _GRID)


def refine_auricular_attachment(mesh, pose, point, side):
    """Return an alternative triangle intersection, or None to retain the seed.

    Both ears share the same anterior/superior grid. The initial point comes
    from the face-registered localizer. A replacement is an estimate requiring
    review because the two physical landmark localizations disagree.
    """
    if side not in (-1, 1):
        raise ValueError("Ear side must be -1 or 1.")
    point = np.asarray(point, dtype=float)
    mid = _GRID // 2
    q = (mesh.vertices - point) @ pose.axes / pose.scale
    depth = _attachment_depth(q, mesh.faces, side)
    if depth is None:
        return None
    cell = _fold_cell(depth)
    if cell is None or cell == (mid, mid):
        return None
    row, col = cell
    displacement = np.array([side * depth[cell], (col - mid) * _STEP, (row - mid) * _STEP])
    magnitude = np.linalg.norm(displacement)
    # Nearby solutions agree to within the relief resolution. Avoid perturbing
    # a stable point or transferring it to a distant anatomical structure.
    if not .030 < magnitude <= .22:
        return None
    return point + pose.scale * (displacement @ pose.axes.T)


def _upper_transverse_fold(filled, valid, rows, cols, sigma, shoulder):
    """Peak with raised shoulders along a continuous transverse line above the concha."""
    smooth = ndimage.gaussian_filter(filled, sigma)
    coarse = _coarse_bowl(smooth - ndimage.gaussian_filter(smooth, 6), valid, rows, cols)
    if coarse is None:
        return None
    relief = smooth - ndimage.gaussian_filter(smooth, 10)
    wall = _concha_wall(relief, valid, rows, cols, coarse)
    if wall is None:
        return None
    _, col, width = coarse
    hollow = relief - _relief_extreme(relief, (-2, 0, 2), (-7, -10), maximum=False)
    near = np.hypot((rows - wall[0]) / (.24 * width), (cols - wall[1]) / (.18 * width)) <= 1
    covered = valid & (ndimage.uniform_filter(valid.astype(float), 11) > .97)
    r, c = np.nonzero(near & covered & (rows >= wall[0]) & (cols >= col - .08 * width) & (hollow > .005))
    if not len(r):
        return None

    def sample(dr, dc):
        return ndimage.map_coordinates(smooth, (r + dr, c + dc), order=1, mode="nearest")

    best = np.full(len(r), -np.inf)
    for angle in np.deg2rad([-30., 0., 30.]):
        along_r, along_c = np.sin(angle), np.cos(angle)
        line = np.full(len(r), np.inf)
        for t in (-2, 0, 2):
            dr, dc = t * along_r, t * along_c
            h = sample(dr, dc)
            upper = sample(dr + shoulder * along_c, dc - shoulder * along_r)
            lower = sample(dr - shoulder * along_c, dc + shoulder * along_r)
            line = np.minimum(line, np.minimum(upper, lower) - h)
        best = np.maximum(best, line)
    i = np.argmax(best)
    return (r[i], c[i]) if best[i] > .004 else None


def competing_fold_offsets(q, faces, side):
    """Two surface offsets for one distinct superior fold, in head-radius units."""
    depth = _attachment_depth(q, faces, side)
    if depth is None:
        return ()
    valid = np.isfinite(depth)
    if not valid.any():
        return ()
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = depth[tuple(nearest)]
    rows, cols = np.indices(depth.shape)
    mid = _GRID // 2
    offsets = []
    for sigma, shoulder in ((1., 3), (1.5, 5)):
        cell = _upper_transverse_fold(filled, valid, rows, cols, sigma, shoulder)
        # Separation must exceed the wider of the two shoulder spans. Otherwise
        # a single broad crease may explain both the candidate and the upper peak.
        if cell is None or cell[0] - mid <= 5:
            return ()
        r, c = cell
        offset = np.array([side * depth[cell], (c - mid) * _STEP, (r - mid) * _STEP])
        if np.linalg.norm(offset) > .22:
            return ()
        offsets.append(offset)
    # The two peaks must lie within one narrow shoulder of each other in 3D.
    return offsets if np.linalg.norm(offsets[0] - offsets[1]) <= 3 * _STEP else ()
