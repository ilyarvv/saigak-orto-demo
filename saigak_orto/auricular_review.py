"""Visible regional ear proposals for the primary detector's uncertain points.

The coarse position bounds an ear patch. Coordinates are measured on original
triangles and remain estimates even when multiple projections agree.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, label, minimum_filter

from .context_targets import _triangle_envelope
from .surface_visibility import _outer_gap


_VIEW_ANGLES = (-30, -15, 0, 15, 30, 45)


def _pinna_extent(relief, support):
    """Bound the raised outer pinna independently of the coarse landmark."""
    components, count = label((relief > .026) & support)
    size = relief.shape[0]
    middle = (size - 1) / 2
    options = []
    for component in range(1, count + 1):
        rows, cols = np.where(components == component)
        if len(rows) < 60:
            continue
        bottom, top = np.quantile(rows, [.01, .99])
        back, front = np.quantile(cols, [.01, .99])
        width, height = front - back, top - bottom
        if (height < 21 or width < 8 or not .22 < width / height < 1.4 or
                min(bottom, back, size - 1 - top, size - 1 - front) < 3 or
                np.hypot(middle - cols.mean(), middle - rows.mean()) > 30):
            continue
        options.append((height * width, bottom, top, back, front))
    return max(options)[1:] if options else None


def _view_attachment(surface):
    observed = np.isfinite(surface)
    filled = np.where(observed, surface, 0.)

    def smooth(sigma):
        weight = gaussian_filter(observed.astype(float), sigma)
        return gaussian_filter(filled, sigma) / np.maximum(weight, 1e-8)

    height = smooth(1.2)
    relief = height - smooth(15.)
    support = minimum_filter(observed.astype(np.uint8), size=5).astype(bool)
    extent = _pinna_extent(relief, support)
    if extent is None:
        return None
    bottom, top, back, front = extent
    rows, cols = np.indices(surface.shape)
    z = (rows - bottom) / (top - bottom)
    y = (cols - back) / (front - back)

    # Locate the principal depression inside the middle of the pinna. Its
    # anterior-superior edge is distinct from a posterior wall or lobule.
    interior = (.28 < z) & (z < .75) & (.24 < y) & (y < 1.) & support
    if not interior.any():
        return None
    depth = np.min(relief[interior])
    components, count = label(interior & (relief < min(-.007, depth * .72)))
    floors = []
    for component in range(1, count + 1):
        br, bc = np.where(components == component)
        if len(br) >= 5:
            floors.append((-relief[br, bc].sum(), br.mean(), bc.mean()))
    if not floors:
        return None
    _, floor_row, floor_col = max(floors)
    candidates = ((.48 < y) & (y < 1.22) & (.43 < z) & (z < .75) &
                  (floor_row < rows) & (rows < floor_row + .31 * (top - bottom)) &
                  (floor_col < cols) & (cols < floor_col + .54 * (front - back)) & support)
    choices = []
    for r, c in np.argwhere(candidates):
        if min(r, c, len(rows) - r, len(cols) - c) < 14:
            continue
        if observed[r-6:r+7, c-8:c+8].mean() < .96:
            continue
        value = height[r, c]
        behind = value - np.quantile(height[r-4:r+2, c-8:c-2], .30)
        upper = np.quantile(height[r+2:r+8, c-3:c+3], .80) - value
        lower = np.quantile(height[r-7:r-2, c-3:c+3], .80) - value
        rise = relief[r, c] - depth
        if behind < .006 or rise < .014 or min(upper, lower) <= .001:
            continue
        score = min(behind, .045) + min(rise, .05) + .5 * (min(upper, .04) + min(lower, .04))
        choices.append((score, r, c))
    return max(choices) if choices else None


def _visible(triangles, point, direction):
    # An azimuth-only ray stays in one horizontal plane. Filter by the actual
    # z extent of all original triangles; nearby holes can expose distant folds.
    if direction[2] == 0:
        z = triangles[:, :, 2]
        triangles = triangles[(z.min(axis=1) <= point[2] + 1e-8) &
                              (z.max(axis=1) >= point[2] - 1e-8)]
    return _outer_gap(triangles, point, direction, .0005) == 0.


def reviewed_ear(mesh, pose, side, seed, region=None):
    """Return a measured regional estimate, or None for a persistently concealed seed.

    A visible previous estimate remains available for manual review when the
    receiving ear does not show stronger evidence for a replacement.
    """
    q = (mesh.vertices - pose.origin) @ pose.axes / pose.scale
    local_seed = (seed - pose.origin) @ pose.axes / pose.scale
    local_region = ((region - pose.origin) @ pose.axes / pose.scale
                    if region is not None else local_seed.copy())
    q[:, 0] *= side
    local_seed[0] *= side
    local_region[0] *= side
    faces = np.asarray(mesh.faces, dtype=int)
    triangles = q[faces]

    # Use original triangles for the z-buffer. Very large unsupported facets
    # may obscure a view but cannot establish fine tragal relief.
    local_faces = faces[(q[:, 0] > min(local_seed[0], local_region[0]) - .34)[faces].all(axis=1)]
    edges = q[local_faces] - np.roll(q[local_faces], 1, axis=1)
    local_faces = local_faces[(np.sum(edges**2, axis=2) < .14**2).all(axis=1)]
    size, middle, step = 111, 55, .010
    fits, directions = [], []
    for angle in _VIEW_ANGLES:
        theta = np.radians(angle)
        cosine, sine = np.cos(theta), np.sin(theta)
        rotation = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
        directions.append(rotation[:, 0])
        view = q @ rotation
        center = ((local_seed + local_region) @ rotation)[1:] * .5
        pixels = (view[:, 1:] - center) / step + middle
        surface = _triangle_envelope(np.column_stack((pixels, view[:, 0])), local_faces, size)
        feature = _view_attachment(surface)
        if feature is None:
            continue
        score, row, col = feature
        yz = center + (np.array([col, row]) - middle) * step
        point = np.r_[surface[row, col], yz] @ rotation.T
        fits.append((point, score, angle))

    seen = np.array([_visible(triangles, local_seed, d) for d in directions])
    options = []
    for point, score, angle in fits:
        visible = np.array([_visible(triangles, point, d) for d in directions])
        # A superior helix lip may also meet local contrast tests. Preserve
        # the previous visible estimate if the replacement disappears beneath
        # the helix in a previously usable lateral or anterior-oblique view.
        ordinary = [i for i, a in enumerate(_VIEW_ANGLES) if a in (0, 30)]
        if np.any(seen[ordinary] & ~visible[ordinary]) or visible.sum() < 2:
            continue
        agreeing = sum(np.linalg.norm(point - other) < .065 for other, _, _ in fits)
        if agreeing < 2 and (seen.any() or visible.sum() < 3):
            continue
        options.append((agreeing, int(visible.sum()), score, -abs(angle), point))
    if options:
        point = max(options, key=lambda item: item[:-1])[-1].copy()
        point[0] *= side
        return point * pose.scale @ pose.axes.T + pose.origin
    if seen.any():
        return seed
    # A true notch may be exposed only from a steep oblique direction. Keep
    # it as an uncertain region when such a view still sees the original point.
    for azimuth in (-65, -55, -45, -30, -15, 0, 15, 30, 45, 55, 65):
        for elevation in (0, -12, 12, -24, 24):
            a, e = np.radians([azimuth, elevation])
            direction = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            if _visible(triangles, local_seed, direction):
                return seed
    return None

