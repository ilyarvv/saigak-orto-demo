"""Local surface support for the final, automatic upper tragal attachment."""
from dataclasses import replace

import numpy as np

from .context_targets import _triangle_envelope
from .auricular_attachment import competing_fold_offsets
from .geometry import LANDMARKS


def _observed_attachment(mesh, relative, side):
    """Test the measured outer surface at a fixed coordinate in head-width units."""
    # Only ipsilateral tissue can corroborate the landmark. Limit the in-plane
    # neighbourhood before rasterising, retaining overlying folds for visibility.
    near = ((np.max(np.abs(relative[:, 1:]), axis=1) < .10) &
            (side * relative[:, 0] > -.10))
    faces = mesh.faces[near[mesh.faces].all(axis=1)]
    corners = relative[faces]
    edges = corners - np.roll(corners, 1, axis=1)
    faces = faces[(np.sum(edges * edges, axis=2) < .055**2).all(axis=1)]
    if not len(faces):
        return False
    # This small lattice is centred on the candidate, regardless of the grid
    # used by a detector. Uncovered cells stay empty; no smoothing fills holes.
    center, step = 8, .004
    projected = np.column_stack((relative[:, 1:] / step + center, side * relative[:, 0]))
    depth = _triangle_envelope(projected, faces, 2 * center + 1)
    depth[~np.isfinite(depth)] = np.nan
    surface = depth[center, center]
    if not np.isfinite(surface) or abs(surface) > .01:
        return False
    notch = depth[7:10, 7:10]
    lower = depth[1:6, 6:11]
    upper = depth[11:16, 6:11]
    concha = depth[6:11, 0:6]
    if not np.isfinite(notch).all() or any(
            np.isfinite(region).mean() < .96 for region in (lower, upper, concha)):
        return False
    # Distinguish a crease at the coordinate from a smooth cheek next to an ear.
    # Remove the local tangent plane, since an inclined plane also has a large
    # range of lateral depths across an otherwise featureless patch.
    z, y = np.mgrid[-3:4, -3:4]
    disk = y*y + z*z <= 9
    patch = depth[5:12, 5:12][disk]
    if not np.isfinite(patch).all():
        return False
    basis = np.column_stack((y[disk], z[disk], np.ones(len(patch))))
    slope = np.linalg.lstsq(basis, patch, rcond=None)[0]
    residual = np.sqrt(np.mean((patch - basis @ slope)**2))
    h = float(np.median(notch))
    # A folded attachment may run obliquely out of one vertical window.
    # One adjacent ridge and the posterior hollow must still be observed.
    ridge = max(np.nanquantile(lower, .75), np.nanquantile(upper, .75))
    return bool(residual > .0008 and ridge - h > .003 and
                h - np.nanquantile(concha, .25) > .003)


def review_ear_support(mesh, suggestion, *, pose_scale=None):
    """Keep coordinates, flag only previously unflagged ears with weak support."""
    check = [(key, side) for key, side in (("TrL", 1), ("TrR", -1))
             if key in suggestion.points and key not in suggestion.estimated]
    if not check:
        return suggestion
    frame = suggestion.orientation
    axes = np.column_stack([frame[key] for key in ("left", "anterior", "superior")])
    local = (mesh.vertices - np.asarray(frame["origin"])) @ axes
    width = np.ptp(local[:, 0])
    if pose_scale is None:
        # Legacy PCA poses use the RMS vertex radius around the reported origin.
        pose_scale = float(np.sqrt(np.einsum("ij,ij->", local, local) / len(local)))
    weak, competing = [], []
    for key, side in check:
        point = (suggestion.points[key] - np.asarray(frame["origin"])) @ axes
        relative = local - point
        if width <= 0 or not _observed_attachment(mesh, relative / width, side):
            weak.append(key)
            continue
        offsets = competing_fold_offsets(relative / pose_scale, mesh.faces, side)
        if offsets and all(_observed_attachment(mesh, (relative - offset * pose_scale) / width, side)
                           for offset in offsets):
            competing.append(key)
    if not weak and not competing:
        return suggestion
    estimated = tuple(key for key in LANDMARKS if key in suggestion.estimated or key in weak or key in competing)
    reason = suggestion.reason
    if weak:
        reason += " Рельеф у " + ", ".join(weak) + " не подтверждает верхний край козелка. Уточните вручную."
    if competing:
        reason += (" У " + ", ".join(competing) + " видны две раздельные складки. "
                   "Уточните верхний край козелка вручную.")
    return replace(suggestion, estimated=estimated, reason=reason)
