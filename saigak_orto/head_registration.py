"""Fit the CraniumPy face template from observed eyes and nose, then match local relief."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, rotate
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .atlas_pose import PoseCandidate
from .reference_head import matching as ref
from .reference_head.surface import Surface, read_template


def relief_surface_point(surface, frame, target, name, tolerance):
    """Intersect the relief-map ray with the visible original triangle.

    The in-plane coordinates already came from the notch search. Snapping
    in 3D to the nearest vertex can move them sideways or onto an inner fold.
    """
    basis = ref._AXES[name] @ frame.rotation.T
    local = (surface.vertices - target) @ basis.T
    triangles = local[surface.faces]
    uv = triangles[:, :, :2]
    keep = (uv.min(axis=1) <= 1e-9).all(axis=1) & (uv.max(axis=1) >= -1e-9).all(axis=1)
    a, b, c = triangles[keep].transpose(1, 0, 2)
    u, v = b - a, c - a
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    valid = np.abs(det) > 1e-12
    a, u, v, det = a[valid], u[valid], v[valid], det[valid]
    t = (a[:, 1]*v[:, 0] - a[:, 0]*v[:, 1]) / det
    s = (a[:, 0]*u[:, 1] - a[:, 1]*u[:, 0]) / det
    inside = (t >= -1e-9) & (s >= -1e-9) & (t+s <= 1+1e-9)
    if not inside.any():
        return None
    front = np.max((a[:, 2] + t*u[:, 2] + s*v[:, 2])[inside])
    if abs(front) > tolerance:
        return None
    return target + front * basis[2]


def superior_attachment(surface, frame, cloud, match, name):
    """Anterior lip of the indentation above the tragus, on a matched auricle."""
    center = frame.to_head(match)
    axes = ref._AXES[name]
    patch = ref.relief_map(cloud, center, axes)
    mid = ref.RELIEF_HALF
    win = patch[mid-13:mid+14, mid-16:mid+13]
    valid = np.isfinite(win)
    if valid.mean() < .92:
        return None
    depth = gaussian_filter(np.where(valid, win, 0), 1) / np.maximum(gaussian_filter(valid.astype(float), 1), 1e-8)
    candidates = []
    for z in range(-3, 6):
        row = z + 13
        profile = depth[row]
        bottom = int(np.argmin(profile[2:16]) + 2)
        ridge = int(np.argmax(profile[bottom+2:24]) + bottom + 2)
        contrast = profile[ridge] - profile[bottom]
        # Verify a conchal depression bounded vertically by observed auricular tissue.
        if (contrast < 1.4 or ridge-bottom < 3 or not valid[row, bottom:ridge+1].all()
                or depth[row-8:row-4, bottom].max() - profile[bottom] < .65
                or depth[row+4:row+9, bottom].max() - profile[bottom] < .65):
            continue
        edge = int(np.flatnonzero(profile[bottom:ridge+1] >= profile[bottom] + .84 * contrast)[0] + bottom)
        ap = edge - 16
        if abs(ap) > 6:
            continue
        # The small superior attachment is near the annotated patch center.
        score = min(contrast, 5) - .16 * abs(z - 1) - .18 * abs(ap)
        candidates.append((score, z, ap, depth[row, edge]))
    if not candidates:
        return None
    _, z, ap, lateral = max(candidates)
    local = center + np.array([z, ap, lateral]) @ axes
    target = local @ frame.rotation.T + frame.translation
    return relief_surface_point(surface, frame, target, name, tolerance=4.)


def bilateral_relief_notch(surface, frame, cloud, source_notch, target_match,
                           source_name, target_name, boundary_indices=None):
    """Transfer a resolved notch through matching *observed* auricular relief.

    This is a second, independent fine matcher for an ear whose region matched
    but whose superior attachment failed the single-section test. The patch is
    oriented in anterior/superior coordinates and high-pass filtered, allowing
    an oblique notch line. Both ears must contain a detailed, supported patch;
    mirror symmetry alone can never supply a point.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    source_center = frame.to_head(source_notch)
    target_center = frame.to_head(target_match)
    src = ref.relief_map(cloud, source_center, ref._AXES[source_name])
    dst = ref.relief_map(cloud, target_center, ref._AXES[target_name])
    mid = ref.RELIEF_HALF
    half = 10
    source_patch = src[mid-half:mid+half+1, mid-half:mid+half+1]
    if np.isfinite(source_patch).mean() < .98:
        return None

    def detail(image):
        known = np.isfinite(image)
        weight = gaussian_filter(known.astype(float), 1.0)
        fine = gaussian_filter(np.where(known, image, 0), 1.0) / np.maximum(weight, 1e-8)
        broad_weight = gaussian_filter(known.astype(float), 5.0)
        broad = gaussian_filter(np.where(known, image, 0), 5.0) / np.maximum(broad_weight, 1e-8)
        return fine - broad, weight > .90

    source_detail, source_valid = detail(src)
    target_detail, target_valid = detail(dst)
    template = source_detail[mid-half:mid+half+1, mid-half:mid+half+1]
    if source_valid[mid-half:mid+half+1, mid-half:mid+half+1].mean() < .98:
        return None
    template = template - template.mean()
    source_energy = float(np.linalg.norm(template))
    if source_energy / np.sqrt(template.size) < .38:
        return None
    # Search a larger 2D neighborhood than the first detector.  The patch
    # shape, rather than a horizontal sample row, determines the alignment.
    search = 18
    area = target_detail[mid-search-half:mid+search+half+1,
                         mid-search-half:mid+search+half+1]
    support = target_valid[mid-search-half:mid+search+half+1,
                           mid-search-half:mid+search+half+1]
    windows = sliding_window_view(area, template.shape)
    masks = sliding_window_view(support, template.shape)
    valid = masks.mean(axis=(-2, -1)) > .98
    centered = windows - windows.mean(axis=(-2, -1), keepdims=True)
    energy = np.linalg.norm(centered, axis=(-2, -1))
    ii, jj = np.indices(energy.shape)
    best = None
    for angle in (-25, -12, 0, 12, 25):
        pattern = template if angle == 0 else rotate(template, angle, reshape=False, order=1)
        pattern -= pattern.mean()
        norm = float(np.linalg.norm(pattern))
        if norm < .8 * source_energy:
            continue
        correlation = np.sum(centered * pattern, axis=(-2, -1)) / np.maximum(energy * norm, 1e-8)
        correlation[(~valid) | (energy < .55 * norm)] = -np.inf
        rank = correlation - .003 * np.hypot(ii - search, jj - search) - .001 * abs(angle)
        i, j = np.unravel_index(np.argmax(rank), rank.shape)
        if best is None or rank[i, j] > best[0]:
            best = (rank[i, j], float(correlation[i, j]), i, j)
    if best is None or not np.isfinite(best[0]):
        return None
    _, score, i, j = best
    if score < .72:
        return None
    # An ipsilateral notch must remain between the anterior tragal/superior
    # ridges and the posterior-inferior conchal hollow.  These are 2D oblique
    # neighborhoods. Shape correspondence supplies only a search centre.
    # A few millimetres of anatomical asymmetry can displace the actual notch.
    row, col = mid + i - search, mid + j - search
    matches = []
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            distance2 = dr * dr + dc * dc
            if distance2 > 9:
                continue
            r, c = row + dr, col + dc
            notch = dst[r-1:r+2, c-1:c+2]
            concha = dst[r-7:r-2, c-11:c-3]
            # Rows are head Y (superior), columns head Z (anterior).
            inferior = dst[r-9:r-2, c-3:c+5]
            superior = dst[r+3:r+9, c-3:c+5]
            if any(np.isfinite(region).mean() < .90 for region in (notch, concha, inferior, superior)):
                continue
            h = float(np.median(notch))
            hollow = h - np.quantile(concha[np.isfinite(concha)], .20)
            rise = min(np.nanquantile(inferior, .75), np.nanquantile(superior, .75)) - h
            if hollow >= 1.2 and rise >= .70:
                matches.append((distance2, -min(hollow, rise), r, c))
    if not matches:
        return None
    _, _, r, c = min(matches)
    u, w, height = r - mid, c - mid, dst[r, c]
    local = target_center + np.array([u, w, height]) @ ref._AXES[target_name]
    target = local @ frame.rotation.T + frame.translation
    result = relief_surface_point(surface, frame, target, target_name, tolerance=3.)
    if result is None:
        return None
    if boundary_indices is not None and len(boundary_indices):
        if cKDTree(surface.vertices[np.asarray(boundary_indices, dtype=int)]).query(result)[0] < 8.0:
            return None
    return result


@lru_cache(maxsize=1)
def reference():
    surface = read_template(ref.TEMPLATES_DIR / ref.POSE_TEMPLATE)
    points, normals = ref.sample_surface(surface, 9000, seed=1)
    x, y, z = points.T
    regions = ((z > 12) & (y > -65) & (y < 48)) | ((abs(x) > 50) & (abs(y) < 38) & (abs(z + 28) < 32))
    rms = np.linalg.norm(points - points.mean(axis=0), axis=1)
    return points[regions], normals[regions], np.sqrt(np.mean(rms ** 2))


def facial_pose(context):
    """Recover roll from both eyes and pitch from a second level of the face."""
    pose, anchors = context.pose, context.anchors
    eye_line = anchors["orbit_left"] - anchors["orbit_right"]
    left = eye_line / np.linalg.norm(eye_line)
    if "mouth_left" in anchors:
        up = (anchors["orbit_left"] + anchors["orbit_right"] - anchors["mouth_left"] - anchors["mouth_right"]) * .5
        pitch = -.07
    else:
        up = anchors["forehead"] - anchors["nose_tip"]
        pitch = .25
    up = up - left * (left @ up)
    if np.linalg.norm(up) < .08 * pose.scale:
        return pose
    up /= np.linalg.norm(up)
    front = np.cross(left, up)
    up = up * np.cos(pitch) + front * np.sin(pitch)
    front = np.cross(left, up)
    if front @ pose.axes[:, 1] < .45:
        return pose
    return PoseCandidate(pose.origin, pose.scale, np.column_stack((left, front, up)), pose.prior, pose.strong)


def fit_regions(mesh, context):
    """Independent face/ear registration. Return only region matches on observed anatomy."""
    source, normals, radius = reference()
    pose = facial_pose(context)
    factor = radius / pose.scale
    surface = Surface((mesh.vertices - pose.origin) * factor, mesh.faces)
    observed, scan_normals = ref.sample_scan_surface(surface, 22000, for_registration=True)
    tree = cKDTree(observed)
    known = {"nose_tip": [0, -27, 64], "orbit_left": [24, 0, 44], "orbit_right": [-24, 0, 44],
             "mouth_left": [17, -46, 41], "mouth_right": [-17, -46, 41]}
    keys = [k for k in known if k in context.anchors]
    anchors = (np.array([context.anchors[k] for k in keys]) - pose.origin) * factor
    landmarks = np.array([known[k] for k in keys])
    left = anchors[1] - anchors[2]
    left /= np.linalg.norm(left)
    front = pose.axes[:, 1] - left * (pose.axes[:, 1] @ left)
    if np.linalg.norm(front) < .5:
        return pose, {}, {}
    front /= np.linalg.norm(front)
    basis = np.column_stack((left, np.cross(front, left), front))
    # Several small pitch variations around the observed eye line; every seed faces the detected nose.
    anchor_rotation, _, right = np.linalg.svd((anchors - anchors.mean(0)).T @ (landmarks - landmarks.mean(0)))
    anchor_rotation[:, -1] *= np.sign(np.linalg.det(anchor_rotation @ right))
    anchor_basis = anchor_rotation @ right
    pitches = Rotation.from_euler("x", np.array([[-22], [0], [22]]), degrees=True).as_matrix()
    rotations = np.concatenate((basis @ pitches, anchor_basis @ pitches))
    size = np.clip(np.linalg.norm(anchors[1] - anchors[2]) / 48, .72, 1.25)
    scales = np.full(len(rotations), size)
    offsets = anchors.mean(axis=0) - size * (rotations @ landmarks.mean(axis=0))
    rotations, scales, offsets = ref._icp(rotations, scales, offsets, source, tree, 25,
                                          trim=.88, free_scale=True, scale_range=(.65, 1.35))
    fit = ref._fit_score(rotations, scales, offsets, source, normals, tree, scan_normals)
    transformed = scales[:, None, None] * (landmarks @ rotations.transpose(0, 2, 1)) + offsets[:, None]
    discrepancy = np.linalg.norm(transformed - anchors, axis=2)
    rank = fit - .010 * discrepancy.mean(axis=1)
    i = int(np.argmax(rank))
    if fit[i] < .35 or discrepancy[i].mean() > 16 or discrepancy[i, 0] > 22 or (rotations[i][:, 2] @ front) < .62:
        return pose, {}, {}
    frame = ref.HeadPose(rotations[i], scales[i], offsets[i], fit[i], 0.)
    patches = ref.load_patches()
    guesses = {"subnasale": patches["subnasale"], "left_tragus": [61., .138, -28.635],
               "right_tragus": [-61., .138, -28.635]}
    guesses = {k: np.asarray(point) * frame.scale for k, point in guesses.items()}
    cloud = ref._dense_points(surface)
    hits, scores, flags = ref._refine(frame, guesses, cloud, cKDTree(surface.vertices), patches)
    # Use independently observed nasal relief to validate the registration before transferring ear regions.
    sub = hits["subnasale"]
    nose_delta = (anchors[0] - sub) @ frame.rotation
    if "subnasale" in flags or abs(nose_delta[0]) > 12 or not 0 < nose_delta[1] < 32:
        return pose, {}, {}
    regions = {k: hits[key] / factor + pose.origin for k, key in
               (("left", "left_tragus"), ("right", "right_tragus")) if key not in flags}
    local_cloud = frame.to_head(cloud)
    direct_notches = {}
    for side in ("left", "right"):
        if side in regions:
            name = side + "_tragus"
            notch = superior_attachment(surface, frame, local_cloud, hits[name], name)
            if notch is not None:
                direct_notches[side] = notch
                regions[side + "_notch"] = notch / factor + pose.origin
    for side, opposite in (("left", "right"), ("right", "left")):
        if side in regions and side not in direct_notches and opposite in direct_notches:
            notch = bilateral_relief_notch(
                surface, frame, local_cloud, direct_notches[opposite], hits[side + "_tragus"],
                opposite + "_tragus", side + "_tragus", mesh.boundary_indices)
            if notch is not None:
                regions[side + "_relief_notch"] = notch / factor + pose.origin
    new_pose = PoseCandidate(pose.origin, pose.scale, frame.rotation[:, [0, 2, 1]], pose.prior, pose.strong)
    return new_pose, regions, scores
