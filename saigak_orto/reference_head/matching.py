# Adapted from Tareq Abdel-Alim, CraniumPy. Apache-2.0; see LICENSE.txt and NOTICE.md.
"""Adapted trimmed ICP and learned relief-patch matching from CraniumPy.

The application initializes registration from observed facial anchors and uses the
returned matching positions to inspect the nose and auricular regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pathlib import Path
from scipy.signal import correlate
from scipy import ndimage
from scipy.spatial import cKDTree

TEMPLATES_DIR = Path(__file__).parent

POSE_TEMPLATE = "template_xy.ply"
PATCHES_FILE = "landmark_patches.npz"

RELIEF_HALF = 50  # relief maps cover +-50 mm around the first guess
HIGHPASS_SIGMA = 10.0  # mm - removes the overall head curvature
COARSE_HALF, COARSE_SEARCH = 25, 24
FINE_HALF = {"ear": 7, "nose": 10}
FINE_SEARCH = 6
DISTANCE_PRIOR = 0.005  # score penalty per mm away from the expected spot

# below these the match is flagged for a manual check
MIN_SCORE = {"ear": 0.6, "nose": 0.6}
MAX_TRAGUS_ASYMMETRY = 5.0  # mm

# relief map axes per landmark, rows: in-plane u, in-plane w, height. the
# ears are looked at from the side. the subnasale is looked at from below
# the nose at 45 degrees: straight from the front the nose tip overhangs
# it, and the surface found along the line of sight is the columella a
# few mm in front of the actual point.
_S = 0.5**0.5
_AXES = {
    "left_tragus": np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    "right_tragus": np.array([[0.0, 1, 0], [0, 0, 1], [-1, 0, 0]]),
    "subnasale": np.array([[1.0, 0, 0], [0, _S, _S], [0, -_S, _S]]),
}


def sample_surface(mesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """n area-weighted points on the surface plus their face normals. not
    trimesh.sample - this one is seeded and skips degenerate faces."""
    tri = np.asarray(mesh.triangles)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    keep = area > 0
    tri, cross, area = tri[keep], cross[keep], area[keep]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(tri), n, p=area / area.sum())
    u, v = rng.random((2, n))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    points = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return points, cross[idx] / area[idx][:, None]


@lru_cache(maxsize=32)
def _subtriangle_centers(divisions):
    """Barycentrics of every subtriangle centroid (symmetric in all corners)."""
    i, j = np.indices((divisions, divisions))
    up = np.column_stack((i[i+j < divisions], j[i+j < divisions])) + 1/3
    down = np.column_stack((i[i+j < divisions-1], j[i+j < divisions-1])) + 2/3
    uv = np.concatenate((up, down)) / divisions
    return np.column_stack((1 - uv.sum(axis=1), uv))


def sample_scan_surface(surface, n, *, for_registration):
    """Sample measured triangles independently of STL record or corner order."""
    triangles = surface.triangles
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    good = areas > 0
    triangles, cross, areas = triangles[good], cross[good], areas[good]
    area_per_point = .5 * areas.sum() / n
    divisions = np.clip(np.ceil(np.sqrt(.5 * areas / area_per_point)), 1, 32).astype(int)
    triangle_normals = cross / areas[:, None]
    samples, normals = [], []
    for count in np.unique(divisions):
        indices = np.flatnonzero(divisions == count)
        weights = _subtriangle_centers(int(count))
        samples.append((weights @ triangles[indices]).reshape(-1, 3))
        if for_registration:
            normals.append(np.repeat(triangle_normals[indices], len(weights), axis=0))
    points = np.concatenate(samples)
    if not for_registration:
        return points, None
    # A dense part of a scan should not dominate ICP just because it is
    # finely triangulated. Select one actual sample near each voxel centre.
    spacing = np.sqrt(area_per_point)
    cells = np.floor(points / spacing).astype(np.int64)
    distance = np.sum((points / spacing - cells - .5)**2, axis=1)
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0], distance,
                        cells[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    first = np.r_[True, np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)]
    chosen = order[first]
    return points[chosen], np.concatenate(normals)[chosen]


def _batched_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """umeyama for a batch of matched point sets, (B, m, 3) each.
    returns rotation (B,3,3), scale (B,), translation (B,3)."""
    a, b = src.mean(axis=1), dst.mean(axis=1)
    x, y = src - a[:, None], dst - b[:, None]
    u, s, vt = np.linalg.svd(np.einsum("bmi,bmj->bij", y, x))
    d = np.sign(np.linalg.det(u @ vt))
    signs = np.ones((len(d), 3))
    signs[:, 2] = d
    R = u @ (signs[:, :, None] * vt)
    scale = (s * signs).sum(axis=1) / (x * x).sum(axis=(1, 2))
    return R, scale, a, b


def _icp(R, s, t, src, tree, iters, trim, free_scale, scale_range=(0.6, 1.3)):
    """trimmed (scaled) ICP from a batch of starts. template points src are
    matched to their nearest scan point; the worst (1 - trim) are left out
    each round so neck, shoulders or a missing chin don't drag the fit."""
    keep_n = int(len(src) * trim)
    for _ in range(iters):
        moved = s[:, None, None] * np.einsum("ij,bkj->bik", src, R) + t[:, None]
        d, j = tree.query(moved.reshape(-1, 3), workers=2)
        d, j = d.reshape(len(R), -1), j.reshape(len(R), -1)
        order = np.argsort(d, axis=1)[:, :keep_n]
        matched_src = src[order]
        matched_dst = tree.data[np.take_along_axis(j, order, axis=1)]
        R, s_new, a, b = _batched_similarity(matched_src, matched_dst)
        s = np.clip(s_new, *scale_range) if free_scale else s
        t = b - s[:, None] * np.einsum("bij,bj->bi", R, a)
    return R, s, t


def _fit_score(R, s, t, src, src_normals, tree, normals, sigma=4.0):
    """how well the template lies on the scan: gaussian of the distance,
    times agreement of the normals (sign ignored)."""
    moved = s[:, None, None] * np.einsum("ij,bkj->bik", src, R) + t[:, None]
    d, j = tree.query(moved.reshape(-1, 3), workers=2)
    d, j = d.reshape(len(R), -1), j.reshape(len(R), -1)
    n_moved = np.einsum("ij,bkj->bik", src_normals, R)
    agree = np.abs((n_moved * normals[j]).sum(axis=2))
    return (np.exp(-0.5 * (d / sigma) ** 2) * agree**2).mean(axis=1)


@dataclass
class HeadPose:
    """template frame -> scan: scan = scale * template @ rotation.T + translation"""

    rotation: np.ndarray
    scale: float
    translation: np.ndarray
    score: float
    runner_up: float

    def to_scan(self, p: np.ndarray) -> np.ndarray:
        return self.scale * (np.asarray(p) @ self.rotation.T) + self.translation

    def to_head(self, p: np.ndarray) -> np.ndarray:
        """scan -> head frame in mm (template orientation, not rescaled)"""
        return (np.asarray(p) - self.translation) @ self.rotation


def relief_map(points: np.ndarray, centre: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """outer surface height (along axes[2]) over a 1 mm grid in the
    (axes[0], axes[1]) plane, +-RELIEF_HALF around centre. small gaps are
    filled from the nearest cell, anything further than 4 mm from data is
    nan."""
    a, b, h = ((points - centre) @ axes.T).T
    keep = (np.abs(a) <= RELIEF_HALF) & (np.abs(b) <= RELIEF_HALF) & (h > -45)
    i = np.round(a[keep]).astype(int) + RELIEF_HALF
    j = np.round(b[keep]).astype(int) + RELIEF_HALF
    size = 2 * RELIEF_HALF + 1
    img = np.full((size, size), -np.inf)
    np.maximum.at(img, (i, j), h[keep])
    empty = np.isinf(img)
    if empty.all():
        return np.full((size, size), np.nan)
    dist, (ii, jj) = ndimage.distance_transform_edt(empty, return_indices=True)
    filled = img[ii, jj]
    filled[dist > 4] = np.nan
    return filled


def highpass(img: np.ndarray, sigma: float = HIGHPASS_SIGMA) -> np.ndarray:
    known = ~np.isnan(img)
    if not known.any():
        return np.zeros_like(img)
    flat = np.where(known, img, np.nanmedian(img))
    return (flat - ndimage.gaussian_filter(flat, sigma)) * known


def _ncc(img, patch, ci, cj, search, prior):
    """normalised cross-correlation of patch over img, centred on (ci, cj)
    +-search cells. returns (score, i, j) with sub-cell i, j."""
    half = patch.shape[0] // 2
    # Normalized cross-correlation on the local window. Integral sums avoid
    # allocating a 4-D copy of all 51 x 51 patches at every search position.
    crop = img[ci-search-half:ci+search+half+1, cj-search-half:cj+search+half+1]
    template = patch - patch.mean()
    def window_sums(values):
        sums = np.pad(values.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        h, w = template.shape
        return sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]
    variance = window_sums(crop * crop) - window_sums(crop) ** 2 / patch.size
    c = correlate(crop, template, mode="valid", method="fft")
    c /= np.sqrt(np.maximum(variance, 0)) * np.linalg.norm(template) + 1e-8
    shape = c.shape
    I, J = np.indices(shape)
    i, j = np.unravel_index(int(np.argmax(c - prior * np.hypot(I - search, J - search))), shape)
    di = dj = 0.0
    if 0 < i < shape[0] - 1:
        curv = c[i - 1, j] - 2 * c[i, j] + c[i + 1, j]
        di = 0.5 * (c[i - 1, j] - c[i + 1, j]) / curv if curv < 0 else 0.0
    if 0 < j < shape[1] - 1:
        curv = c[i, j - 1] - 2 * c[i, j] + c[i, j + 1]
        dj = 0.5 * (c[i, j - 1] - c[i, j + 1]) / curv if curv < 0 else 0.0
    return float(c[i, j]), ci - search + i + di, cj - search + j + dj


def _warp(patch: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    half = patch.shape[0] // 2
    th = np.deg2rad(angle_deg)
    M = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) / scale
    return ndimage.affine_transform(patch, M, offset=np.array([half, half]) - M @ [half, half], order=1, mode="nearest")


def match_patch(img_hp: np.ndarray, coarse: np.ndarray, fine: np.ndarray, warps: bool) -> tuple[float, float, float]:
    """coarse patch (rotated/scaled a little when warps) to find the
    structure, then the fine one to place the point. returns (coarse
    score, i, j) in relief-map cells."""
    c0 = RELIEF_HALF
    angles, scales = ((-20, -10, 0, 10, 20), (0.85, 1.0, 1.15)) if warps else ((0,), (1.0,))
    best = None
    for a in angles:
        for s in scales:
            patch = coarse if (a == 0 and s == 1.0) else _warp(coarse, a, s)
            v, i, j = _ncc(img_hp, patch, c0, c0, COARSE_SEARCH, DISTANCE_PRIOR)
            ranked = v - DISTANCE_PRIOR * np.hypot(i - c0, j - c0)
            if best is None or ranked > best[0]:
                best = (ranked, v, i, j)
    _, v, i, j = best
    _, fi, fj = _ncc(img_hp, fine, int(round(i)), int(round(j)), FINE_SEARCH, DISTANCE_PRIOR)
    return v, fi, fj


@lru_cache(maxsize=1)
def load_patches() -> dict[str, np.ndarray]:
    with np.load(TEMPLATES_DIR / PATCHES_FILE, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _surface_height(img: np.ndarray, i: float, j: float) -> float | None:
    v = ndimage.map_coordinates(img, [[i], [j]], order=1, mode="nearest")[0]
    if np.isnan(v):
        near = img[int(round(i)) - 1 : int(round(i)) + 2, int(round(j)) - 1 : int(round(j)) + 2]
        return float(np.nanmean(near)) if np.isfinite(near).any() else None
    return float(v)


# --------------------------------------------------------------------------
# sellion
# --------------------------------------------------------------------------


def _dense_points(mesh) -> np.ndarray:
    """the vertices plus enough surface samples for a gap-free 1 mm relief
    map, whatever the mesh resolution."""
    area = float(mesh.area)
    n = int(np.clip(area * 1.5, 50_000, 600_000))
    samples, _ = sample_scan_surface(mesh, n, for_registration=False)
    return np.vstack([np.asarray(mesh.vertices, dtype=np.float64), samples])


def _refine(head_pose: HeadPose, guesses: dict, points, vertex_tree, patches):
    """relief-map matching around each guess (head-frame coordinates)."""
    head = head_pose.to_head(points)
    scores: dict[str, float] = {}
    flags: dict[str, str] = {}
    found: dict[str, np.ndarray] = {}
    for name, centre in guesses.items():
        kind = "nose" if name == "subnasale" else "ear"
        axes = _AXES[name]
        img = relief_map(head, centre, axes)
        score, i, j = match_patch(highpass(img), patches[f"{kind}_coarse"], patches[f"{kind}_fine"], warps=kind == "ear")
        scores[name] = score
        height = _surface_height(img, i, j)
        if height is None:
            flags[name] = "no surface at the matched spot"
            height = 0.0
        if score < MIN_SCORE[kind]:
            flags.setdefault(name, "ear not clearly visible" if kind == "ear" else "nose not clearly visible")
        q = np.asarray(centre, dtype=np.float64) + np.array([i - RELIEF_HALF, j - RELIEF_HALF, height]) @ axes
        scan_point = q @ head_pose.rotation.T + head_pose.translation
        found[name] = np.asarray(vertex_tree.data[vertex_tree.query(scan_point)[1]])
    return found, scores, flags


