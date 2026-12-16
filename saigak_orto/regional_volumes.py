"""Quadrant volumes and ASR/PSR, Children 9 (2022) 788, §2.3.1."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .geometry import GeometryError, LANDMARKS, _on_surface, anatomical_frame


@dataclass(frozen=True)
class RegionalVolumes:
    volumes_ml: dict[str, float]
    asr_pct: float
    psr_pct: float


def _oriented_surface(faces, z, lower, eps):
    # Orient even an inconsistently wound STL. The sign of the entire shell
    # is irrelevant because all four flux integrals share it.
    starts = faces.reshape(-1)
    ends = faces[:, [1, 2, 0]].reshape(-1)
    face_ids = np.repeat(np.arange(len(faces)), 3)
    low, high = np.minimum(starts, ends), np.maximum(starts, ends)
    order = np.lexsort((high, low))
    low, high = low[order], high[order]
    groups = np.flatnonzero(np.r_[True, (low[1:] != low[:-1]) | (high[1:] != high[:-1])])
    counts = np.diff(np.r_[groups, len(low)])
    exposed = groups[(counts == 1) & (np.maximum(z[low[groups]], z[high[groups]]) >= lower - eps)]
    if exposed.size:
        raise GeometryError("Поверхность открыта в области свода. Объёмы лба и затылка недоступны.")
    if np.any(counts > 2):
        raise GeometryError("Немногообразная сетка не задаёт однозначный объём.")
    paired = groups[counts == 2]
    first, second = order[paired], order[paired + 1]
    flip = ((starts[first] < ends[first]) == (starts[second] < ends[second]))
    if not np.any(flip):
        return faces
    # Each face has two possible windings. Across a shared edge only the
    # two compatible pairs are connected. Contradictory parity joins both.
    a, b = face_ids[first], face_ids[second]
    n = len(faces)
    rows = np.r_[a, a+n]
    cols = np.r_[b + n*flip, b + n*(~flip)]
    graph = coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(2*n, 2*n))
    _, labels = connected_components(graph, directed=False)
    if np.any(labels[:n] == labels[n:]):
        raise GeometryError("Невозможно согласовать ориентацию поверхности для вычисления объёмов.")
    result = faces.copy()
    reverse = labels[:n] > labels[n:]
    result[reverse] = result[reverse, ::-1]
    return result


def _clip(triangles, axis, at, sign):
    """Clip an oriented triangle soup to a half-space, preserving winding."""
    distances = sign * (triangles[:, :, axis] - at)
    inside = distances >= 0
    count = inside.sum(axis=1)
    pieces = [triangles[count == 3]]
    for kept in (1, 2):
        crosses = count == kept
        if not crosses.any():
            continue
        tri, d = triangles[crosses], distances[crosses]
        pivot = (inside[crosses] if kept == 1 else ~inside[crosses]).argmax(axis=1)
        i = np.arange(len(pivot))
        b, c = (pivot + 1) % 3, (pivot + 2) % 3
        a_xyz, b_xyz, c_xyz = tri[i, pivot], tri[i, b], tri[i, c]
        da = d[i, pivot]
        ab = a_xyz + (da / (da - d[i, b]))[:, None] * (b_xyz - a_xyz)
        ac = a_xyz + (da / (da - d[i, c]))[:, None] * (c_xyz - a_xyz)
        if kept == 1:
            pieces.append(np.stack((a_xyz, ab, ac), axis=1))
        else:
            pieces.extend((np.stack((ab, b_xyz, c_xyz), axis=1), np.stack((ab, c_xyz, ac), axis=1)))
    return np.concatenate(pieces)


def measure_regions(mesh, points, mm_per_unit) -> RegionalVolumes:
    """Measure four volumes in the slab between 20% and 80% of vault height."""
    if (not isinstance(mm_per_unit, (int, float, np.floating)) or isinstance(mm_per_unit, bool)
            or not np.isfinite(mm_per_unit) or mm_per_unit <= 0):
        raise GeometryError("Для объёмных измерений нужен положительный масштаб STL.")
    frame = anatomical_frame(points)
    if not all(_on_surface(mesh, np.asarray(points[k]), mesh.diagonal*1e-5) for k in LANDMARKS):
        raise GeometryError("Для объёмных измерений все три ориентира должны лежать на поверхности.")
    # In the publication Y points directly from the tragion midpoint to Se.
    # A lateral offset of Se thus changes these axes relative to section CI.
    y = np.asarray(points["Se"]) - frame.origin
    y /= np.linalg.norm(y)
    x = np.cross(frame.superior, y)
    xyz = (mesh.vertices - frame.origin) @ np.column_stack((x, y, frame.superior))
    # A reflected STL reverses the cross product. Keep patient-left from
    # the labelled tragions and disambiguate the vault side of Level 0
    # independently. An isolated distal spike cannot establish the sign.
    below, above = -xyz[:, 2].min(), xyz[:, 2].max()
    if below > above:
        lower_bulk, upper_bulk = np.quantile(xyz[:, 2], [.1, .9])
        if below < 1.25 * above or -lower_bulk <= upper_bulk:
            raise GeometryError("Направление к макушке неоднозначно. Проверьте свод, шею и ориентиры.")
        xyz[:, 2] *= -1
    h = xyz[:, 2].max()
    eps = mesh.diagonal * 1e-8
    if h <= eps:
        raise GeometryError("Проверьте стороны ориентиров и положение макушки.")
    faces = _oriented_surface(mesh.faces, xyz[:, 2], .2*h, eps)
    band = _clip(_clip(xyz[faces], 2, .2*h, 1), 2, .8*h, -1)
    fluxes = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        tri = _clip(_clip(band, 0, 0, sx), 1, 0, sy)
        # Divergence of (x,0,0) equals 1. Its flux through each of the
        # four cut planes vanishes, so no artificial capping is required.
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        twice_area_yz = a[:, 1]*b[:, 2] - a[:, 2]*b[:, 1]
        fluxes.append(float(twice_area_yz @ tri[:, :, 0].mean(axis=1)) * .5)
    volumes = np.abs(fluxes) * (mm_per_unit**3 / 1000)
    if (not np.isfinite(volumes).all() or np.any(volumes <= 0)
            or not np.all(np.sign(fluxes) == np.sign(fluxes[0]))):
        raise GeometryError("Невозможно определить все четыре объёма по поверхности головы.")
    return RegionalVolumes(dict(zip(("Q1", "Q2", "Q3", "Q4"), volumes.tolist())),
                           float(100*min(volumes[:2])/max(volumes[:2])),
                           float(100*min(volumes[2:])/max(volumes[2:])))
