"""Exploratory bilateral scalp map; it is not a clinical severity measure.

At matching anterior/superior coordinates, a ray parallel to the patient-left
axis must meet exactly two observed triangles. The difference between the
left and right outer radii is shown on both sides with opposite signs.
Unpaired, ambiguous, edge-adjacent, facial and low ear regions are masked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkGenericCell, vtkPolyData, vtkStaticCellLocator
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from .geometry import Frame, GeometryError, Mesh, anatomical_frame


@dataclass(frozen=True)
class AsymmetryMap:
    """Per-original-vertex lateral difference in mm; NaN means no evidence.

    Positive values on the patient-left mean more lateral left surface;
    values on the right have the opposite sign. The symmetric legend is a
    display aid, not a clinical cut-off. Coverage is the fraction of eligible
    anatomical grid cells with an unambiguous observed pair.
    """

    values_mm: np.ndarray
    valid: np.ndarray
    coverage: float
    region_coverage: dict[str, float]
    region_masks: dict[str, np.ndarray]
    display_limit_mm: float
    frame: Frame
    method: str = "paired_lateral_surface_v1"


def _polydata(vertices: np.ndarray, faces: np.ndarray) -> vtkPolyData:
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices, dtype=np.float64), deep=True))
    cells = vtkCellArray()
    corners = np.ascontiguousarray(faces, dtype=np.int64)
    offsets = np.arange(len(corners) + 1, dtype=np.int64) * 3
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(corners.ravel(), deep=True))
    data = vtkPolyData()
    data.SetPoints(points)
    data.SetPolys(cells)
    return data


def _paired_hits(locator: vtkStaticCellLocator, y: float, z: float,
                 reach: float, minimum_radius: float, gap: float,
                 hits: vtkPoints, ids: vtkIdList, cell: vtkGenericCell) -> tuple[tuple[float, float] | None, bool]:
    hits.Reset()
    ids.Reset()
    locator.IntersectWithLine((-reach, y, z), (reach, y, z), 1e-9, hits, ids, cell)
    if hits.GetNumberOfPoints() < 2:
        return None, hits.GetNumberOfPoints() > 0
    xs = np.sort(np.asarray([hits.GetPoint(i)[0] for i in range(hits.GetNumberOfPoints())]))
    # Adjacent triangles can report the same edge hit. Distinct additional
    # intersections indicate an ear, self-overlap or nested surface.
    distinct = xs[np.r_[True, np.diff(xs) > gap]]
    if len(distinct) != 2 or distinct[0] >= -minimum_radius or distinct[1] <= minimum_radius:
        return None, True
    return (float(distinct[1]), float(distinct[0])), True


def _boundary_vertices(mesh: Mesh) -> np.ndarray:
    if mesh.boundary_indices is not None:
        return np.asarray(mesh.boundary_indices, dtype=np.int64)
    # Loaded STL meshes carry a digest and their parser already inspected all
    # edges; None then means no open boundary. Synthetic Mesh instances used
    # directly by callers still need the fallback inspection.
    if mesh.sha256:
        return np.empty(0, dtype=np.int64)
    edges = np.sort(mesh.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return np.unique(unique[counts == 1])


def compute_asymmetry_map(mesh: Mesh, points: dict[str, object] | Frame, mm_per_unit: float,
                          *, grid_mm: float = 2.0) -> AsymmetryMap:
    """Measure paired observed outer scalp geometry on a fixed millimetre grid.

    The patient-left axis is positive. The ROI is an engineering visualisation
    window: 30–90% of vault height, excluding the front/back 10% of the
    anterior extent. `frontal` and `occipital` are display masks only. Their
    numerical indicators require a separately approved reference protocol.
    """
    if not np.isfinite(mm_per_unit) or mm_per_unit <= 0:
        raise GeometryError("Масштаб мм/единицу STL должен быть положительным конечным числом.")
    if not np.isfinite(grid_mm) or grid_mm <= 0:
        raise GeometryError("Шаг карты должен быть положительным конечным числом.")
    # The supraaural protocol already provides a geometric frame from its
    # caliper landmarks. Its clinical confirmation is independent of this map.
    frame = points if isinstance(points, Frame) else anatomical_frame(points)
    basis = np.column_stack((frame.left, frame.anterior, frame.superior))
    local = np.ascontiguousarray((mesh.vertices - frame.origin) @ basis)
    if not np.isfinite(local).all() or len(mesh.faces) == 0:
        raise GeometryError("Поверхность непригодна для карты асимметрии.")
    low, high = local.min(axis=0), local.max(axis=0)
    height = high[2]
    ap = high[1] - low[1]
    width = high[0] - low[0]
    if height <= 0 or ap <= 0 or width <= 0:
        raise GeometryError("Недостаточная область головы для карты асимметрии.")
    step = grid_mm / mm_per_unit
    ymin, ymax = low[1] + .10 * ap, high[1] - .10 * ap
    zmin, zmax = .30 * height, .90 * height
    # Anchor samples to the anatomical frame rather than floating extrema.
    # Otherwise a rigid transform changes the grid phase at round-off level.
    y0 = int(np.ceil(ymin / step - .5))
    y1 = int(np.floor(ymax / step - .5))
    z0 = int(np.ceil(zmin / step - .5))
    z1 = int(np.floor(zmax / step - .5))
    ny, nz = y1 - y0 + 1, z1 - z0 + 1
    # A cap avoids quadratic growth from an accidental unit or step setting.
    if ny < 3 or nz < 3 or ny * nz > 100_000:
        raise GeometryError("Шаг карты или масштаб дают неподходящий размер сетки.")
    ys = (y0 + np.arange(ny) + .5) * step
    zs = (z0 + np.arange(nz) + .5) * step
    ymin, zmin = float(ys[0]), float(zs[0])
    data = _polydata(local, mesh.faces)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(data)
    locator.BuildLocator()
    hits, ids, cell = vtkPoints(), vtkIdList(), vtkGenericCell()
    pair = np.full((nz, ny, 2), np.nan, dtype=np.float64)
    eligible = np.zeros((nz, ny), dtype=bool)
    reach = max(abs(low[0]), abs(high[0])) + width
    minimum_radius = .04 * width
    gap = max(width * 1e-6, step * 1e-4)
    for iz, z in enumerate(zs):
        for iy, y in enumerate(ys):
            result, present = _paired_hits(locator, float(y), float(z), reach,
                                           minimum_radius, gap, hits, ids, cell)
            eligible[iz, iy] = present
            if result is not None:
                pair[iz, iy] = result
    boundary = _boundary_vertices(mesh)
    if len(boundary):
        yy, zz = np.meshgrid(ys, zs)
        distance = cKDTree(local[boundary, 1:3]).query(
            np.column_stack((yy.ravel(), zz.ravel())), workers=1)[0].reshape(nz, ny)
        pair[distance <= 2 * step] = np.nan
    observed = np.isfinite(pair).all(axis=2)
    coverage = float(observed.sum() / eligible.sum()) if eligible.any() else 0.
    front = ys >= 0
    region_coverage = {
        "frontal": float(observed[:, front].sum() / eligible[:, front].sum())
        if eligible[:, front].any() else 0.,
        "occipital": float(observed[:, ~front].sum() / eligible[:, ~front].sum())
        if eligible[:, ~front].any() else 0.,
    }

    # Bilinear sampling only inside four fully observed cells. This deliberately
    # erodes unsupported edges and holes rather than interpolating through them.
    fy = (local[:, 1] - ymin) / step
    fz = (local[:, 2] - zmin) / step
    iy = np.floor(fy).astype(np.int64)
    iz = np.floor(fz).astype(np.int64)
    inside = (iy >= 0) & (iy < ny - 1) & (iz >= 0) & (iz < nz - 1)
    iy = np.clip(iy, 0, ny - 2)
    iz = np.clip(iz, 0, nz - 2)
    a, b = fy - iy, fz - iz
    support = (observed[iz, iy] & observed[iz, iy + 1] &
               observed[iz + 1, iy] & observed[iz + 1, iy + 1])
    interpolated = ((1 - a)[:, None] * (1 - b)[:, None] * pair[iz, iy] +
                    a[:, None] * (1 - b)[:, None] * pair[iz, iy + 1] +
                    (1 - a)[:, None] * b[:, None] * pair[iz + 1, iy] +
                    a[:, None] * b[:, None] * pair[iz + 1, iy + 1])
    left = local[:, 0] > minimum_radius
    right = local[:, 0] < -minimum_radius
    outward = np.where(left, interpolated[:, 0], interpolated[:, 1])
    # Vertices on ears, interior folds and unmatched inner surfaces are not
    # painted, even if a ray has valid outer hits elsewhere in the same cell.
    near_outer = np.abs(local[:, 0] - outward) <= max(step * 2., width * .02)
    valid = inside & support & (left | right) & near_outer
    values = np.full(len(local), np.nan, dtype=np.float64)
    difference = (interpolated[:, 0] + interpolated[:, 1]) * mm_per_unit
    values[valid] = difference[valid] * np.where(left[valid], 1., -1.)
    region_masks = {
        "frontal": valid & (local[:, 1] >= 0),
        "occipital": valid & (local[:, 1] < 0),
    }
    # Fixed, symmetric limits permit comparison between scans; clipping is
    # explicitly shown by the legend rather than silently rescaling colours.
    return AsymmetryMap(values, valid, coverage, region_coverage, region_masks,
                        10.0, frame)
