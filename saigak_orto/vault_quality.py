"""Conservative evidence of a large, open crown in an oriented STL mesh."""
from __future__ import annotations

from collections import defaultdict
from typing import Mapping

import numpy as np

from .geometry import Mesh, _edge_table, anatomical_frame


def crown_warning(mesh: Mesh, points: Mapping[str, object]) -> str:
    """Warn only for a wide connected boundary at the superior end of the scan.

    A closed measurement contour can coexist with a missing crown. This check
    uses only a positive geometric sign of such truncation; a capped hole or a
    small/localized defect cannot be ruled out by an empty return value.
    """
    if mesh.boundary_indices is None or not len(mesh.boundary_indices):
        return ""
    try:
        frame = anatomical_frame(points)
    except (KeyError, TypeError, ValueError):
        return ""
    axes = np.column_stack((frame.left, frame.anterior, frame.superior))
    local = (mesh.vertices - frame.origin) @ axes
    if not np.isfinite(local).all():
        return ""
    top = float(local[:, 2].max())
    span = np.ptp(local, axis=0)
    if top <= 0 or min(span) <= 0:
        return ""
    edges, _ = _edge_table(mesh.faces)
    starts = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)]
    first = np.flatnonzero(starts)
    counts = np.diff(np.r_[first, len(edges)])
    boundary = edges[first[counts == 1]]
    if len(boundary) < 8:
        return ""
    # Group boundary edges so several unrelated small holes cannot combine
    # into an apparent whole-head opening.
    parent: dict[int, int] = {}

    def root(vertex: int) -> int:
        parent.setdefault(vertex, vertex)
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    for a, b in boundary:
        a, b = root(int(a)), root(int(b))
        if a != b:
            parent[b] = a
    groups: dict[int, list[int]] = defaultdict(list)
    for vertex in np.unique(boundary):
        groups[root(int(vertex))].append(int(vertex))
    for indices in groups.values():
        if len(indices) < 8:
            continue
        rim = local[indices]
        # The rim needs to reach the highest shell and span much of both
        # horizontal dimensions. A lower neck opening or local tear fails.
        if (np.quantile(rim[:, 2], .2) >= top - .12 * span[2]
                and np.ptp(rim[:, 0]) >= .35 * span[0]
                and np.ptp(rim[:, 1]) >= .25 * span[1]):
            return ("Возможна крупная потеря макушки: открытый контур у верхнего "
                    "края свода. Проверьте полноту STL и высотные измерения.")
    return ""
