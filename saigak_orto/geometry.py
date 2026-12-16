"""Offline STL geometry and the fixed three-landmark measurement protocol.

All geometry remains in STL coordinates. Only reported distances are scaled to mm.
No inference of anatomical orientation or STL units is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
from itertools import combinations
from pathlib import Path
import re
from typing import Mapping

import numpy as np

LANDMARKS = ("Se", "TrL", "TrR")
PROTOCOL_TITLES = {
    "section": "Измерение по сечению",
    "supraaural": "Линейная краниометрия",
}
LATERAL_TITLES = {
    "AboveEarL": "EuL · левый теменной выступ",
    "AboveEarR": "EuR · правый теменной выступ",
    "Glabella": "G · межбровье",
    "Opisthocranion": "Op · задняя точка головы",
    "FrontotemporaleL": "FtL · у левой брови",
    "FrontotemporaleR": "FtR · у правой брови",
    "LambdoidL": "LdL · слева на затылке",
    "LambdoidR": "LdR · справа на затылке",
}
CALIPER_PAIRS = {
    "width": ("AboveEarR", "AboveEarL"),
    "length": ("Opisthocranion", "Glabella"),
    "diagonal_1": ("LambdoidR", "FrontotemporaleL"),
    "diagonal_2": ("LambdoidL", "FrontotemporaleR"),
}
SECTION_TITLES = {
    "level3": "Level 3",
    "above": "Выше затылочного бугра",
    "through": "По затылочному бугру",
}


class GeometryError(ValueError):
    """Geometry cannot support an unambiguous protocol measurement."""


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    sha256: str = ""
    warnings: tuple[str, ...] = ()
    boundary_indices: np.ndarray | None = None

    @cached_property
    def diagonal(self) -> float:
        return float(np.linalg.norm(np.ptp(self.vertices, axis=0)))

    @cached_property
    def face_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        triangles = self.vertices[self.faces]
        return triangles.min(axis=1), triangles.max(axis=1)


@dataclass(frozen=True)
class Frame:
    origin: np.ndarray
    left: np.ndarray
    anterior: np.ndarray
    superior: np.ndarray


@dataclass(frozen=True)
class Measurement:
    frame: Frame
    center: np.ndarray
    height: float
    contour: np.ndarray
    chords: dict[str, np.ndarray]
    values: dict[str, float]
    category: str
    section_frame: Frame | None = None
    section_mode: str = "level3"
    front_anchor: np.ndarray | None = None
    rear_anchor: np.ndarray | None = None
    occiput_anchor: np.ndarray | None = None
    above_anchor: np.ndarray | None = None


def _triangles(data: bytes) -> np.ndarray:
    # Binary STL headers are allowed to start with "solid".
    if len(data) >= 84:
        count = int.from_bytes(data[80:84], "little")
        if count and len(data) == 84 + 50 * count:
            dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            return np.frombuffer(data, dtype=dtype, count=count, offset=84)["vertices"].astype(np.float64)
    try:
        source = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise GeometryError("Некорректный или повреждённый бинарный STL.") from exc
    # Validate the facet grammar so a truncated file is never treated as a surface.
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    vector = rf"({number})\s+({number})\s+({number})"
    facet = re.compile(rf"facet\s+normal\s+{vector}\s+outer\s+loop\s+vertex\s+{vector}\s+vertex\s+{vector}\s+vertex\s+{vector}\s+endloop\s+endfacet", re.IGNORECASE)
    matches = list(facet.finditer(source))
    if not matches:
        raise GeometryError("STL не содержит полных корректных треугольников.")
    residue = facet.sub("", source).strip()
    if not re.fullmatch(r"solid[^\r\n]*(?:\r?\n)?\s*endsolid[^\r\n]*\s*", residue, re.IGNORECASE):
        raise GeometryError("Повреждена структура ASCII STL.")
    return np.asarray([[float(v) for v in m.groups()[3:]] for m in matches], dtype=np.float64).reshape(-1, 3, 3)


def _edge_table(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owners = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    return edges[order], owners[order]


def load_stl(path: str | Path) -> Mesh:
    """Read either STL encoding, weld exact vertices and retain the largest surface by area."""
    return load_stl_bytes(Path(path).read_bytes())


def load_stl_bytes(data: bytes) -> Mesh:
    """Run the same STL validation and welding for an in-memory export."""
    triangles = _triangles(data)
    if not np.isfinite(triangles).all():
        raise GeometryError("STL содержит бесконечные или неопределённые координаты.")
    vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    warnings: list[str] = []
    area2 = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    valid = area2 > 0
    if not valid.all():
        warnings.append(f"Удалено вырожденных треугольников: {int((~valid).sum())}.")
        faces, area2 = faces[valid], area2[valid]
    if not len(faces):
        raise GeometryError("STL не содержит невырожденной поверхности.")
    _, unique_ids = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    unique_ids.sort()
    if len(unique_ids) != len(faces):
        warnings.append(f"Удалено повторных треугольников: {len(faces) - len(unique_ids)}.")
        faces, area2 = faces[unique_ids], area2[unique_ids]
    edges, owners = _edge_table(faces)
    same = np.all(edges[1:] == edges[:-1], axis=1)
    parent = np.arange(len(faces))
    size = np.ones(len(faces), dtype=np.int64)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for a, b in zip(owners[:-1][same], owners[1:][same]):
        a, b = root(int(a)), root(int(b))
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    labels = np.asarray([root(i) for i in range(len(faces))])
    areas = np.bincount(labels, weights=area2)
    chosen = int(areas.argmax())
    component_count = int(np.count_nonzero(areas))
    if component_count > 1:
        warnings.append(f"Обнаружено связных поверхностей: {component_count}; выбрана наибольшая по площади.")
        faces = faces[labels == chosen]
    vertices, inverse = np.unique(vertices[faces].reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges, _ = _edge_table(faces)
    starts = np.r_[True, np.any(edges[1:] != edges[:-1], axis=1)]
    edge_starts = np.flatnonzero(starts)
    counts = np.diff(np.r_[edge_starts, len(edges)])
    boundary, nonmanifold = int((counts == 1).sum()), int((counts > 2).sum())
    if boundary:
        warnings.append(f"Открытая поверхность: граничных рёбер {boundary}; измерение допустимо только при замкнутом сечении.")
    if nonmanifold:
        warnings.append(f"Немногообразная поверхность: рёбер с более чем двумя гранями {nonmanifold}.")
    boundary_indices = np.unique(edges[edge_starts[counts == 1]]) if boundary else None
    mesh = Mesh(vertices, faces, hashlib.sha256(data).hexdigest(), tuple(warnings), boundary_indices)
    if not np.isfinite(mesh.diagonal) or mesh.diagonal <= 0:
        raise GeometryError("Размер поверхности некорректен.")
    return mesh


def anatomical_frame(points: Mapping[str, object]) -> Frame:
    try:
        p = np.asarray([points[key] for key in LANDMARKS], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise GeometryError("Нужны три точки Se, TrL и TrR в исходных координатах STL.") from exc
    if p.shape != (3, 3) or not np.isfinite(p).all():
        raise GeometryError("Координаты ориентиров должны быть конечными трёхмерными точками.")
    sellion, tr_left, tr_right = p
    origin = (tr_left + tr_right) / 2
    left = tr_left - tr_right
    span = float(np.linalg.norm(left))
    reference = max(float(np.linalg.norm(sellion - origin)), span)
    if span <= max(reference * 1e-8, np.finfo(float).tiny):
        raise GeometryError("Левый и правый tragion должны быть различными точками.")
    left /= span
    anterior = sellion - origin
    anterior -= left * np.dot(anterior, left)
    length = float(np.linalg.norm(anterior))
    if length <= max(reference * 1e-8, np.finfo(float).tiny):
        raise GeometryError("Se и оба tragion лежат на одной прямой или слишком близки к ней.")
    anterior /= length
    superior = np.cross(anterior, left)
    return Frame(origin, left, anterior, superior)


def snap_to_surface(mesh: Mesh, point: object) -> np.ndarray:
    """Exact closest point on the principal triangle surface, without extra dependencies."""
    point = np.asarray(point, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise GeometryError("Точка должна иметь три конечные координаты.")
    return _closest_on_faces(mesh.vertices, mesh.faces, point)


def _on_surface(mesh: Mesh, point: np.ndarray, tolerance: float) -> bool:
    # A triangle within tolerance must intersect the cube around the pick.
    # The exact triangle distance still decides points near edges or corners.
    low, high = mesh.face_bounds
    nearby = ((low <= point + tolerance) & (high >= point - tolerance)).all(axis=1)
    if not nearby.any():
        return False
    closest = _closest_on_faces(mesh.vertices, mesh.faces[nearby], point)
    return np.linalg.norm(closest - point) <= tolerance


def _closest_on_faces(vertices: np.ndarray, faces: np.ndarray, point: np.ndarray) -> np.ndarray:
    best, best_d2 = None, float("inf")
    for begin in range(0, len(faces), 32768):
        tri = vertices[faces[begin:begin + 32768]]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, ac = b - a, c - a
        normal = np.cross(ab, ac)
        n2 = np.einsum("ij,ij->i", normal, normal)
        projection = point - normal * (np.einsum("ij,ij->i", point - a, normal) / n2)[:, None]
        v = projection - a
        # Cross-product barycentrics avoid cancellation for very skinny STL facets.
        vb = np.einsum("ij,ij->i", np.cross(v, ac), normal) / n2
        vc = np.einsum("ij,ij->i", np.cross(ab, v), normal) / n2
        inside = (vb >= 0) & (vc >= 0) & (vb + vc <= 1)
        candidates = [projection[inside]]
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip(np.einsum("ij,ij->i", point - start, edge) / np.einsum("ij,ij->i", edge, edge), 0, 1)
            candidates.append(start + edge * t[:, None])
        candidates = np.concatenate(candidates)
        distances = np.einsum("ij,ij->i", candidates - point, candidates - point)
        i = int(distances.argmin())
        if distances[i] < best_d2:
            best, best_d2 = candidates[i].copy(), float(distances[i])
    if best is None:
        raise GeometryError("Поверхность не содержит треугольников.")
    return best


def _section(mesh: Mesh, frame: Frame, height: float, *, custom: bool = False) -> np.ndarray:
    basis = np.column_stack((frame.left, frame.anterior, frame.superior))
    local = (mesh.vertices - frame.origin) @ basis
    distances = local[:, 2] - height
    eps = mesh.diagonal * 1e-10
    distances[np.abs(distances) <= eps] = 0
    triangles = distances[mesh.faces]
    cut_faces = mesh.faces[(triangles.min(axis=1) <= 0) & (triangles.max(axis=1) >= 0)]
    nodes: dict[tuple[int, int], int] = {}
    positions: list[np.ndarray] = []
    segments: set[tuple[int, int]] = set()

    def node(a: int, b: int) -> int:
        if distances[a] == 0:
            b = a
        elif distances[b] == 0:
            a = b
        a, b = min(a, b), max(a, b)
        key = (a, b)
        if key not in nodes:
            if a == b:
                p = local[a, :2]
            else:
                t = distances[a] / (distances[a] - distances[b])
                p = local[a, :2] + t * (local[b, :2] - local[a, :2])
            nodes[key] = len(positions)
            positions.append(p)
        return nodes[key]

    for face in cut_faces:
        if np.all(distances[face] == 0):
            title = "Выбранная плоскость" if custom else "Плоскость уровня 3"
            raise GeometryError(f"{title} совпала с гранью STL; сечение неоднозначно.")
        hits: set[int] = set()
        for a, b in ((int(face[0]), int(face[1])), (int(face[1]), int(face[2])), (int(face[2]), int(face[0]))):
            if distances[a] == 0:
                hits.add(node(a, a))
            if distances[b] == 0:
                hits.add(node(b, b))
            if distances[a] * distances[b] < 0:
                hits.add(node(a, b))
        if len(hits) == 2:
            segments.add(tuple(sorted(hits)))
        elif len(hits) > 2:
            raise GeometryError("Неоднозначное пересечение треугольника выбранной плоскостью." if custom
                                else "Неоднозначное пересечение треугольника плоскостью уровня 3.")
    if len(segments) < 3:
        raise GeometryError("На выбранной плоскости не найден замкнутый контур." if custom
                            else "На уровне 3 не найден замкнутый контур.")
    adjacency: dict[int, list[int]] = {}
    for a, b in segments:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        title = "Сечение выбранной плоскости" if custom else "Сечение уровня 3"
        raise GeometryError(f"{title} содержит разрыв или ветвление. Измерение запрещено.")
    remaining = set(adjacency)
    contours: list[np.ndarray] = []
    while remaining:
        start = min(remaining)
        ids, visited, previous, current = [], set(), -1, start
        while True:
            if current in visited:
                raise GeometryError("Контур сечения пересекает себя.")
            ids.append(current)
            visited.add(current)
            remaining.discard(current)
            neighbors = adjacency[current]
            following = neighbors[0] if neighbors[0] != previous else neighbors[1]
            previous, current = current, following
            if current == start:
                break
        polygon = np.asarray([positions[i] for i in ids])
        _validate_simple(polygon, eps, custom=custom)
        if _contains_origin(polygon, eps, custom=custom):
            contours.append(polygon)
    if len(contours) != 1:
        raise GeometryError("Нужен ровно один замкнутый контур, содержащий центр выбранной плоскости." if custom
                            else "Нужен ровно один замкнутый контур, содержащий центр уровня 3.")
    return np.vstack((contours[0], contours[0][0]))


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _validate_simple(p: np.ndarray, eps: float, *, custom: bool = False) -> None:
    q = np.roll(p, -1, axis=0)
    edge = q - p
    lengths = np.linalg.norm(edge, axis=1)
    if np.any(lengths <= eps):
        raise GeometryError("Контур содержит нулевые или неразличимые рёбра.")
    low, high = np.minimum(p, q), np.maximum(p, q)
    active: list[int] = []
    for i in np.argsort(low[:, 0]):
        active = [j for j in active if high[j, 0] >= low[i, 0] - eps]
        for j in active:
            if (i - j) % len(p) in (1, len(p) - 1):
                continue
            if high[j, 1] < low[i, 1] - eps or high[i, 1] < low[j, 1] - eps:
                continue
            # Signed perpendicular distances permit a dimensionally correct tolerance.
            a = _cross2(edge[i], p[j] - p[i]) / lengths[i]
            b = _cross2(edge[i], q[j] - p[i]) / lengths[i]
            c = _cross2(edge[j], p[i] - p[j]) / lengths[j]
            d = _cross2(edge[j], q[i] - p[j]) / lengths[j]
            if min(a, b) <= eps and max(a, b) >= -eps and min(c, d) <= eps and max(c, d) >= -eps:
                raise GeometryError("Контур выбранной плоскости имеет самопересечение или касание." if custom
                                    else "Контур уровня 3 имеет самопересечение или касание.")
        active.append(int(i))


def _contains_origin(p: np.ndarray, eps: float, *, custom: bool = False) -> bool:
    q = np.roll(p, -1, axis=0)
    edge = q - p
    t = np.clip(-np.einsum("ij,ij->i", p, edge) / np.einsum("ij,ij->i", edge, edge), 0, 1)
    if np.any(np.linalg.norm(p + t[:, None] * edge, axis=1) <= eps):
        raise GeometryError("Центр выбранной плоскости находится на границе сечения." if custom
                            else "Центр уровня 3 находится на границе сечения.")
    crosses = (p[:, 1] > 0) != (q[:, 1] > 0)
    p, q = p[crosses], q[crosses]
    x = p[:, 0] - p[:, 1] * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
    return bool(np.count_nonzero(x > 0) % 2)


def _chord(contour: np.ndarray, direction: np.ndarray, eps: float) -> np.ndarray:
    p, q = contour[:-1], contour[1:]
    side_p, side_q = _cross2(direction, p), _cross2(direction, q)
    if np.any((np.abs(side_p) <= eps) & (np.abs(side_q) <= eps)):
        raise GeometryError("Измерительная прямая совпадает с ребром контура.")
    hits = []
    for a, b, sa, sb in zip(p, q, side_p, side_q):
        if abs(sa) <= eps:
            hits.append(float(np.dot(a, direction)))
        if sa * sb < 0 and abs(sa) > eps and abs(sb) > eps:
            hits.append(float(np.dot(a + sa / (sa - sb) * (b - a), direction)))
    hits.sort()
    unique: list[float] = []
    for value in hits:
        if not unique or value - unique[-1] > eps:
            unique.append(value)
    if len(unique) != 2 or unique[0] >= -eps or unique[1] <= eps:
        raise GeometryError("Измерительная прямая пересекает контур неоднозначно; нужны две противоположные границы.")
    return np.asarray(unique)[:, None] * direction


def asymmetry_category(cvai: float) -> str:
    if not np.isfinite(cvai) or cvai < 0:
        raise GeometryError("CVAI должен быть конечным неотрицательным числом.")
    for limit, name in ((3.5, "Ниже порога шкалы"), (6.25, "Лёгкая"), (8.75, "Умеренная"), (11.0, "Тяжёлая")):
        if cvai < limit:
            return name
    return "Очень тяжёлая"


def _picked_surface_point(mesh: Mesh, point: object, name: str, tolerance: float) -> np.ndarray:
    if point is None:
        raise GeometryError(f"Выберите точку {name} на поверхности STL.")
    try:
        picked = np.asarray(point, dtype=float)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"Точка {name} должна иметь три конечные координаты.") from exc
    if picked.shape != (3,) or not np.isfinite(picked).all():
        raise GeometryError(f"Точка {name} должна иметь три конечные координаты.")
    if not _on_surface(mesh, picked, tolerance):
        raise GeometryError(f"Точка {name} находится вне основной поверхности STL.")
    return picked


@dataclass(frozen=True)
class CaliperMeasurement:
    frame: Frame
    chords: dict[str, np.ndarray]
    values: dict[str, float]
    section_mode: str = "supraaural"
    category: str = "Шкала тяжести для этой методики не согласована"


def caliper_width_preview(mesh: Mesh, lateral_points: Mapping[str, object], mm_per_unit: float) -> float:
    """Width available while the remaining caliper landmarks are being placed."""
    tolerance = mesh.diagonal * 1e-5
    right, left = (_picked_surface_point(mesh, lateral_points.get(key), LATERAL_TITLES[key], tolerance)
                   for key in CALIPER_PAIRS["width"])
    width = float(np.linalg.norm(left - right))
    if width <= tolerance:
        raise GeometryError("Точки над левым и правым ухом совпадают.")
    return width * mm_per_unit


def measure_supraaural(mesh: Mesh, mm_per_unit: float,
                      lateral_points: Mapping[str, object]) -> CaliperMeasurement:
    """Direct 3D caliper spans between operator-selected Wilbrand landmarks."""
    if not np.isfinite(mm_per_unit) or mm_per_unit <= 0:
        raise GeometryError("Укажите положительный конечный масштаб STL.")
    tolerance = mesh.diagonal * 1e-5
    picks = {key: _picked_surface_point(mesh, lateral_points.get(key), title, tolerance)
             for key, title in LATERAL_TITLES.items()}
    for name, other in combinations(picks, 2):
        if np.linalg.norm(picks[name] - picks[other]) <= tolerance:
            raise GeometryError(f"Метки {LATERAL_TITLES[name]} и {LATERAL_TITLES[other]} совпадают.")
    chords = {name: np.stack((picks[start], picks[end])) for name, (start, end) in CALIPER_PAIRS.items()}
    left = chords["width"][1] - chords["width"][0]
    left /= np.linalg.norm(left)
    anterior = chords["length"][1] - chords["length"][0]
    anterior -= (anterior @ left) * left
    if np.linalg.norm(anterior) <= tolerance:
        raise GeometryError("Проверьте межбровье, затылок и ширину головы. Оси разметки совпали.")
    anterior /= np.linalg.norm(anterior)
    origin = chords["width"].mean(axis=0)
    # These axes check the labelled sides and orient the viewer. The lengths
    # below always use the original 3D endpoints, without a planar projection.
    for key in ("FrontotemporaleL", "FrontotemporaleR", "LambdoidL", "LambdoidR"):
        offset = picks[key] - origin
        side = 1 if key.endswith("L") else -1
        end = 1 if key.startswith("Frontotemporale") else -1
        if side * (offset @ left) <= tolerance or end * (offset @ anterior) <= tolerance:
            raise GeometryError(f"Проверьте сторону и положение метки «{LATERAL_TITLES[key]}».")
    lengths = {name + "_mm": float(np.linalg.norm(pair[1] - pair[0]) * mm_per_unit)
               for name, pair in chords.items()}
    d1, d2 = lengths["diagonal_1_mm"], lengths["diagonal_2_mm"]
    cva = abs(d1 - d2)
    values = {**lengths, "CI_pct": 100 * lengths["width_mm"] / lengths["length_mm"],
              "CVA_mm": cva, "CVAI_pct": 100 * cva / min(d1, d2)}
    return CaliperMeasurement(Frame(origin, left, anterior, np.cross(anterior, left)), chords, values)


def _anterior_skin_intersection(mesh: Mesh, frame: Frame, level_center: np.ndarray) -> np.ndarray:
    """One measured anterior-ray hit, independent of the posterior contour.

    Project facets onto the plane perpendicular to the anterior ray. Shared
    edges and vertices may report the same physical hit more than once, so
    weld only intersections closer than floating STL precision. Distinct
    anterior surfaces remain an ambiguity rather than a guessed front point.
    """
    axes = np.column_stack((frame.left, frame.superior, frame.anterior))
    local = (mesh.vertices - level_center) @ axes
    triangles = local[mesh.faces]
    a, b, c = triangles[:, 0, :2], triangles[:, 1, :2], triangles[:, 2, :2]
    ab, ac = b - a, c - a
    determinant = _cross2(ab, ac)
    area_tolerance = mesh.diagonal ** 2 * 1e-14
    usable = np.abs(determinant) > area_tolerance
    u = np.divide(_cross2(-a, ac), determinant, out=np.zeros(len(triangles)), where=usable)
    v = np.divide(_cross2(ab, -a), determinant, out=np.zeros(len(triangles)), where=usable)
    w = 1 - u - v
    barycentric_tolerance = 1e-7
    inside = (usable & (u >= -barycentric_tolerance) & (v >= -barycentric_tolerance) &
              (w >= -barycentric_tolerance))
    depths = (w * triangles[:, 0, 2] + u * triangles[:, 1, 2] + v * triangles[:, 2, 2])
    weld_tolerance = mesh.diagonal * 1e-6
    hits = np.sort(depths[inside & (depths > weld_tolerance)])
    distinct: list[float] = []
    for depth in hits:
        if not distinct or depth - distinct[-1] > weld_tolerance:
            distinct.append(float(depth))
    if not distinct:
        raise GeometryError("Передний луч исходного Level 3 не пересекает поверхность головы.")
    if len(distinct) != 1:
        raise GeometryError("Передний луч исходного Level 3 пересекает несколько поверхностей; передняя опора неоднозначна.")
    return level_center + distinct[0] * frame.anterior


def measure(mesh: Mesh, points: Mapping[str, object], mm_per_unit: float, *,
            section_mode: str = "level3", occiput: object = None,
            above: object = None) -> Measurement:
    """Measure Level 3 or a section through a selected posterior surface point.

    A custom section keeps the original Level 3 frontal skin intersection
    fixed and tilts the plane about the patient-left axis to pass through the
    selected posterior skin point. All distances use the resulting closed
    contour and remain in the source STL coordinate system.
    """
    if not np.isfinite(mm_per_unit) or mm_per_unit <= 0:
        raise GeometryError("Масштаб мм/единицу STL должен быть положительным конечным числом.")
    if section_mode not in SECTION_TITLES:
        raise GeometryError("Неизвестный режим сечения.")
    frame = anatomical_frame(points)
    # A picked surface point may differ by a few float32 rounding units.
    tolerance = mesh.diagonal * 1e-5
    for name in LANDMARKS:
        p = np.asarray(points[name], dtype=float)
        if not _on_surface(mesh, p, tolerance):
            raise GeometryError(f"Ориентир {name} находится вне основной поверхности STL.")
    height = float(np.max((mesh.vertices - frame.origin) @ frame.superior))
    if height <= mesh.diagonal * 1e-8:
        raise GeometryError("Над плоскостью ориентиров нет достаточной высоты головы. Проверьте стороны и точки.")
    level = 0.3 * height
    level_center = frame.origin + level * frame.superior
    rear_anchor = None
    occiput_point = None
    above_point = None
    if section_mode == "level3":
        center = level_center
        section_frame = Frame(center, frame.left, frame.anterior, frame.superior)
        contour_2d = _section(mesh, frame, level)
        front_anchor = None
    else:
        tolerance = mesh.diagonal * 1e-5
        occiput_point = _picked_surface_point(mesh, occiput, "затылочного бугра", tolerance)
        if (occiput_point - frame.origin) @ frame.anterior >= -tolerance:
            raise GeometryError("Затылочный бугор должен находиться на задней стороне головы.")
        if section_mode == "above":
            above_point = _picked_surface_point(mesh, above, "выше затылочного бугра", tolerance)
            if (above_point - frame.origin) @ frame.anterior >= -tolerance:
                raise GeometryError("Верхняя точка должна находиться на задней стороне головы.")
            if (above_point - occiput_point) @ frame.superior <= tolerance:
                raise GeometryError("Верхняя точка должна быть строго выше затылочного бугра.")
            rear_anchor = above_point
        else:
            rear_anchor = occiput_point
        # The original posterior contour may be torn or have extra crossings.
        # The fixed frontal pivot needs only one actual anterior surface hit.
        front_anchor = _anterior_skin_intersection(mesh, frame, level_center)
        anterior = front_anchor - rear_anchor
        anterior -= frame.left * np.dot(anterior, frame.left)
        anterior_length = float(np.linalg.norm(anterior))
        if anterior_length <= tolerance:
            raise GeometryError("Передняя и задняя точки не задают измерительную плоскость.")
        anterior /= anterior_length
        superior = np.cross(anterior, frame.left)
        alignment = float(np.dot(superior, frame.superior))
        if alignment <= 1e-8:
            raise GeometryError("Выбранная плоскость почти вертикальна; задайте другую заднюю точку.")
        # Intersect the tilted plane with the original superior axis through
        # the tragion midpoint, retaining the protocol's central reference.
        center_height = float(np.dot(front_anchor - frame.origin, superior) / alignment)
        center = frame.origin + center_height * frame.superior
        section_frame = Frame(center, frame.left, anterior, superior)
        contour_2d = _section(mesh, section_frame, 0., custom=True)
    directions = {"length": np.array([0., 1.]), "width": np.array([1., 0.]),
                  "diagonal_1": np.array([0.5, np.sqrt(3) / 2]),
                  "diagonal_2": np.array([-0.5, np.sqrt(3) / 2])}
    basis = np.column_stack((section_frame.left, section_frame.anterior))
    chords = {name: center + _chord(contour_2d, direction, mesh.diagonal * 1e-9) @ basis.T for name, direction in directions.items()}
    if front_anchor is None:
        front_anchor = chords["length"][1].copy()
    lengths = {name: float(np.linalg.norm(chord[1] - chord[0]) * mm_per_unit) for name, chord in chords.items()}
    cva = abs(lengths["diagonal_1"] - lengths["diagonal_2"])
    cvai = 100 * cva / max(lengths["diagonal_1"], lengths["diagonal_2"])
    values = {"CI_pct": 100 * lengths["width"] / lengths["length"], "CVA_mm": cva, "CVAI_pct": cvai,
              **{name + "_mm": value for name, value in lengths.items()},
              "section_perimeter_mm": float(np.linalg.norm(np.diff(contour_2d, axis=0), axis=1).sum() * mm_per_unit)}
    return Measurement(frame, center, height, center + contour_2d @ basis.T, chords,
                       values, asymmetry_category(cvai), section_frame, section_mode,
                       front_anchor, rear_anchor, occiput_point, above_point)
