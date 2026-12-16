import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.geometry import GeometryError, Mesh
from saigak_orto.regional_volumes import measure_regions


def prism():
    outline = np.array([[-3,-4], [3,-4], [3,0], [6,4], [-3,4], [-3,0]])
    n = len(outline)
    vertices = np.vstack([np.column_stack((outline, np.full(n, z))) for z in (-10, 1)]).astype(float)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, j, j+n), (i, j+n, i+n)))
    for i in range(1, n-1):
        faces.extend(((0, i+1, i), (n, n+i, n+i+1)))
    return Mesh(vertices, np.array(faces)), {k: np.array(p, dtype=float) for k, p in
           {"Se":[0,4,0], "TrL":[3,0,0], "TrR":[-3,0,0]}.items()}


def test_published_quadrants_have_analytic_volumes_with_arbitrary_face_winding():
    mesh, points = prism()
    f = mesh.faces.copy()
    f[::3] = f[::3, ::-1]
    rot = Rotation.from_euler("xyz", [48, 83, -95], degrees=True).as_matrix()
    move = lambda p: (p @ rot.T + [70, -21, 14]) / 10
    out = measure_regions(Mesh(move(mesh.vertices), f), {k:move(v) for k,v in points.items()}, 10)
    assert out.volumes_ml == pytest.approx({"Q1":.108, "Q2":.072, "Q3":.072, "Q4":.072})
    assert out.asr_pct == pytest.approx(200/3)
    assert out.psr_pct == pytest.approx(100)


def test_missing_crown_rejects_regional_volumes():
    mesh, points = prism()
    faces = mesh.faces[~np.all(mesh.vertices[mesh.faces, 2] == -10, axis=1)]
    with pytest.raises(GeometryError, match="открыта"):
        measure_regions(Mesh(mesh.vertices, faces), points, 1)
