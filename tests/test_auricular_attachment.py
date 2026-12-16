from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto import auricular_attachment as attachment


def test_unobserved_plane_and_smooth_cheek_have_no_conchal_wall():
    rows, cols = np.indices((101, 101))
    for depth in (np.full(rows.shape, -np.inf), np.zeros(rows.shape),
                  .002 * rows + .001 * cols, -.000006 * (cols - 50)**2 + .001 * rows):
        assert attachment._fold_cell(depth) is None


@pytest.mark.parametrize("side", [-1, 1])
def test_refinement_uses_visible_triangle_and_transforms_with_face(monkeypatch, side):
    # Deliberately select a non-vertex position to test interpolation on
    # whichever ear is visible. Two overlapping sheets resolve to the outer one.
    n = 37
    coords = np.linspace(-.50, .50, n)
    yy, zz = np.meshgrid(coords, coords)
    surface = .55 + .23 * yy - .14 * zz
    outer = np.column_stack((side * surface.ravel(), yy.ravel(), zz.ravel()))
    inner = outer.copy()
    inner[:, 0] -= side * .05
    vertices = np.vstack((outer, inner))
    ids = np.arange(n*n).reshape(n,n)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a,b,c)), np.column_stack((b,c,d))))
    triangles = np.vstack((faces, faces + n*n))
    mesh = SimpleNamespace(vertices=vertices, faces=triangles)
    pose = SimpleNamespace(axes=np.eye(3), scale=1.)
    point = np.array([side*.55, 0., 0.])
    monkeypatch.setattr(attachment, "_fold_cell", lambda _: (55, 42))
    target = attachment.refine_auricular_attachment(mesh, pose, point, side)
    expected_y, expected_z = -8 * .009, 5 * .009
    expected = np.array([side * (.55 + .23*expected_y - .14*expected_z), expected_y, expected_z])
    np.testing.assert_allclose(target, expected, atol=1e-12)
    rotation = Rotation.from_rotvec([.5, .9, -.6]).as_matrix()
    shift = np.array([-7., 3., 12.])
    scale = 3.2
    rotated = SimpleNamespace(vertices=scale * vertices @ rotation.T + shift,
                              faces=triangles[::-1, [1, 2, 0]])
    rotated_pose = SimpleNamespace(axes=rotation, scale=scale)
    result = attachment.refine_auricular_attachment(
        rotated, rotated_pose, scale * point @ rotation.T + shift, side)
    np.testing.assert_allclose(result, scale * target @ rotation.T + shift, atol=1e-12)


def test_contiguous_hollow_is_followed_to_its_front_upper_wall():
    rr, cc = np.indices((101, 101))
    depression = -.14 * np.exp(-((rr - 52) / 9)**2 - ((cc - 44) / 6)**2)
    wall = attachment._concha_wall(depression, np.ones(rr.shape, dtype=bool), rr, cc, (50, 50, 53))
    assert wall is not None
    assert wall[0] > 52 and wall[1] > 44
    assert attachment._concha_wall(np.zeros_like(depression),
                                  np.ones(rr.shape, dtype=bool), rr, cc, (50, 50, 53)) is None

