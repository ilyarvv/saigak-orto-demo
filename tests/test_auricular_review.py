"""Regression checks for the visible regional ear fallback, on generated geometry."""
from types import SimpleNamespace

import numpy as np
import pytest

from saigak_orto.auricular_review import _view_attachment, reviewed_ear
from saigak_orto.geometry import Mesh


def _plates(inner, outer=None, radius=1.):
    sides = [inner] if outer is None else [inner, outer]
    vertices, faces = [], []
    for x in sides:
        start = len(vertices)
        vertices.extend([[x, -radius, -radius], [x, radius, -radius],
                         [x, radius, radius], [x, -radius, radius]])
        faces.extend([[start, start+1, start+2], [start, start+2, start+3]])
    return Mesh(np.array(vertices), np.array(faces))


@pytest.mark.parametrize("scale,side", [(1.e-3, 1), (1., -1), (100., 1)])
def test_hidden_flat_wall_abstains_in_both_ear_frames(scale, side):
    mesh = _plates(scale * side * .62, scale * side * .67, scale * .5)
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=scale)
    point = np.array([scale * side * .62, 0., 0.])
    assert reviewed_ear(mesh, pose, side, point) is None
    np.testing.assert_array_equal(point, [scale * side * .62, 0., 0.])


def test_smooth_visible_seed_is_preserved_for_operator_review():
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=1.)
    seed = np.array([.62, 0., 0.])
    np.testing.assert_array_equal(reviewed_ear(_plates(.62), pose, 1, seed), seed)


def test_visible_at_steep_oblique_only_keeps_ear_estimate():
    # At x=.67 the overlying square extends beyond a 45 degree section,
    # while a 65 degree view passes its edge.
    mesh = _plates(.62, .67, .075)
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=1.)
    seed = np.array([.62, 0., 0.])
    np.testing.assert_array_equal(reviewed_ear(mesh, pose, 1, seed), seed)


def test_ranked_conchal_attachment_uses_the_upper_anterior_quadrant():
    z, y = np.indices((111, 111))
    def bump(c, r, w, h):
        return np.exp(-.5 * (((y-c)/w)**2 + ((z-r)/h)**2))
    radius = np.sqrt(((y-52.)/18.)**2 + ((z-53.)/26.)**2)
    rim = np.exp(-.5 * ((radius-1.)/.18)**2) / (1 + np.exp((y-56.)/2.))
    bowl = bump(48, 51, 6, 8)
    tragus = bump(58, 51, 3, 3)
    upper_root = bump(58, 63, 4, 4)
    surface = .64 + .075*rim - .055*bowl + .055*tragus + .055*upper_root
    found = _view_attachment(surface)
    assert found is not None
    _, row, col = found
    assert 51 < row < 63 and 48 < col < 65
    # Neither a smooth cheek nor an artificial break beside the candidate
    # supplies the two sides of a measured notch.
    assert _view_attachment(np.full_like(surface, .64)) is None
    surface[48:65, 47:68] = -np.inf
    assert _view_attachment(surface) is None

