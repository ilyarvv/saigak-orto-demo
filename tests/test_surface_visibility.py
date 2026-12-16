"""Exact triangle rays distinguish a hidden wall from a visible ear fold."""
from types import SimpleNamespace

import numpy as np
import pytest

from saigak_orto.geometry import Mesh
from saigak_orto.surface_visibility import obscured_ear_points


POSE = SimpleNamespace(axes=np.eye(3), scale=100.)


def plates(*, outer_x=None, outer_half_width=15.):
    vertices = [[0., -15., -15.], [0., 15., -15.],
                [0., 15., 15.], [0., -15., 15.]]
    faces = [[0, 1, 2], [0, 2, 3]]
    if outer_x is not None:
        start = len(vertices)
        width = outer_half_width
        vertices.extend([[outer_x, -width, -width], [outer_x, width, -width],
                         [outer_x, width, width], [outer_x, -width, width]])
        faces.extend([[start, start+1, start+2], [start, start+2, start+3]])
    return Mesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int))


def test_persistent_outer_layer_is_flagged_without_moving_raw_point():
    candidate = np.zeros(3)
    result = obscured_ear_points(plates(outer_x=6.), POSE, {"TrL": candidate})
    assert result["TrL"] == pytest.approx(6.)
    np.testing.assert_array_equal(candidate, [0., 0., 0.])


def test_visible_surface_and_nearby_fold_are_not_flagged():
    candidate = np.zeros(3)
    assert obscured_ear_points(plates(), POSE, {"TrL": candidate}) == {}
    assert obscured_ear_points(plates(outer_x=2.), POSE, {"TrL": candidate}) == {}


def test_oblique_opening_does_not_turn_one_view_occlusion_into_a_flag():
    # The lateral ray hits the outer square, but a 33-degree anterior ray
    # escapes its narrow projected coverage and sees the candidate directly.
    mesh = plates(outer_x=6., outer_half_width=1.)
    assert obscured_ear_points(mesh, POSE, {"TrL": np.zeros(3)}) == {}


def test_patient_right_uses_opposite_lateral_direction():
    result = obscured_ear_points(plates(outer_x=-6.), POSE,
                                 {"TrR": np.zeros(3)})
    assert result["TrR"] == pytest.approx(6.)


@pytest.mark.parametrize("factor", (1e-4, 100.))
def test_flags_and_native_gap_are_equivariant_to_stl_units(factor):
    base = plates(outer_x=6.)
    scaled = Mesh(base.vertices * factor, base.faces)
    pose = SimpleNamespace(axes=np.eye(3), scale=100. * factor)
    result = obscured_ear_points(scaled, pose, {"TrL": np.zeros(3)})
    assert result["TrL"] == pytest.approx(6. * factor)
    # A close fold remains unflagged in both unit systems.
    close = plates(outer_x=2.)
    close_scaled = Mesh(close.vertices * factor, close.faces)
    assert obscured_ear_points(close_scaled, pose, {"TrL": np.zeros(3)}) == {}
