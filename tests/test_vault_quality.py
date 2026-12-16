"""A closed Level 3 must not hide a large missing crown."""
import numpy as np

from saigak_orto.geometry import Mesh, measure
from saigak_orto.vault_quality import crown_warning


POINTS = {"Se": [0., 3., 0.], "TrL": [2., 0., 0.], "TrR": [-2., 0., 0.]}


def open_box(*, missing_top: bool) -> Mesh:
    perimeter = [(-2., -3.), (0., -3.), (2., -3.), (2., 0.),
                 (2., 3.), (0., 3.), (-2., 3.), (-2., 0.)]
    vertices = [(x, y, z) for z in (-5., -2., 1.) for x, y in perimeter]
    vertices.append((0., 0., 1. if missing_top else -5.))
    faces = []
    for band in range(2):
        for i in range(8):
            a, b = band * 8 + i, band * 8 + (i + 1) % 8
            c, d = a + 8, b + 8
            faces.extend(((a, c, d), (a, d, b)))
    cap = 16 if missing_top else 0
    faces.extend((24, cap + i, cap + (i + 1) % 8) for i in range(8))
    boundary_indices = np.arange(0, 8) if missing_top else np.arange(16, 24)
    return Mesh(np.asarray(vertices), np.asarray(faces), boundary_indices=boundary_indices)


def test_large_open_crown_warns_even_when_level3_contour_closes():
    mesh = open_box(missing_top=True)
    measured = measure(mesh, POINTS, 1.)
    assert np.array_equal(measured.contour[0], measured.contour[-1])
    assert "потеря макушки" in crown_warning(mesh, POINTS)


def test_lower_opening_does_not_warn():
    mesh = open_box(missing_top=False)
    assert crown_warning(mesh, POINTS) == ""
