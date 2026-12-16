"""Independent analytical checks for clinician-selected posterior sections."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from saigak_orto.demo import make_auto_case
from saigak_orto.geometry import GeometryError, Mesh, SECTION_TITLES, measure


POINTS = {"Se": [0., 3., 0.], "TrL": [2., 0., 0.], "TrR": [-2., 0., 0.]}
OCCIPUT = np.array([0., -3., -1.])
ABOVE = np.array([1., -3., -3.])


def box_mesh():
    vertices = np.array([[-2, -3, -5], [2, -3, -5], [2, 3, -5], [-2, 3, -5],
                         [-2, -3, 1], [2, -3, 1], [2, 3, 1], [-2, 3, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                      [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                      [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return Mesh(vertices, faces)


def box_with_open_standard_posterior_band():
    """Only the z=-1.5 standard slice is torn; the tilted rear slice is closed."""
    levels = (-5., -2., -1., 1.)
    corners = ((-2., -3.), (2., -3.), (2., 3.), (-2., 3.))
    vertices = np.asarray([(x, y, z) for z in levels for x, y in corners])
    faces = []
    for band in range(len(levels) - 1):
        for side in range(4):
            if band == 1 and side == 0:
                continue  # posterior skin gap only between z=-2 and z=-1
            other = (side + 1) % 4
            a, b = 4 * band + side, 4 * band + other
            c, d = 4 * (band + 1) + side, 4 * (band + 1) + other
            faces.extend(((a, b, c), (b, d, c)))
    faces.extend(((0, 1, 2), (0, 2, 3), (12, 14, 13), (12, 15, 14)))
    return Mesh(vertices, np.asarray(faces, dtype=int))


def test_tilt_pivots_through_fixed_frontal_skin_and_selected_posterior_skin():
    mesh = box_mesh()
    standard = measure(mesh, POINTS, 1)
    through = measure(mesh, POINTS, 1, section_mode="through", occiput=OCCIPUT)
    above = measure(mesh, POINTS, 1, section_mode="above", occiput=OCCIPUT, above=ABOVE)

    assert SECTION_TITLES == {"level3": "Level 3", "above": "Выше затылочного бугра",
                              "through": "По затылочному бугру"}
    np.testing.assert_allclose(standard.front_anchor, [0, 3, -1.5])
    np.testing.assert_allclose(standard.section_frame.origin, standard.center)
    np.testing.assert_allclose(standard.section_frame.superior, standard.frame.superior)
    assert standard.rear_anchor is None
    assert standard.occiput_anchor is None and standard.above_anchor is None

    for result, rear in ((through, OCCIPUT), (above, ABOVE)):
        assert result.section_mode in {"through", "above"}
        np.testing.assert_allclose(result.frame.origin, standard.frame.origin)
        np.testing.assert_allclose(result.frame.superior, standard.frame.superior)
        np.testing.assert_allclose(result.front_anchor, standard.front_anchor)
        np.testing.assert_allclose(result.rear_anchor, rear)
        np.testing.assert_allclose(result.section_frame.origin, result.center)
        assert abs((rear - result.center) @ result.section_frame.superior) < 1e-12
        assert abs((result.front_anchor - result.center) @ result.section_frame.superior) < 1e-12
        assert result.values["width_mm"] == pytest.approx(4.)
        assert result.values["length_mm"] > standard.values["length_mm"]
        np.testing.assert_allclose(result.contour[0], result.contour[-1])

    np.testing.assert_allclose(through.center, [0, 0, -1.25])
    np.testing.assert_allclose(above.center, [0, 0, -2.25])
    np.testing.assert_allclose(through.occiput_anchor, OCCIPUT)
    assert through.above_anchor is None
    np.testing.assert_allclose(above.occiput_anchor, OCCIPUT)
    np.testing.assert_allclose(above.above_anchor, ABOVE)
    assert above.values["length_mm"] > through.values["length_mm"]


@pytest.mark.parametrize("mode", ["through", "above"])
def test_tilted_metrics_are_rigid_motion_and_unit_invariant(mode):
    mesh = box_mesh()
    kwargs = {"section_mode": mode, "occiput": OCCIPUT}
    if mode == "above":
        kwargs["above"] = ABOVE
    original = measure(mesh, POINTS, 1, **kwargs)

    rotation = Rotation.from_euler("xyz", [31, -24, 67], degrees=True).as_matrix()
    scale = 3.4
    offset = np.array([40., -71., 19.])
    transform = lambda point: np.asarray(point) @ rotation.T * scale + offset
    moved = Mesh(transform(mesh.vertices), mesh.faces)
    moved_points = {name: transform(point) for name, point in POINTS.items()}
    moved_kwargs = {key: transform(value) if key in {"occiput", "above"} else value
                    for key, value in kwargs.items()}
    result = measure(moved, moved_points, 1 / scale, **moved_kwargs)

    for name, value in original.values.items():
        assert result.values[name] == pytest.approx(value, abs=1e-9)
    np.testing.assert_allclose(result.front_anchor, transform(original.front_anchor), atol=1e-10)
    np.testing.assert_allclose(result.rear_anchor, transform(original.rear_anchor), atol=1e-10)


def test_posterior_points_must_be_independent_valid_surface_picks():
    mesh = box_mesh()
    with pytest.raises(GeometryError, match="Неизвестный режим"):
        measure(mesh, POINTS, 1, section_mode="other")
    with pytest.raises(GeometryError, match="Выберите точку затылочного"):
        measure(mesh, POINTS, 1, section_mode="through")
    with pytest.raises(GeometryError, match="вне основной поверхности"):
        measure(mesh, POINTS, 1, section_mode="through", occiput=[0, -4, -1])
    with pytest.raises(GeometryError, match="задней стороне"):
        measure(mesh, POINTS, 1, section_mode="through", occiput=[0, 3, -1])
    with pytest.raises(GeometryError, match="Выберите точку выше"):
        measure(mesh, POINTS, 1, section_mode="above", occiput=OCCIPUT)
    with pytest.raises(GeometryError, match="строго выше"):
        measure(mesh, POINTS, 1, section_mode="above", occiput=OCCIPUT, above=[1, -3, 0])
    with pytest.raises(GeometryError, match="строго выше"):
        measure(mesh, POINTS, 1, section_mode="above", occiput=OCCIPUT, above=OCCIPUT)


def test_custom_section_does_not_require_closed_original_posterior_contour():
    mesh = box_with_open_standard_posterior_band()
    with pytest.raises(GeometryError, match="разрыв"):
        measure(mesh, POINTS, 1)

    result = measure(mesh, POINTS, 1, section_mode="above",
                     occiput=[0., -3., -.5], above=[0., -3., -3.])
    np.testing.assert_allclose(result.front_anchor, [0., 3., -1.5])
    np.testing.assert_allclose(result.rear_anchor, [0., -3., -3.])
    assert result.values["length_mm"] == pytest.approx(np.hypot(6, 1.5))


def test_custom_frontal_ray_rejects_distinct_surface_hits():
    outer = box_mesh()
    inner = np.array([[-1., 2., -2.], [1., 2., -2.], [0., 2., -1.]])
    mesh = Mesh(np.vstack((outer.vertices, inner)),
                np.vstack((outer.faces, [[8, 9, 10]])))
    with pytest.raises(GeometryError, match="несколько поверхностей"):
        measure(mesh, POINTS, 1, section_mode="through", occiput=OCCIPUT)


def test_head_shaped_stl_has_closed_sections_in_all_three_modes(tmp_path):
    from saigak_orto.geometry import anatomical_frame, load_stl

    path, landmarks = make_auto_case(tmp_path)
    mesh = load_stl(path)
    frame = anatomical_frame(landmarks)
    local = (mesh.vertices - frame.origin) @ np.column_stack(
        (frame.left, frame.anterior, frame.superior))
    posterior = np.flatnonzero((local[:, 1] < -40) & (np.abs(local[:, 0]) < 12))
    occiput = mesh.vertices[posterior[np.argmin(np.abs(local[posterior, 2] - 18))]]
    above = mesh.vertices[posterior[np.argmin(np.abs(local[posterior, 2] - 40))]]

    standard = measure(mesh, landmarks, 1)
    through = measure(mesh, landmarks, 1, section_mode="through", occiput=occiput)
    higher = measure(mesh, landmarks, 1, section_mode="above", occiput=occiput, above=above)
    for result in (standard, through, higher):
        assert result.values["length_mm"] > 0
        assert result.values["width_mm"] > 0
        np.testing.assert_allclose(result.contour[0], result.contour[-1])
        np.testing.assert_allclose(result.front_anchor, standard.front_anchor)
    assert higher.values["length_mm"] != pytest.approx(through.values["length_mm"])

