"""Synthetic feature tests: these do not establish performance on patient scans."""
import numpy as np
import pytest

from saigak_orto.atlas_landmarks import localize
from saigak_orto.geometry import GeometryError, Mesh


AXES = np.diag([1., 1., -1.])


def head(*, nose=True, ears=(True, True), ear_shift=0.):
    """A closed smooth shell with a root valley and compact bilateral relief."""
    phi = np.linspace(-np.pi, np.pi, 220, endpoint=False)
    latitude = np.linspace(-np.pi / 2 + .012, np.pi / 2 - .012, 160)
    a, b = np.meshgrid(phi, latitude)
    x = .74 * np.cos(b) * np.sin(a)
    y = .90 * np.cos(b) * np.cos(a)
    z = 1.05 * np.sin(b)
    if nose:
        front = np.clip(np.cos(a), 0, 1) ** 8
        y += front * np.exp(-(x / .13) ** 2) * (
            .20 * np.exp(-((z + .30) / .12) ** 2)
            - .08 * np.exp(-((z + .04) / .075) ** 2)
            + .065 * np.exp(-((z - .15) / .13) ** 2))
    for side, present in zip((1, -1), ears):
        if present:
            attachment = np.clip(side * np.sin(a), 0, 1) ** 12
            relief = .17 * np.exp(-((y + .10 - ear_shift) / .12) ** 2 - ((z + .19) / .18) ** 2)
            x += side * attachment * relief
    q = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    # The right-handed raw coordinate convention differs from the requested
    # anatomical basis. Canonical = raw @ AXES, as in the real API.
    vertices = q @ AXES.T
    return Mesh(vertices, np.empty((0, 3), dtype=int)), q


def test_root_valley_and_ear_anterior_margin_are_surface_vertices():
    mesh, canonical = head()
    points, quality = localize(mesh, np.zeros(3), AXES, 1.)
    p = {k: v @ AXES for k, v in points.items()}
    assert set(points) == {"Se", "TrL", "TrR"}
    assert -.15 < p["Se"][2] < .07
    # Root must sit above the anterior-projecting nasal tip.
    assert p["Se"][1] < canonical[:, 1].max() - .06
    assert p["TrL"][0] > 0 > p["TrR"][0]
    for name in points:
        assert np.min(np.linalg.norm(mesh.vertices - points[name], axis=1)) < 1e-12
        assert 0 < quality[name] <= 1
    for name, side in (("TrL", 1), ("TrR", -1)):
        # The anterior attachment has passed the center of the ear bump;
        # maximum lateral extension is deliberately behind this point.
        assert p[name][1] > -.07
        assert side * p[name][0] < np.max(side * canonical[:, 0]) - .015


def test_rigid_motion_scale_and_vertex_order_equivariance():
    mesh, _ = head()
    points, _ = localize(mesh, np.zeros(3), AXES, 1.)
    t = .63
    rotation = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.]])
    translation = np.array([70., -24., 12.])
    factor = 37.
    moved = Mesh((mesh.vertices @ rotation.T * factor + translation)[::-1], mesh.faces)
    actual, _ = localize(moved, translation, rotation @ AXES, factor)
    for name in points:
        np.testing.assert_allclose(actual[name], points[name] @ rotation.T * factor + translation, atol=1e-10)


@pytest.mark.parametrize("nose,ears", [(False, (False, False)), (False, (True, True))])
def test_missing_anatomy_abstains_even_with_prior(nose, ears):
    mesh, _ = head(nose=nose, ears=ears)
    # A prior must not turn an ellipsoid or an absent ear into a landmark.
    prior = np.array([[0., .8, -.04], [np.nan] * 3, [np.nan] * 3])
    with pytest.raises(GeometryError):
        localize(mesh, np.zeros(3), AXES, 1., prior)


@pytest.mark.parametrize("ears,missing", [((False, True), "TrL"), ((True, False), "TrR"),
                                         ((False, False), "TrL")])
def test_missing_ear_returns_partial_evidence(ears, missing):
    points, quality = localize(head(ears=ears)[0], np.zeros(3), AXES, 1.)
    assert "Se" in points
    assert missing not in points
    assert quality[missing] == 0
    assert missing in quality["abstentions"]


def test_ear_prior_can_search_real_relief_without_inventing_absent_nose():
    prior = np.array([[np.nan] * 3, [.8, .04, -.17], [-.8, .04, -.17]])
    points, quality = localize(head(nose=False)[0], np.zeros(3), AXES, 1., prior)
    assert set(points) == {"TrL", "TrR"}
    assert quality["Se"] == 0
    with pytest.raises(GeometryError):
        localize(head(nose=False, ears=(False, False))[0], np.zeros(3), AXES, 1., prior)


def test_nan_prior_rows_are_ignored_independently():
    mesh, _ = head()
    baseline, _ = localize(mesh, np.zeros(3), AXES, 1.)
    points, _ = localize(mesh, np.zeros(3), AXES, 1., np.full((3, 3), np.nan))
    for name in points:
        np.testing.assert_array_equal(points[name], baseline[name])


def test_distant_prior_cannot_replace_anatomical_surface_evidence():
    mesh, _ = head()
    baseline, _ = localize(mesh, np.zeros(3), AXES, 1.)
    points, _ = localize(mesh, np.zeros(3), AXES, 1., np.full((3, 3), 100.))
    for name in points:
        np.testing.assert_array_equal(points[name], baseline[name])


def test_compact_tragus_refinement_requires_a_resolved_posterior_depression():
    from saigak_orto.demo import anatomical_phantom

    vertices, faces, reference = anatomical_phantom()
    points, quality = localize(Mesh(vertices, faces), np.zeros(3), np.diag([-1., 1., 1.]), 100.)
    for name in ("TrL", "TrR"):
        assert quality["evidence"][name]["tragion_detail"] == "compact_tragus"
        assert quality["evidence"][name]["tragus_prominence"] > .007
        assert np.linalg.norm(points[name] - reference[name]) < 3.
    # The earlier smooth auricular bump still supports a coarse margin, but
    # cannot stand in for a detailed tragus/concha observation.
    coarse, coarse_quality = localize(head()[0], np.zeros(3), AXES, 1.)
    for name in ("TrL", "TrR"):
        assert name in coarse
        assert coarse_quality["evidence"][name]["tragion_detail"] == "auricular_margin"
        assert coarse_quality[name] <= .62
        assert coarse_quality[name] < quality[name]


def test_ear_locations_follow_observed_relief_not_fixed_atlas_fraction():
    mesh, _ = head(ear_shift=.11)
    moved, _ = localize(mesh, np.zeros(3), AXES, 1.)
    baseline, _ = localize(head()[0], np.zeros(3), AXES, 1.)
    for name in ("TrL", "TrR"):
        assert (moved[name] @ AXES)[1] > (baseline[name] @ AXES)[1] + .065


def test_bad_prior_and_frame_are_explicit_errors():
    mesh, _ = head()
    for prior in (np.zeros((2, 3)), np.full((3, 3), np.inf)):
        with pytest.raises(GeometryError):
            localize(mesh, np.zeros(3), AXES, 1., prior)
    for axes, scale in ((np.eye(3), 1.), (AXES, 0.), (AXES * 2, 1.)):
        with pytest.raises(GeometryError):
            localize(mesh, np.zeros(3), axes, scale)
