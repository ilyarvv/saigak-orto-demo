"""Fallback proposals on analytic geometry, without patient labels."""
from types import SimpleNamespace

import numpy as np

from saigak_orto.regional_estimates import _auricular_envelope_transfer, propose_missing
from saigak_orto.atlas_pose import PoseCandidate
from saigak_orto.context_targets import _input, localize_targets
from saigak_orto.demo import anatomical_phantom
from saigak_orto.face_context import find_face_context
from saigak_orto.geometry import Mesh
from saigak_orto.regional_estimates import _triangle_sellion
from test_context_targets import ANCHORS, POSE, _surface


def test_envelope_transfer_uses_recipient_surface_and_requires_its_ear(monkeypatch):
    from saigak_orto import regional_estimates

    axis = np.linspace(-.5, .4, 30)
    yy, zz = np.meshgrid(axis, axis)
    source_relief = np.zeros(yy.shape)
    target_relief = np.zeros(yy.shape)
    source_relief[5:20, 4:12] = .05
    target_relief[5:20, 2:10] = .05
    source = np.array([.65, axis[11] + .06, axis[12]])
    target_y = axis[9] + .06
    vertices = np.array([[-.68, target_y, source[2]],
                         [-.66, target_y + .004, source[2]],
                         [-.64, target_y, source[2] + .004],
                         [-.55, target_y + .18, source[2]]])
    mesh = SimpleNamespace(vertices=vertices, faces=np.array([[0, 1, 2]]))
    q = vertices.copy()
    monkeypatch.setattr(regional_estimates, "_surface_support", lambda *_: True)
    monkeypatch.setattr(regional_estimates, "_boundary_near", lambda *_: False)

    def envelope(_q, side, *_):
        relief = source_relief if side == 1 else target_relief
        return yy, zz, np.zeros_like(yy), relief, np.ones_like(yy, dtype=bool), np.arange(len(q))

    monkeypatch.setattr(regional_estimates, "_lateral_envelope", envelope)
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=1.)
    point = _auricular_envelope_transfer(mesh, q, np.full(3, -1.), np.full(3, 2.),
                                         0., source, -1, np.array([-.65, target_y, source[2]]), pose)
    np.testing.assert_array_equal(point, vertices[0])
    target_relief[:] = 0
    assert _auricular_envelope_transfer(mesh, q, np.full(3, -1.), np.full(3, 2.),
                                        0., source, -1, np.array([-.65, target_y, source[2]]), pose) is None


CONTEXT = SimpleNamespace(pose=POSE, anchors=ANCHORS, score=.5)
LOCALIZED = {"TrL": np.array([-.5, .06, .04])}


def test_bilateral_relief_transfer_uses_visible_recipient_ear():
    mesh = _surface()
    points, metadata = propose_missing(mesh, CONTEXT, localized=LOCALIZED)
    assert set(points) == {"Se", "TrR"}
    assert metadata["classification"] == "estimated"
    assert metadata["evidence"]["TrR"]["bilateral_transfer_used"]
    assert metadata["evidence"]["TrR"]["bilateral_relief_correlation"] > .6
    assert np.min(np.linalg.norm(mesh.vertices - points["TrR"], axis=1)) == 0
    assert metadata["uncertainty_stl_units"]["TrR"] > metadata["uncertainty_stl_units"]["Se"]


def test_absent_recipient_ear_abstains_despite_opposite_ear():
    mesh = _surface(left_ear=False)
    points, metadata = propose_missing(mesh, CONTEXT, localized={**LOCALIZED, "Se": [0, .36, .21]})
    assert points == {}
    assert "TrR" in metadata["abstentions"]


def test_missing_nasal_root_and_crop_boundary_abstain():
    mesh = _surface(root=False)
    points, metadata = propose_missing(mesh, CONTEXT, localized={"TrL": LOCALIZED["TrL"],
                                                                  "TrR": [ .5, .06, .04]})
    assert "Se" not in points
    assert "Se" in metadata["abstentions"]
    complete = _surface()
    first, _ = propose_missing(complete, CONTEXT, localized={"Se": [0, .36, .21], **LOCALIZED})
    index = int(np.argmin(np.linalg.norm(complete.vertices - first["TrR"], axis=1)))
    complete.boundary_indices = np.array([index])
    points, metadata = propose_missing(complete, CONTEXT, localized={"Se": [0, .36, .21], **LOCALIZED})
    assert "TrR" not in points
    assert "crop boundary" in metadata["abstentions"]["TrR"]


def test_independent_triangle_sections_find_synthetic_sellion(monkeypatch):
    vertices, faces, truth = anatomical_phantom(resolution=90)
    mesh = Mesh(vertices, faces)
    pose = PoseCandidate(vertices.mean(0), float(np.sqrt(np.var(vertices, axis=0).sum())),
                         np.diag([-1., 1., 1.]), 0.)
    context = find_face_context(mesh, [pose])[0]
    # Exercise the independent fallback, as on a scan whose first locator
    # cannot resolve Se although the facial surface remains present.
    monkeypatch.setattr("saigak_orto.regional_estimates._sellion",
                        lambda *_: (None, "Unresolved strict locator"))
    points, metadata = propose_missing(mesh, context, localized={"TrL": truth["TrL"],
                                                             "TrR": truth["TrR"]})
    assert "Se" in points, metadata["abstentions"]
    assert np.linalg.norm(points["Se"] - truth["Se"]) < 5
    assert metadata["evidence"]["Se"]["basis"] == "three_observed_sagittal_triangle_sections"


def test_triangle_sections_reject_face_without_nasal_root():
    vertices = _surface(root=False).vertices
    grid = np.arange(175 * 150).reshape(175, 150)
    a, b = grid[:-1, :-1].ravel(), grid[1:, :-1].ravel()
    c, d = grid[:-1, 1:].ravel(), grid[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    mesh = SimpleNamespace(vertices=vertices, faces=faces)
    raw, q, anchors, _, _, span = _input(mesh, POSE, ANCHORS, None)
    result, reason = _triangle_sellion(mesh, raw, q, anchors, span, POSE)
    assert result is None
    assert "recess" in reason


def test_matched_ear_estimate_without_a_measured_competitor():
    mesh = _surface()
    point = mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - [.5, .06, .04], axis=1))]
    found, meta = propose_missing(mesh, CONTEXT, {**LOCALIZED, "Se": [0, .36, .21]},
                                  matched_ears={"right": point})
    np.testing.assert_array_equal(found["TrR"], point)
    assert meta["evidence"]["TrR"]["basis"] == "ipsilateral_reference_ear_patch"
    assert meta["classification"] == "estimated"


def test_replacing_hidden_measurement_requires_a_gain_in_conchal_relief():
    mesh = _surface()
    point = mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - [.5, .06, .04], axis=1))]
    old_smooth = mesh.vertices[np.argmin(np.linalg.norm(mesh.vertices - [.5, .02, .02], axis=1))]
    found, meta = propose_missing(mesh, CONTEXT, {**LOCALIZED, "Se": [0, .36, .21]},
                                  matched_ears={"right": point},
                                  hidden_measured={"TrR": old_smooth})
    np.testing.assert_array_equal(found["TrR"], point)
    assert meta["classification"] == "estimated"
    supported, _ = localize_targets(mesh, POSE, ANCHORS)
    found, meta = propose_missing(mesh, CONTEXT, {**LOCALIZED, "Se": [0, .36, .21]},
                                  matched_ears={"right": point},
                                  hidden_measured={"TrR": supported["TrR"]})
    assert "TrR" not in found or not np.array_equal(found["TrR"], point)


def test_bilateral_triangle_match_on_public_reference():
    from saigak_orto.reference_head.matching import POSE_TEMPLATE, TEMPLATES_DIR
    from saigak_orto.reference_head.surface import read_template
    from saigak_orto.regional_estimates import _matched_ear_surface

    mesh = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    axes = np.eye(3)[:, [0, 2, 1]]
    q = mesh.vertices @ axes
    low, high = np.quantile(q, [.005, .995], axis=0)
    source = np.array([61., .138, -28.635])
    expected = source.copy()
    expected[0] *= -1
    found = _matched_ear_surface(mesh, q, high-low, (low[0]+high[0]) / 2, -1, source @ axes, None)
    assert found is not None and np.linalg.norm(mesh.vertices[found[0]] - expected) < 5.
