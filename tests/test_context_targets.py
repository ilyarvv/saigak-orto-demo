"""Independent analytic surfaces; no training or holdout scan is used."""
from types import SimpleNamespace

import numpy as np

from saigak_orto.context_targets import _ear, _sellion, _triangle_envelope, ear_attachment_evidence, localize_targets


def _surface(*, root=True, left_ear=True, right_ear=True):
    x = np.linspace(-.49, .49, 150)
    z = np.linspace(-.79, .82, 175)
    xx, zz = np.meshgrid(x, z)
    base = .43 * np.sqrt(np.maximum(0, 1 - (xx/.52)**2 - (zz/.91)**2))
    yy = base + .23 * np.exp(-((xx/.075)**2 + ((zz+.09)/.115)**2)/2)
    if root:
        yy -= .075 * np.exp(-((xx/.10)**2 + ((zz-.22)/.05)**2)/2)
        yy += .035 * np.exp(-((xx/.17)**2 + ((zz-.38)/.10)**2)/2)
    front = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    back = np.column_stack((xx.ravel(), -base.ravel(), zz.ravel()))
    patches = []
    for side, enabled in ((1, left_ear), (-1, right_ear)):
        if not enabled:
            continue
        ey = np.linspace(-.22, .21, 115)
        ez = np.linspace(-.27, .34, 150)
        y, h = np.meshgrid(ey, ez)
        lateral = .47 * np.sqrt(np.maximum(0, 1 - (y/.49)**2 - (h/.92)**2))
        lateral += .07 * np.exp(-(((y+.08)/.14)**2 + ((h-.025)/.17)**2)/2)
        lateral += .052 * np.exp(-(((y-.07)/.020)**2 + ((h-.005)/.028)**2)/2)
        lateral -= .025 * np.exp(-(((y-.015)/.025)**2 + ((h-.01)/.036)**2)/2)
        lateral -= .035 * np.exp(-(((y-.07)/.020)**2 + ((h-.062)/.014)**2)/2)
        lateral += .04 * np.exp(-(((y-.065)/.025)**2 + ((h-.13)/.034)**2)/2)
        patches.append(np.column_stack((side*lateral.ravel(), y.ravel(), h.ravel())))
    return SimpleNamespace(vertices=np.vstack((front, back, *patches)))


POSE = SimpleNamespace(origin=np.zeros(3), scale=1., axes=np.diag([-1., 1., 1.]))
ANCHORS = {"nose_tip": [0, .63, -.09], "orbit_left": [-.19, .39, .18],
           "orbit_right": [.19, .39, .18], "forehead": [0, .43, .51]}


def test_context_targets_are_observed_and_bound_to_features():
    mesh = _surface()
    points, quality = localize_targets(mesh, POSE, ANCHORS)
    assert "Se" in points, quality["abstentions"]
    assert .12 < points["Se"][2] < .33
    assert np.min(np.linalg.norm(mesh.vertices - points["Se"], axis=1)) == 0
    assert quality["Se"] > 0
    for name in ("TrL", "TrR"):
        assert name in points, quality["abstentions"]
        assert np.min(np.linalg.norm(mesh.vertices - points[name], axis=1)) == 0
        assert quality["evidence"][name]["notch_depth"] > .007


def test_missing_root_and_missing_ear_abstain_independently():
    mesh = _surface(root=False, right_ear=False)
    points, quality = localize_targets(mesh, POSE, ANCHORS)
    assert "Se" not in points
    assert quality["Se"] == 0
    assert "Se" in quality["abstentions"]
    assert "TrL" not in points
    assert "TrL" in quality["abstentions"]


def test_prior_cannot_make_smooth_ear_into_tragion():
    mesh = _surface(left_ear=False, right_ear=False)
    points, quality = localize_targets(mesh, POSE, ANCHORS,
                                      prior={"TrL": [.48, .07, .06], "TrR": [-.48, .07, .06]})
    assert "TrL" not in points and "TrR" not in points
    assert quality["TrL"] == quality["TrR"] == 0


def test_attachment_evidence_requires_supported_local_fold():
    mesh = _surface()
    points, _ = localize_targets(mesh, POSE, ANCHORS)
    evidence = ear_attachment_evidence(mesh, POSE, ANCHORS, points["TrR"], -1)
    assert evidence["coverage"] > .96
    assert evidence["inferior_ridge"] > .004
    assert evidence["conchal_hollow"] > .004
    assert evidence["superior_ridge"] > .002
    missing = _surface(left_ear=False)
    assert ear_attachment_evidence(missing, POSE, ANCHORS, points["TrR"], -1) is None


def test_sellion_survives_sparse_sampling_and_pose_pitch():
    raw = _surface().vertices[::4]
    angle = np.deg2rad(25)
    cosine, sine = np.cos(angle), np.sin(angle)
    for direction in (-1, 1):
        pitch = np.array([[1, 0, 0], [0, cosine, -direction*sine],
                          [0, direction*sine, cosine]])
        axes = POSE.axes @ pitch
        q = raw @ axes
        anchors = {name: np.asarray(point) @ axes for name, point in ANCHORS.items()}
        low, high = np.quantile(q, [.005, .995], axis=0)
        found, reason = _sellion(q, anchors, None, high-low)
        assert found is not None, reason
        point = raw[found[0]]
        assert abs(point[0]) < .02
        assert .17 < point[2] < .28
        assert .32 < point[1] < .41


def test_known_ear_needs_local_coverage_even_when_adjacent_cheek_is_sparse():
    q = _surface().vertices @ POSE.axes
    span = np.ptp(q, axis=0)
    anchors = {key: np.asarray(value) @ POSE.axes for key, value in ANCHORS.items()}
    # Retain a detailed patch around the actual notch, with no distant
    # cheek/neck observations to inflate the coverage of the search window.
    patch = q[(q[:, 0] > .40) & (np.abs(q[:, 1] - .07) < .078) & (np.abs(q[:, 2] - .06) < .12)]
    assert _ear(patch, anchors, 1, None, span)[0] is None
    anchors["ear_region_left"] = np.array([.49, .07, .06])
    found, reason = _ear(patch, anchors, 1, None, span)
    assert found is not None, reason
    assert np.linalg.norm(patch[found[0], 1:] - [.07, .06]) < .04


def test_triangle_envelope_uses_visible_facet_and_preserves_holes():
    projected = np.array([[0., 0., 1.], [4., 0., 5.], [0., 4., 1.],
                          [0., 0., 0.], [4., 0., 0.], [0., 4., 0.]])
    for order in ([[0, 1, 2], [3, 4, 5]], [[5, 4, 3], [2, 1, 0]]):
        depth = _triangle_envelope(projected, np.array(order), 5)
        assert depth[1, 2] == 3
        assert not np.isfinite(depth[4, 4])
