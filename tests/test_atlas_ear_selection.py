"""Synthetic selection checks without scan-specific coordinates or labels."""

from types import SimpleNamespace

import numpy as np
import pytest

import saigak_orto.atlas_model as atlas_model
import saigak_orto.atlas_pose as atlas_pose
import saigak_orto.context_targets as context_targets
import saigak_orto.head_registration as head_registration
import saigak_orto.render_face as render_face
import saigak_orto.surface_visibility as surface_visibility
import saigak_orto.view_consensus as view_consensus


@pytest.mark.parametrize(
    ("registered_relief", "direct_relief", "hidden", "separation", "expected_direct", "disputed"),
    [
        (None, (.99, .009, .008, .006), False, 16., True, True),
        (None, (.99, .009, .008, .006), False, 6., True, False),
        (None, (.99, .009, .008, .006), False, 22., None, False),
        ((.98, .008, .007, .005), (.99, .009, .008, .006), False, 16., False, False),
        ((.99, .001, .007, .005), (.99, .009, .008, .006), False, 6., True, False),
        ((.94, .001, .007, .005), (.99, .009, .008, .006), False, 16., False, True),
        ((.90, .001, .007, .005), (.99, .009, .008, .006), False, 16., False, True),
        ((.96, .001, .007, .005), (.99, .009, .008, .006), False, 22., None, False),
        (None, (.95, .009, .008, .006), False, 16., False, False),
        (None, (.99, .009, .001, .006), False, 16., False, False),
        (None, (.88, .009, .008, .006), False, 16., False, False),
        (None, (.99, .009, .008, .006), True, 16., False, False),
    ],
)
def test_ear_selection_requires_visible_local_relief(
        monkeypatch, registered_relief, direct_relief, hidden, separation, expected_direct, disputed):
    scale = 100.
    registered = np.array([-50., 0., 0.])
    direct = np.array([-50., separation, 0.])
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=scale)
    context = SimpleNamespace(anchors={"nose_tip": np.zeros(3)})
    regions = {"right": registered.copy(), "right_notch": registered.copy()}
    model = {"mean": np.zeros(1), "scale": np.ones(1)}

    monkeypatch.setattr(atlas_model, "descriptor", lambda *_: np.zeros(1))
    monkeypatch.setattr(atlas_model, "search_prior", lambda *_: np.zeros((3, 3)))
    monkeypatch.setattr(context_targets, "localize_targets",
                        lambda *_: ({"TrR": direct.copy()}, {}))

    def evidence(_mesh, _pose, _anchors, point, _side):
        values = direct_relief if np.array_equal(point, direct) else registered_relief
        if values is None:
            return None
        return dict(zip(("coverage", "inferior_ridge", "conchal_hollow", "superior_ridge"), values))

    monkeypatch.setattr(context_targets, "ear_attachment_evidence", evidence)
    monkeypatch.setattr(surface_visibility, "obscured_ear_points",
                        lambda _mesh, _pose, _points: {"TrR": 3.} if hidden else {})

    points, _, review = atlas_model._observed_targets(None, model, None, context, pose, regions)
    if expected_direct is None or (registered_relief is None and direct_relief[0] < .90):
        assert "TrR" not in points
    else:
        np.testing.assert_array_equal(points["TrR"], direct if expected_direct else registered)
    assert review == ({"TrR"} if disputed else set())


def test_disputed_view_does_not_corroborate_and_primary_requires_review(monkeypatch):
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=100.)
    primary = SimpleNamespace(anchors={})
    secondary = SimpleNamespace(anchors={})
    mesh = SimpleNamespace(vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), dtype=int))
    model = {"atlas_id": "synthetic-test"}
    seen = []

    monkeypatch.setattr(atlas_pose, "pose_candidates", lambda _mesh: [pose])
    monkeypatch.setattr(atlas_pose, "_cap_directions", lambda *_: [])
    monkeypatch.setattr(render_face, "detect_face", lambda *_: [primary, secondary])
    monkeypatch.setattr(atlas_model, "_register_face", lambda *_: (primary, pose, {}))
    monkeypatch.setattr(atlas_model, "surface_sample", lambda *_: np.zeros((1, 3)))
    monkeypatch.setattr(head_registration, "fit_regions", lambda *_: (pose, {}, {}))
    monkeypatch.setattr(atlas_model, "_observed_targets", lambda *_args: (
        {"Se": np.zeros(3), "TrR": np.array([-50., 0., 0.])}, {}, {"TrR"}
    ) if _args[3] is primary else (
        {"TrR": np.array([-50., 1., 0.])}, {}, {"TrR"}
    ))

    def recover(_primary, _contexts, _points, callback):
        seen.append(callback(secondary))
        return {}

    monkeypatch.setattr(view_consensus, "recover_observed", recover)
    monkeypatch.setattr(atlas_model, "_complete_surface_points", lambda *_: ({}, {}))
    suggestion = atlas_model._predict_canonical(mesh, model)
    assert seen == [{}]
    assert suggestion.estimated == ("TrR",)
    np.testing.assert_array_equal(suggestion.points["TrR"], [-50., 0., 0.])


@pytest.mark.parametrize(
    ("separation", "region_supported", "direct_supported", "expected"),
    [(18., False, True, True), (18., True, True, False),
     (22., False, True, False), (18., False, False, False)],
)
def test_only_a_nearby_supported_fold_overrides_weak_region(
        monkeypatch, separation, region_supported, direct_supported, expected):
    pose = SimpleNamespace(origin=np.zeros(3), axes=np.eye(3), scale=100.)
    region = np.array([50., 0., 0.])
    direct = np.array([50., separation, 0.])
    context = SimpleNamespace(anchors={"nose_tip": np.zeros(3)})
    regions = {"left": region}
    model = {"mean": np.zeros(1), "scale": np.ones(1)}
    monkeypatch.setattr(atlas_model, "descriptor", lambda *_: np.zeros(1))
    monkeypatch.setattr(atlas_model, "search_prior", lambda *_: np.zeros((3, 3)))
    monkeypatch.setattr(context_targets, "localize_targets",
                        lambda *_: ({"TrL": direct.copy()}, {}))
    monkeypatch.setattr(surface_visibility, "obscured_ear_points", lambda *_: {})

    def evidence(_mesh, _pose, _anchors, point, _side):
        supported = direct_supported if np.array_equal(point, direct) else region_supported
        return dict(coverage=1., inferior_ridge=.01 if supported else -.01,
                    conchal_hollow=.01 if supported else -.01,
                    superior_ridge=.01 if supported else -.01,
                    surface_offset=0.)

    monkeypatch.setattr(context_targets, "ear_attachment_evidence", evidence)
    points, _, disputed = atlas_model._observed_targets(
        None, model, None, context, pose, regions)
    assert ("TrL" in points) == expected
    assert disputed == ({"TrL"} if expected else set())
    if expected:
        np.testing.assert_array_equal(points["TrL"], direct)


