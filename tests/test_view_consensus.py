"""Consensus uses independent face anchors and only observed raw targets."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from saigak_orto.view_consensus import MAX_EXTRA_CONTEXTS, recover_observed


BASE = np.diag([-1., 1., 1.])
ANCHORS = {"nose_tip": np.array([0., 25., 0.]),
           "orbit_left": np.array([-20., 0., 20.]),
           "orbit_right": np.array([20., 0., 20.]),
           "mouth_left": np.array([-13., 13., -19.]),
           "mouth_right": np.array([13., 13., -19.])}
POINTS = {"Se": np.array([0., 13., 16.]),
          "TrL": np.array([-65., -20., 8.]),
          "TrR": np.array([65., -19., 7.])}


def context(pitch=0., *, anchors=None, axes=None):
    frame = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ BASE if axes is None else axes
    return SimpleNamespace(pose=SimpleNamespace(axes=frame, scale=120.),
                           anchors=ANCHORS if anchors is None else anchors)


def test_recovers_only_missing_points_from_two_distinct_observations():
    primary, second, third = (context(pitch) for pitch in (0, 7, -8))
    calls = []

    def localize(other):
        calls.append(other)
        return {"Se": POINTS["Se"].copy(), "TrL": POINTS["TrL"].copy(),
                "TrR": POINTS["TrR"].copy()}

    existing = {"TrR": POINTS["TrR"].copy()}
    recovered = recover_observed(primary, [primary, second, third], existing, localize)
    assert set(recovered) == {"Se", "TrL"}
    assert all(np.array_equal(recovered[name], POINTS[name]) for name in recovered)
    assert calls == [second, third]
    assert np.array_equal(existing["TrR"], POINTS["TrR"])


def test_abstains_on_divergent_observation_even_if_two_views_agree():
    contexts = [context(pitch) for pitch in (0, 5, -6, 11)]
    candidates = [POINTS["Se"], POINTS["Se"] + [1., 0., 0.],
                  POINTS["Se"] + [0., -12., 0.]]
    found = iter(candidates)
    assert recover_observed(contexts[0], contexts, {}, lambda _: {"Se": next(found)}) == {}


def test_rejects_unrelated_face_and_reversed_or_duplicate_pose():
    primary = context()
    wrong_face = context(6, anchors={**ANCHORS, "nose_tip": ANCHORS["nose_tip"] + [35., 0., 0.]})
    reversed_frame = context(7, axes=BASE @ np.diag([-1., -1., 1.]))
    duplicate = context(.5)
    valid = context(-7)
    calls = []
    def localize(other):
        calls.append(other)
        return {"Se": POINTS["Se"]}
    assert recover_observed(primary, [wrong_face, reversed_frame, duplicate, valid], {}, localize) == {}
    assert calls == []  # only one eligible distinct view, so no extra search


def test_rejects_swapped_ear_and_bilateral_conflict_with_existing_point():
    primary, a, b = (context(pitch) for pitch in (0, 6, -8))
    swapped = {"TrL": POINTS["TrR"]}
    assert recover_observed(primary, [a, b], {}, lambda _: swapped) == {}
    bad_opposite = {"TrR": POINTS["TrR"] + [0., 55., 0.]}
    assert recover_observed(primary, [a, b], bad_opposite,
                            lambda _: {"TrL": POINTS["TrL"]}) == {}


def test_caps_expensive_localizations_and_never_averages_raw_points():
    primary = context()
    others = [context(pitch) for pitch in (4, -4, 9, -9, 14, -14)]
    calls = []
    def localize(other):
        calls.append(other)
        return {"Se": POINTS["Se"] + [len(calls) - 1., 0., 0.]}
    recovered = recover_observed(primary, [primary, *others], {}, localize)
    assert len(calls) == MAX_EXTRA_CONTEXTS
    assert recovered["Se"][0] in (0., 1., 2., 3.)


def test_one_observation_or_invalid_coordinate_cannot_confirm():
    primary, a, b = (context(pitch) for pitch in (0, 6, -8))
    assert recover_observed(primary, [a, b], {},
                            lambda other: {"Se": POINTS["Se"]} if other is a else {}) == {}
    assert recover_observed(primary, [a, b], {},
                            lambda other: {"Se": [np.nan, 0, 0]} if other is a else
                            {"Se": POINTS["Se"]}) == {}


def test_primary_ear_measurement_requires_a_distinct_corroborating_view():
    primary, second = context(), context(7)
    existing = {name: POINTS[name] for name in ("Se", "TrR")}
    observed = {"TrL": POINTS["TrL"]}
    for other, found in ((context(.1), observed), (second, {}), (second, {"TrL": POINTS["TrL"] + [0, 15, 0]})):
        assert not recover_observed(primary, [primary, other], existing, lambda _: found,
                                    primary_observations=observed)
    recovered = recover_observed(primary, [primary, second], existing, lambda _: observed,
                                 primary_observations=observed)
    np.testing.assert_equal(recovered["TrL"], observed["TrL"])
