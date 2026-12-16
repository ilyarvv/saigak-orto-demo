"""A supported lower fold remains an estimate when another upper fold is observed."""
import numpy as np
import pytest

from saigak_orto import auricular_attachment as auricle
from saigak_orto import ear_support
from saigak_orto.automation import Pose, Suggestion
from saigak_orto.demo import anatomical_phantom
from saigak_orto.geometry import Mesh


def test_two_scales_detect_a_continuous_superior_fold(monkeypatch):
    # A toy transverse trough at row 62 and a conchal hollow posterior to it.
    r, c = np.indices((101, 101))
    hollow = -.08 * np.exp(-.5 * ((r-62)/5)**2 - .5 * ((c-43)/3)**2)
    trough = -.055 * np.exp(-.5 * ((r-62)/2)**2 - .5 * ((c-54)/10)**2)
    monkeypatch.setattr(auricle, "_coarse_bowl", lambda *_: (55, 50, 53))
    monkeypatch.setattr(auricle, "_concha_wall", lambda *_: (58, 52))
    for sigma, shoulder in ((1., 3), (1.5, 5)):
        peak = auricle._upper_transverse_fold(trough + hollow, np.ones(r.shape, bool), r, c, sigma, shoulder)
        assert peak is not None and abs(peak[0] - 62) <= 1
        assert auricle._upper_transverse_fold(np.zeros(r.shape), np.ones(r.shape, bool),
                                              r, c, sigma, shoulder) is None


@pytest.mark.parametrize("cells, expected", [
    ([(62, 51), (61, 52)], True),
    ([(62, 51), (56, 52)], False),    # different upper folds
    ([(53, 51), (54, 51)], False),    # part of the presenting crease
    ([(38, 51), (39, 52)], False),    # inferior feature
    ([(62, 51), None], False),
])
def test_alternative_must_be_superior_distinct_and_repeatable(monkeypatch, cells, expected):
    monkeypatch.setattr(auricle, "_attachment_depth", lambda *_: np.zeros((101, 101)))
    picks = iter(cells)
    monkeypatch.setattr(auricle, "_upper_transverse_fold", lambda *_: next(picks))
    assert bool(auricle.competing_fold_offsets(None, None, 1)) is expected


def test_review_requires_the_same_local_support_at_both_offsets(monkeypatch):
    vertices, faces, reference = anatomical_phantom()
    pose = Pose(np.zeros(3), np.diag([-1., 1., 1.]), 90.)
    proposal = Suggestion(reference, "", orientation=pose.as_dict(), estimated=("TrL",))
    mesh = Mesh(vertices, faces)
    monkeypatch.setattr(ear_support, "competing_fold_offsets",
                        lambda *_: (np.array([0., 0., .10]), np.array([0., 0., .11])))
    for supported, expected in [([True, True, True], ("TrL", "TrR")), ([True, True, False], ("TrL",))]:
        checks = iter(supported)
        monkeypatch.setattr(ear_support, "_observed_attachment", lambda *_: next(checks))
        actual = ear_support.review_ear_support(mesh, proposal, pose_scale=pose.scale)
        assert actual.estimated == expected
        assert actual.points is proposal.points
