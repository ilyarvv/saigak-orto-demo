"""Contract checks for the read-only stability report."""
import numpy as np

from saigak_orto.geometry import Mesh
from tools.check_stability import _drift, _variant, summarize


def test_noise_seed_is_repeatable_and_does_not_mutate_source():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    mesh = Mesh(vertices.copy(), np.array([[0, 1, 2]]))
    first, _ = _variant(mesh, "noise", 123, .1)
    second, _ = _variant(mesh, "noise", 123, .1)
    np.testing.assert_array_equal(first.vertices, second.vertices)
    np.testing.assert_array_equal(mesh.vertices, vertices)
    assert not np.array_equal(first.vertices, vertices)


def test_drift_undoes_rigid_transform_and_marks_unpaired_refusals():
    point = np.array([2., 3., 4.])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    offset = np.array([7., -5., 6.])
    base = {"status": "ok", "values": {"CVA_mm": 3.}, "points": {"Se": point}}
    moved = {"status": "ok", "values": {"CVA_mm": 3.2},
             "points": {"Se": point @ rotation.T + offset}}
    result = _drift(base, moved, (rotation, offset))
    assert abs(result["metric"]["CVA_mm"] - .2) < 1e-12
    assert result["landmark"]["Se"] < 1e-12
    assert _drift(base, {"status": "geometry_rejected"}, None) is None


def test_summary_counts_each_refusal_in_denominator():
    ok = {"status": "ok", "values": {"CVA_mm": 1.}, "points": {"Se": np.zeros(3)}}
    refusal = {"status": "geometry_rejected", "reason": "open contour"}
    rows = [{"scan_id": "scan-a", "runs": {"original": {"seconds": 1., "modes": {
        "level3": ok, "above": refusal, "through": ok, "supraaural": refusal}}}}]
    report = summarize(rows, {"atlas_id": "test"}, [], 42, [], 1.)
    assert report["summary"]["original"]["modes"]["above"]["refusal_fraction"] == 1.
    assert report["summary"]["original"]["modes"]["level3"]["refusal_fraction"] == 0.
    assert report["summary"]["original"]["modes"]["above"]["reasons"] == {"open contour": 1}
