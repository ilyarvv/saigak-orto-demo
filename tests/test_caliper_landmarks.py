"""Numerical guards for the offline, unlabeled caliper proposals."""
import unittest

import numpy as np

from saigak_orto.caliper_landmarks import _axes, _outer_brow, _paired_width, _prior, predict_caliper_landmarks
from saigak_orto.geometry import GeometryError, Mesh


class CaliperLandmarkTests(unittest.TestCase):
    def test_width_uses_common_level_and_largest_transverse_span(self):
        # The farthest right vertex is at a different height. A 3D distance
        # between that vertex and the left side would overstate head width.
        q = np.array([[1.0, 0., .5], [.97, .08, .5],
                      [-1.0, .01, .5], [-1.2, .0, .9],
                      [1.1, .0, .9]], dtype=float)
        # Supply enough dense support for the method's explicit minimum.
        rng = np.random.default_rng(3)
        left_cloud = np.tile(q[0], (30, 1)) + rng.normal(0, .002, (30, 3))
        right_cloud = np.tile(q[2], (30, 1)) + rng.normal(0, .002, (30, 3))
        q = np.vstack((left_cloud, right_cloud, q[3:]))
        masks = (np.arange(len(q)) < 30, (np.arange(len(q)) >= 30) & (np.arange(len(q)) < 61))
        left, right = _paired_width(q, masks, 0., np.ones(3))
        self.assertLess(abs(q[left, 2] - q[right, 2]), .105)
        self.assertLess(q[left, 0] - q[right, 0], 2.05)

    def test_orientation_from_section_points_has_patient_left(self):
        axes, se = _axes({"Se": [0., 1., 0.], "TrL": [1., 0., 0.], "TrR": [-1., 0., 0.]})
        np.testing.assert_allclose(axes[:, 0], [1., 0., 0.])
        np.testing.assert_allclose(axes[:, 2], [0., 0., -1.])
        np.testing.assert_allclose(se, [0., 1., 0.])

    def test_frontotemporale_corridor_is_beyond_its_own_eye(self):
        q = np.array([[.20, .8, .1], [.25, .8, .1], [.34, .8, .1],
                      [-.20, .8, .1], [-.25, .8, .1], [-.34, .8, .1]])
        for side, eye in ((1, q[0]), (-1, q[3])):
            target, mask = _outer_brow(q, eye, side, .4, np.ones(3))
            self.assertGreater(side * (target[0] - eye[0]), .08)
            self.assertTrue(np.all(side * (q[mask, 0] - eye[0]) > .08))
            self.assertGreater(target[2], eye[2])

    def test_missing_or_malformed_fit_abstains(self):
        with self.assertRaises(GeometryError):
            _prior({"format": "wrong", "regions": {}})
        mesh = Mesh(np.zeros((500, 3)), np.zeros((1, 3), dtype=int))
        with self.assertRaises(GeometryError):
            predict_caliper_landmarks(mesh, priors={"format": "caliper-population-v1", "regions": {}})


if __name__ == "__main__":
    unittest.main()
