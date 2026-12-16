"""Regression on the registered public CraniumPy template, not on patient labels."""
import numpy as np
from scipy.spatial.transform import Rotation

from saigak_orto.atlas_model import installed_path, predict, read_model
from saigak_orto.geometry import Mesh
from saigak_orto.reference_head.matching import POSE_TEMPLATE, TEMPLATES_DIR
from saigak_orto.reference_head.surface import read_template


def test_relief_coordinate_stays_on_the_visible_facet_in_an_ear_fold():
    from saigak_orto.head_registration import relief_surface_point
    from saigak_orto.reference_head.matching import HeadPose

    # An inner surface has a nearby vertex but the outward-facing ray through
    # the measured (height, depth) falls inside the larger outer triangle.
    mesh = Mesh(np.array([[3., -1., -1.], [3., 2., -1.], [3., -1., 2.],
                          [2., 0., 0.], [2., 0., 1.], [2., 1., 0.]]),
                np.array([[0, 1, 2], [3, 4, 5]]))
    frame = HeadPose(np.eye(3), 1., np.zeros(3), 1., 0.)
    q = np.array([2., .1, .2])
    np.testing.assert_allclose(relief_surface_point(mesh, frame, q, "left_tragus", 2.), [3., .1, .2])
    assert relief_surface_point(mesh, frame, q, "left_tragus", .5) is None
    assert relief_surface_point(mesh, frame, np.array([3., 2., 2.]), "left_tragus", 4.) is None


def test_registration_samples_are_independent_of_stl_record_order():
    from scipy.spatial import cKDTree
    from saigak_orto.reference_head.matching import sample_scan_surface
    from saigak_orto.reference_head.surface import Surface

    vertices = np.array([[1., 2., 5.], [5., -3., 2.], [6., 1., 4.], [-2., 8., 3.]])
    mesh = Surface(vertices, np.array([[0, 1, 2], [0, 2, 3]]))
    reordered = Surface(vertices, np.array([[2, 3, 0], [2, 0, 1]]))
    for clustered in (False, True):
        a, normals = sample_scan_surface(mesh, 150, for_registration=clustered)
        b, other_normals = sample_scan_surface(reordered, 150, for_registration=clustered)
        distance, nearest = cKDTree(a).query(b)
        assert a.shape == b.shape and distance.max() < 1e-9
        if clustered:
            np.testing.assert_allclose(normals[nearest], other_normals, atol=1e-12)


def test_all_protocol_points_on_rotated_reference_head():
    source = read_template(TEMPLATES_DIR / POSE_TEMPLATE)
    frame = Rotation.from_rotvec([.71, -.48, .37]).as_matrix()
    offset = np.array([130., 48., -71.])
    mesh = Mesh(source.vertices @ frame.T + offset, source.faces)
    # REFERENCE_TRIANGLE in upstream registration/rigid.py (millimetres).
    reference = {"Se": [0., -.275124, 57.270623],
                 "TrL": [61., .137562, -28.635312],
                 "TrR": [-61., .137562, -28.635312]}
    proposal = predict(mesh, read_model(installed_path()))
    assert proposal.face_anchors and set(proposal.points) == set(reference), proposal.reason
    for name, target in reference.items():
        error = np.linalg.norm(proposal.points[name] - (target @ frame.T + offset))
        assert error < 8., (name, error)
