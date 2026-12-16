"""Hidden-ear recovery uses observed triangles on the public reference head."""
import numpy as np
import pytest

from saigak_orto.atlas_pose import pose_candidates
from saigak_orto.context_targets import localize_targets, recover_visible_notches
from saigak_orto.face_context import find_face_context
from saigak_orto.geometry import Mesh, snap_to_surface
from saigak_orto.head_registration import fit_regions
from saigak_orto.reference_head import matching as ref
from saigak_orto.reference_head.surface import read_template


@pytest.fixture(scope="module")
def public_ear():
    source = read_template(ref.TEMPLATES_DIR / ref.POSE_TEMPLATE)
    mesh = Mesh(source.vertices, source.faces)
    context = find_face_context(mesh, pose_candidates(mesh))[0]
    pose, regions, _ = fit_regions(mesh, context)
    anchors = dict(context.anchors)
    anchors.update({"ear_region_" + side: regions[side] for side in ("left", "right")})
    points, _ = localize_targets(mesh, pose, anchors)
    return mesh, pose, anchors, points


def test_hidden_only_recovery_returns_exact_observed_triangle(public_ear):
    mesh, pose, anchors, points = public_ear
    hidden = points["TrL"] - 4 * pose.axes[:, 0]
    found = recover_visible_notches(mesh, pose, anchors, {"TrL": hidden})
    assert set(found) == {"TrL"}
    assert np.linalg.norm(found["TrL"] - snap_to_surface(mesh, found["TrL"])) < 1e-5
    assert np.linalg.norm(found["TrL"] - [61., .138, -28.635]) < 8
    assert recover_visible_notches(mesh, pose, anchors, {}) == {}


def test_far_or_missing_auricular_relief_abstains(public_ear):
    mesh, pose, anchors, points = public_ear
    far = points["TrL"] - .20 * pose.scale * pose.axes[:, 0]
    assert recover_visible_notches(mesh, pose, anchors, {"TrL": far}) == {}
    vertices = mesh.vertices.copy()
    ear = ((vertices[:, 0] > 45) & (np.abs(vertices[:, 1]) < 35) &
           (np.abs(vertices[:, 2] + 29) < 36))
    vertices[ear, 0] = 60
    flat = Mesh(vertices, mesh.faces)
    near = points["TrL"] - 4 * pose.axes[:, 0]
    assert recover_visible_notches(flat, pose, anchors, {"TrL": near}) == {}
