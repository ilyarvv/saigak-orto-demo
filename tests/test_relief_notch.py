"""High-resolution ear relief checks on the public reference head."""
import numpy as np
from scipy.spatial import cKDTree

import saigak_orto.head_registration as registration
from saigak_orto.atlas_pose import pose_candidates
from saigak_orto.face_context import find_face_context
from saigak_orto.geometry import Mesh, snap_to_surface
from saigak_orto.reference_head import matching as ref
from saigak_orto.reference_head.surface import Surface, read_template


def _reference():
    surface = read_template(ref.TEMPLATES_DIR / ref.POSE_TEMPLATE)
    frame = ref.HeadPose(np.eye(3), 1., np.zeros(3), 1., 0.)
    tree = cKDTree(surface.vertices)
    source = surface.vertices[tree.query([-61., .138, -28.635])[1]]
    target = surface.vertices[tree.query([61., .138, -28.635])[1]]
    notch = registration.superior_attachment(surface, frame, surface.vertices, source, "right_tragus")
    assert notch is not None
    return surface, frame, notch, target


def test_bilateral_high_resolution_match_is_on_public_ear():
    surface, frame, notch, target = _reference()
    result = registration.bilateral_relief_notch(
        surface, frame, surface.vertices, notch, target, "right_tragus", "left_tragus")
    assert result is not None
    assert np.linalg.norm(result - [61., .138, -28.635]) < 5
    np.testing.assert_allclose(snap_to_surface(Mesh(surface.vertices, surface.faces), result), result, atol=1e-8)


def test_smoothed_away_target_notch_rejected_with_both_ears_present():
    surface, frame, notch, target = _reference()
    vertices = surface.vertices.copy()
    side = vertices[:, 0] > 50
    # Fill only the small left attachment recess; the rest of the left and
    # right auricles, including broad ridges, remain intact.
    vertices[side, 0] += 4 * np.exp(-.5 * ((vertices[side, 1] - 3.9) / 3) ** 2
                                   - .5 * ((vertices[side, 2] + 29.7) / 3) ** 2)
    altered = Surface(vertices, surface.faces)
    assert registration.bilateral_relief_notch(
        altered, frame, altered.vertices, notch, target, "right_tragus", "left_tragus") is None


def test_missing_inferior_tragal_ridge_rejected():
    surface, frame, notch, target = _reference()
    vertices = surface.vertices.copy()
    side = vertices[:, 0] > 50
    # Remove the anterior ridge *below* the target notch while preserving the
    # conchal hollow, superior auricle, and opposite ear.
    below = ((vertices[:, 1] < target[1]) & (vertices[:, 1] > target[1] - 15)
             & (np.abs(vertices[:, 2] - target[2]) < 14))
    vertices[side & below, 0] = np.minimum(vertices[side & below, 0], target[0] - 3.)
    altered = Surface(vertices, surface.faces)
    assert registration.bilateral_relief_notch(
        altered, frame, altered.vertices, notch, target, "right_tragus", "left_tragus") is None


def test_fit_exposes_separate_fallback_region(monkeypatch):
    surface, _, _, _ = _reference()
    mesh = Mesh(surface.vertices, surface.faces)
    context = find_face_context(mesh, pose_candidates(mesh))[0]
    original = registration.superior_attachment

    def first_detector_abstains_on_left(surface, frame, cloud, match, name):
        return None if name == "left_tragus" else original(surface, frame, cloud, match, name)

    monkeypatch.setattr(registration, "superior_attachment", first_detector_abstains_on_left)
    # Verify routing and the distinct key, independently of whether the
    # matcher accepts this particular fitted orientation of the template.
    calls = []

    def accepted_fine_match(surface, frame, cloud, source, target, source_name,
                            target_name, boundary_indices):
        calls.append((source_name, target_name))
        return target.copy()

    monkeypatch.setattr(registration, "bilateral_relief_notch", accepted_fine_match)
    _, regions, _ = registration.fit_regions(mesh, context)
    assert calls == [("right_tragus", "left_tragus")]
    assert "right_notch" in regions
    assert "left_notch" not in regions
    assert "left_relief_notch" in regions
