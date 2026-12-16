"""Known synthetic geometry checks, not clinical validation on patient data."""
from pathlib import Path
import json

import numpy as np
import pytest

from saigak_orto.demo import (CASES, anatomical_phantom, compare_auto_models,
                              is_teaching_mesh, make_auto_case, make_case)
from saigak_orto.geometry import LANDMARKS, load_stl


def test_auto_phantom_has_explicit_root_and_upper_anterior_ear_reference(tmp_path):
    vertices, faces, points, anchors = anatomical_phantom(return_anchors=True)
    assert set(points) == set(LANDMARKS)
    assert set(anchors) == {'NoseTip', 'Glabella', 'OrbL', 'OrbR', 'BrowL', 'BrowR',
                            'ConchaL', 'ConchaR', 'TragusBumpL', 'TragusBumpR'}
    # Root is the prescribed midline valley between tip and forehead, in mm.
    np.testing.assert_allclose(points['Se'], [0., 77., -4.], atol=1e-12)
    np.testing.assert_allclose(anchors['NoseTip'], [0., 103., -31.], atol=1e-12)
    np.testing.assert_allclose(anchors['Glabella'], [0., 90., 17.], atol=1e-12)
    midline = vertices[(np.abs(vertices[:, 0]) < 1e-10) & (vertices[:, 1] > 50)]
    root_neighbours = midline[np.abs(midline[:, 2] + 4.) < 5.]
    assert np.all(root_neighbours[:, 1] >= points['Se'][1] - 1e-10)
    assert vertices[:, 1].max() > points['Se'][1] + 20.
    for name, side in [('TrL', -1), ('TrR', 1)]:
        p = points[name]
        assert side * p[0] > 65
        assert p[1] == pytest.approx(6.)
        assert p[2] == pytest.approx(-13.)
        assert side * anchors['Orb' + name[-1]][0] == pytest.approx(27.)
        assert anchors['Orb' + name[-1]][2] == pytest.approx(-12.)
        assert anchors['Brow' + name[-1]][2] == pytest.approx(7.)
        assert anchors['Brow' + name[-1]][1] > anchors['Orb' + name[-1]][1] + 10.
        assert p[1] > anchors['Concha' + name[-1]][1] + 8.
        assert p[2] > anchors['TragusBump' + name[-1]][2] + 1.5
        assert side * p[0] < side * anchors['TragusBump' + name[-1]][0] - 1.
        # The prescribed tragus is distinct from the helix's global extremum,
        # including the pronounced-detail variant where it projects strongly.
        assert side * p[0] < np.max(side * vertices[:, 0]) - .5
    # Independent reference vertices survive writing/reading a raw binary STL.
    path, reference = make_auto_case(tmp_path)
    assert is_teaching_mesh(path)
    mesh = load_stl(path)
    for name, point in {**reference, **anchors}.items():
        assert np.min(np.linalg.norm(mesh.vertices - point, axis=1)) < 1e-4
        if name in reference:
            np.testing.assert_array_equal(point, points[name])
    assert mesh.boundary_indices is None
    assert len(mesh.faces) == len(faces)


def test_orbital_hollows_and_tragion_notches_are_surface_relief():
    vertices, _, points, anchors = anatomical_phantom(return_anchors=True)
    for side, suffix in ((1, 'R'), (-1, 'L')):
        orbit = anchors['Orb' + suffix]
        orbit_row = vertices[np.isclose(vertices[:, 2], orbit[2]) & (vertices[:, 1] > 0)]
        inner = orbit_row[np.argmin(np.abs(orbit_row[:, 0] - side * 12.))]
        assert inner[1] > orbit[1] + 10.
        # The upper tragion notch is depressed relative to the neighbouring
        # lateral surface along an anterior vertical trace at y ~= 6 mm.
        trace = vertices[(side * vertices[:, 0] > 65.) &
                         (np.abs(vertices[:, 1] - points['Tr' + suffix][1]) < .1)]
        def at_height(height):
            return trace[np.argmin(np.abs(trace[:, 2] - height))]
        below, notch, above = (at_height(z) for z in (-14.2, -13., -12.))
        chord = side * (below[0] + (above[0] - below[0]) *
                        (notch[2] - below[2]) / (above[2] - below[2]))
        assert side * notch[0] < chord - .5


def test_phantom_is_closed_oriented_and_variants_keep_independent_truth():
    for variation, asymmetry in [(-1., 0.), (0., 0.), (1., 0.), (.4, 2.)]:
        v, f, p, anchors = anatomical_phantom(variation=variation, asymmetry=asymmetry,
                                               resolution=90, return_anchors=True)
        assert np.isfinite(v).all()
        edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert np.all(counts == 2)
        triangles = v[f]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        assert np.min(np.linalg.norm(normal, axis=1)) > 0
        # Closed signed volume must be positive for outward winding.
        assert np.einsum('ij,ij->', triangles[:, 0], normal) / 6 > 0
        for point in {**p, **anchors}.values():
            assert np.min(np.linalg.norm(v - point, axis=1)) < 1e-9
    _, _, _, subtle = anatomical_phantom(detail=False, return_anchors=True)
    assert subtle['ConchaR'][1] == pytest.approx(-7.)
    assert subtle['ConchaL'][1] == pytest.approx(-7.)


def test_three_original_named_demos_are_preserved(tmp_path):
    assert set(CASES) == {'normal', 'asymmetry', 'rejected'}
    for case in CASES:
        path, points = make_case(tmp_path, case)
        assert path.name == CASES[case][0] + '.stl'
        assert set(points) == set(LANDMARKS)
        assert is_teaching_mesh(path)


def test_full_synthetic_comparison_reports_coverage_and_millimetres(tmp_path):
    from saigak_orto import atlas_model
    model_path = Path(atlas_model.__file__).with_name('models') / 'surface-atlas-v3.npz'
    report = compare_auto_models(tmp_path, model_path)
    assert report['synthetic'] is True
    assert len(report['rows']) == 7
    assert report['atlas']['possible'] == report['legacy']['possible'] == 21
    assert report['by_designed_detail']['subtle']['atlas']['possible'] == 3
    assert {row['designed_tragus_detail'] for row in report['rows']} == {'pronounced', 'subtle'}
    assert json.loads((tmp_path / 'anatomical-comparison.json').read_text(encoding='utf-8')) == report
    for row in report['rows']:
        assert (tmp_path / row['stl']).is_file()
        # A swapped ear or an upside-down head can still yield three finite coordinates.
        # This bound is a synthetic geometry regression check in millimetres.
        assert row['atlas']['coverage'] == 3
        assert max(row['atlas']['errors_mm'].values()) < 15, row
        assert row['mm_per_unit'] in (1., 1000.)
        for algorithm in ('legacy', 'atlas'):
            output = row[algorithm]
            assert output['coverage'] == len(output['errors_mm'])
            assert set(output['errors_mm']) | set(output['missing']) == set(LANDMARKS)
            assert all(np.isfinite(value) and value >= 0 for value in output['errors_mm'].values())
