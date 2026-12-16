"""Analytical fixtures validate geometry independently of the UI and classifier."""
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from saigak_orto.geometry import (
    GeometryError, Mesh, anatomical_frame, asymmetry_category, load_stl,
    measure, measure_supraaural, snap_to_surface,
)


def box_mesh():
    vertices = np.array([[-2, -3, -5], [2, -3, -5], [2, 3, -5], [-2, 3, -5],
                         [-2, -3, 1], [2, -3, 1], [2, 3, 1], [-2, 3, 1]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                      [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                      [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return Mesh(vertices, faces)


POINTS = {"Se": [0, 3, 0], "TrL": [2, 0, 0], "TrR": [-2, 0, 0]}


def binary_stl(mesh):
    # Include a deceptive binary header and nonzero attribute bytes.
    records = [struct.pack("<12fH", 0, 0, 0, *mesh.vertices[f].flatten(), 7) for f in mesh.faces]
    return b"solid binary".ljust(80, b"\0") + struct.pack("<I", len(records)) + b"".join(records)


class GeometryTests(unittest.TestCase):
    def test_caliper_uses_actual_3d_endpoints_and_short_diagonal(self):
        from scipy.spatial.transform import Rotation

        mesh = box_mesh()
        marks = {"AboveEarL": [2, 0, -2], "AboveEarR": [-2, 0, -2],
                 "Glabella": [0, 3, -1], "Opisthocranion": [0, -3, -1],
                 "FrontotemporaleL": [1, 3, -1], "FrontotemporaleR": [-1, 3, -2],
                 "LambdoidL": [2, -2, -4], "LambdoidR": [-1, -3, -1]}
        d1, d2 = np.sqrt(40), np.sqrt(38)
        for rotation, offset, unit in ((np.eye(3), 0, 1), (Rotation.from_rotvec([1., -.3, .7]).as_matrix(), [3., 14., -7.], 10)):
            moved = Mesh(mesh.vertices @ rotation.T + offset, mesh.faces)
            moved_marks = {key: point @ rotation.T + offset for key, point in marks.items()}
            result = measure_supraaural(moved, unit, moved_marks)
            expected = {"length_mm": 6 * unit, "width_mm": 4 * unit, "CI_pct": 100 * 4 / 6,
                        "diagonal_1_mm": d1 * unit, "diagonal_2_mm": d2 * unit,
                        "CVA_mm": (d1 - d2) * unit, "CVAI_pct": 100 * (d1 - d2) / d2}
            self.assertEqual(set(result.values), set(expected))
            for key, value in expected.items():
                self.assertAlmostEqual(result.values[key], value)
            np.testing.assert_allclose(result.chords["diagonal_1"], [moved_marks["LambdoidR"], moved_marks["FrontotemporaleL"]])
        for invalid in ({"LambdoidR": marks["FrontotemporaleR"]}, {"LambdoidR": [0, 0, 0]},
                        {"AboveEarL": marks["AboveEarR"]}, {"FrontotemporaleL": [-1.5, 3, -1]}):
            with self.subTest(invalid=invalid), self.assertRaises(GeometryError):
                measure_supraaural(mesh, 1, marks | invalid)

    def test_audit_records_unreadable_and_invalid_inputs_without_patient_filenames(self):
        from saigak_orto.benchmark import landmark_audit

        with tempfile.TemporaryDirectory() as directory:
            invalid = Path(directory) / "invalid.stl"
            invalid.write_bytes(b"empty")
            rows = landmark_audit([Path(directory) / "absent.stl", invalid], None)
        self.assertEqual(rows[0], {"input_index": 1, "status": "read_failed"})
        self.assertEqual(rows[1]["status"], "load_failed")
        self.assertRegex(rows[1]["scan_id"], r"^scan-[0-9a-f]{12}$")

    def test_stability_benchmark_reexports_the_same_physical_triangles(self):
        from scipy.spatial.transform import Rotation
        from saigak_orto.benchmark import reexport

        mesh = box_mesh()
        rotation = Rotation.from_euler("xyz", [-74, 107, 21], degrees=True).as_matrix()
        offset = np.array([47., -72., 116.])
        other = reexport(mesh, rotation, offset)
        restored = np.rint((other.vertices - offset) @ rotation).astype(int)

        def facets(points, faces):
            return {tuple(sorted(tuple(v) for v in points[face])) for face in faces}

        self.assertEqual(facets(restored, other.faces), facets(mesh.vertices, mesh.faces))
        self.assertIsNone(other.boundary_indices)

    def test_protocol_analytical_box(self):
        measurement = measure(box_mesh(), POINTS, 10)
        self.assertAlmostEqual(measurement.height, 5)
        np.testing.assert_allclose(measurement.frame.superior, [0, 0, -1])
        np.testing.assert_allclose(measurement.center, [0, 0, -1.5])
        expected = {"length_mm": 60, "width_mm": 40, "CI_pct": 200 / 3,
                    "diagonal_1_mm": 40 * np.sqrt(3), "diagonal_2_mm": 40 * np.sqrt(3),
                    "CVA_mm": 0, "CVAI_pct": 0, "section_perimeter_mm": 200}
        for key, value in expected.items():
            self.assertAlmostEqual(measurement.values[key], value, places=10)
        np.testing.assert_array_equal(measurement.contour[0], measurement.contour[-1])
        # D1 runs anterior-left; D2 runs anterior-right.
        self.assertGreater(measurement.chords["diagonal_1"][1, 0], 0)
        self.assertLess(measurement.chords["diagonal_2"][1, 0], 0)

    def test_rotation_translation_and_units(self):
        mesh = box_mesh()
        angle = .63
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        offset = np.array([14, -28, 33])
        moved = Mesh((mesh.vertices @ rotation.T) * 3 + offset, mesh.faces)
        points = {k: np.array(v) @ rotation.T * 3 + offset for k, v in POINTS.items()}
        original = measure(mesh, POINTS, 10)
        changed = measure(moved, points, 10 / 3)
        for key in original.values:
            self.assertAlmostEqual(original.values[key], changed.values[key], places=9)

    def test_unequal_diagonals_and_cvai_denominator(self):
        mesh = box_mesh()
        angle = np.pi / 12
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        mesh = Mesh(mesh.vertices @ rotation.T, mesh.faces)
        points = {"Se": [0, 3 / np.cos(angle), 0], "TrL": [2 / np.cos(angle), 0, 0], "TrR": [-2 / np.cos(angle), 0, 0]}
        result = measure(mesh, points, 1).values
        expected_d1 = 4 / np.cos(np.pi / 4)
        expected_d2 = 6 / np.cos(np.pi / 12)
        self.assertAlmostEqual(result["diagonal_1_mm"], expected_d1)
        self.assertAlmostEqual(result["diagonal_2_mm"], expected_d2)
        self.assertAlmostEqual(result["CVA_mm"], expected_d2 - expected_d1)
        self.assertAlmostEqual(result["CVAI_pct"], 100 * (expected_d2 - expected_d1) / expected_d2)

    def test_nested_contours_rejected(self):
        outer = box_mesh()
        inner = outer.vertices.copy()
        inner[:, :2] *= .5
        mesh = Mesh(np.vstack((outer.vertices, inner)), np.vstack((outer.faces, outer.faces + 8)))
        with self.assertRaisesRegex(GeometryError, "ровно один"):
            measure(mesh, POINTS, 1)

    def test_closest_surface_interior(self):
        np.testing.assert_allclose(snap_to_surface(box_mesh(), [0, 0, 3]), [0, 0, 1])

    def test_landmark_inside_expanded_face_bounds_but_too_far_from_edge(self):
        mesh = box_mesh()
        shift = 0.8 * mesh.diagonal * 1e-5
        with self.assertRaisesRegex(GeometryError, "Se находится вне основной"):
            measure(mesh, {**POINTS, "Se": [2 + shift, 3 + shift, 0]}, 1)

    def test_open_section_rejected(self):
        mesh = box_mesh()
        mesh = Mesh(mesh.vertices, np.delete(mesh.faces, 4, axis=0))
        with self.assertRaisesRegex(GeometryError, "разрыв"):
            measure(mesh, POINTS, 1)

    def test_landmarks_and_scale_rejected(self):
        for scale in [0, -1, np.nan, np.inf]:
            with self.assertRaises(GeometryError):
                measure(box_mesh(), POINTS, scale)
        with self.assertRaises(GeometryError):
            anatomical_frame({"Se": [0, 0, 0], "TrL": [1, 0, 0], "TrR": [-1, 0, 0]})
        with self.assertRaisesRegex(GeometryError, "вне основной"):
            measure(box_mesh(), {**POINTS, "Se": [0, 30, 0]}, 1)

    def test_threshold_boundaries(self):
        self.assertEqual(asymmetry_category(3.499), "Ниже порога шкалы")
        for value, label in [(3.5, "Лёгкая"), (6.25, "Умеренная"), (8.75, "Тяжёлая"), (11, "Очень тяжёлая")]:
            self.assertEqual(asymmetry_category(value), label)

    def test_binary_loader_and_main_component(self):
        original = box_mesh()
        # A separate tiny fragment and duplicate triangle must be diagnosed.
        vertices = np.vstack((original.vertices, [[20, 0, 0], [20.1, 0, 0], [20, .1, 0]]))
        faces = np.vstack((original.faces, [[8, 9, 10]], original.faces[0]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.stl"
            path.write_bytes(binary_stl(Mesh(vertices, faces)))
            loaded = load_stl(path)
        self.assertEqual(len(loaded.faces), 12)
        self.assertEqual(len(loaded.vertices), 8)
        self.assertEqual(len(loaded.sha256), 64)
        self.assertTrue(any("повторных" in w for w in loaded.warnings))
        self.assertTrue(any("поверхностей: 2" in w for w in loaded.warnings))
        self.assertFalse(any("граничных" in w for w in loaded.warnings))

    def test_ascii_and_invalid_stl(self):
        valid = b"solid fixture\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid fixture\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.stl"
            path.write_bytes(valid)
            loaded = load_stl(path)
            self.assertEqual(len(loaded.faces), 1)
            self.assertTrue(any("граничных" in w for w in loaded.warnings))
            for invalid in [valid.replace(b"endfacet", b""), valid.replace(b"vertex 1", b"vertex nan"), b"", binary_stl(box_mesh())[:-1]]:
                path.write_bytes(invalid)
                with self.assertRaises(GeometryError):
                    load_stl(path)


if __name__ == "__main__":
    unittest.main()
