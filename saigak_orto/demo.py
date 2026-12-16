"""Generate labeled synthetic teaching meshes and reproducible smoke inputs."""

import argparse
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np


CASES = {
    "normal": ("demo-normal", "Пригодный скан"),
    "asymmetry": ("demo-asymmetry", "Выраженная асимметрия"),
    "rejected": ("demo-rejected", "Разрыв контура"),
}
SYNTHETIC_HEADER = b"Saigak-Orto SYNTHETIC TEACHING SURFACE"


def phantom(*, asymmetry=0.0, variation=0.0, open_section=False):
    """Create a head-like teaching surface, with a true Level 0 ring at z=0."""
    azimuth = np.arange(96) * (2 * np.pi / 96)
    latitudes = np.arange(-24, 25) * (np.pi / 50)
    rings = []
    rx, ry = 69 + 2 * variation, 83 + 3 * variation
    for latitude in latitudes:
        radius = np.cos(latitude)
        z = np.sin(latitude) * (94 if latitude >= 0 else 76)
        neck = 1 - 0.67 * np.clip((-z - 13) / 58, 0, 1) ** 1.5
        y = np.sin(azimuth) * ry * radius * neck
        x = np.cos(azimuth) * rx * radius * neck
        nose = 32 * np.exp(-((z + 24) / 13) ** 2 - ((azimuth - np.pi / 2) / 0.23) ** 2)
        ear = 3.2 * np.exp(-(z / 8) ** 2 - (np.sin(azimuth) / 0.13) ** 2)
        x += np.sign(x) * ear
        y += nose
        x += asymmetry * np.clip(z / 23, 0, 1) * y
        rings.append(np.column_stack((x, y, np.full(len(azimuth), z))))

    vertices = np.vstack([*rings, [[0, 0, -76], [0, 0, 94]]])
    faces = []
    size = len(azimuth)
    for ring in range(len(rings) - 1):
        for corner in range(size):
            if open_section and 20 < rings[ring][0, 2] < 35 and 8 < corner < 19:
                continue
            a = ring * size + corner
            b = ring * size + (corner + 1) % size
            faces.extend([(a, b, a + size), (b, b + size, a + size)])
    bottom, top = len(vertices) - 2, len(vertices) - 1
    last_ring = (len(rings) - 1) * size
    for corner in range(size):
        following = (corner + 1) % size
        faces.extend([(bottom, following, corner), (top, last_ring + corner, last_ring + following)])
    points = {key: rings[24][index].astype(np.float32).astype(float)
              for key, index in (("Se", 24), ("TrL", 48), ("TrR", 0))}
    return vertices, np.asarray(faces), points


def anatomical_phantom(*, variation=0.0, asymmetry=0.0, resolution=180,
                       detail=True, return_anchors=False):
    """Return a synthetic millimetre head and independent analytic landmarks.

    This surface illustrates the geometric distinction between a nasal root,
    a nasal tip, bilateral orbital hollows, and an ear's anterior attachment.
    It is not a patient model or a validation dataset. The frontal profile has
    a prescribed minimum at Se; each ear has a helix, conchal depression,
    anterior tragus bump, and a distinct superior tragion notch.
    Landmarks are evaluated from the generating surface, never from a detector.
    Positive raw x is patient right; positive y is anterior and z superior.
    ``detail=False`` retains the earlier subtle 3.7 mm tragus/3.5 mm concha,
    to exercise ambiguity as well as the default pronounced compact relief.
    Existing named teaching cases deliberately keep their original geometry.
    ``return_anchors=True`` appends a fourth return value: independently
    evaluated named surface features in native millimetres. These coordinates
    never enter landmark inference.
    """
    from scipy.interpolate import PchipInterpolator

    if (not np.isfinite(variation) or not np.isfinite(asymmetry) or
            abs(variation) > 2 or abs(asymmetry) > 5 or resolution < 72):
        raise ValueError("Use |variation| <= 2, |asymmetry| <= 5 and resolution >= 72")
    rx, ry, rz = 69.0 + 2.0 * variation, 83.0 + 2.5 * variation, 96.0 + variation
    if min(rx, ry, rz) <= 0:
        raise ValueError("Synthetic head dimensions must be positive")
    root_z = -4.0 + variation
    ear_z = -13.0 + .6 * variation
    ear_front = 6.0 + variation
    lower = -80.0
    # Shape-preserving interpolation gives an exact local profile minimum at
    # the root node, with a nose tip below and a forehead bulge above it.
    profile = PchipInterpolator(
        [lower, -47., -31., root_z, 17., 48., 75., rz],
        [22., 52., 103. + variation, 77. + .5 * variation,
         87. + .5 * variation, 75., 49., 0.],
    )

    def radii(z):
        radial = np.sqrt(np.maximum(0., 1 - (z / rz) ** 2))
        neck = 1 - .23 * np.clip((-z - 17) / 45, 0, 1) ** 1.5
        return rx * radial * neck, ry * radial * neck

    def ear_relief(y, z, side):
        center_y = -10.0 + variation + side * asymmetry
        center_z = -17.0 + .6 * variation
        r2 = ((y - center_y) / 12.) ** 2 + ((z - center_z) / 20.) ** 2
        bulk = 12.0 * np.exp(-r2)
        helix = 3.0 * np.exp(-((np.sqrt(r2) - .72) / .19) ** 2)
        concha_depth, concha_offset, tragus_height = (6., 7., 7.5) if detail else (3.5, 3., 3.7)
        concha = concha_depth * np.exp(-((y - center_y - concha_offset) / 5.) ** 2 - ((z - center_z - 2) / 9.) ** 2)
        tragus_y = ear_front + side * asymmetry
        tragus = tragus_height * np.exp(-((y - tragus_y) / 3.2) ** 2 - ((z - ear_z + 2.) / 4.5) ** 2)
        notch = (1.2 if detail else 0.5) * np.exp(-((y - tragus_y) / 2.6) ** 2 - ((z - ear_z) / .7) ** 2)
        return bulk + helix - concha + tragus - notch

    def surface(phi, z):
        xx, yy = radii(z)
        x = xx * np.sin(phi)
        y = yy * np.cos(phi)
        front = np.exp(-(np.arctan2(np.sin(phi), np.cos(phi)) / .31) ** 2)
        y += front * (profile(z) - yy)
        # These paired concavities are lateral to the midline profile, so the
        # exact Se valley and nasal-tip node remain independently prescribed.
        orbital_gate = 1. - np.exp(-(np.abs(x) / 13.) ** 4)
        orbital_band = np.exp(-((np.abs(x) - 27.) / 10.) ** 2)
        orbit = -8.0 * np.exp(-((z + 12.) / 9.) ** 2)
        brow = 5.5 * np.exp(-((z - 7.) / 6.) ** 2)
        y += orbital_gate * orbital_band * (orbit + brow)
        y += 3.0 * np.exp(-(x / 10.) ** 2 - ((z - 17.) / 8.) ** 2) * np.clip(z / 7., 0, 1) ** 2
        side = np.where(x >= 0, 1., -1.)
        lateral = np.clip(np.abs(np.sin(phi)), 0, 1) ** 12
        x += side * lateral * ear_relief(y, z, side)
        x += asymmetry * .04 * np.clip(z / 50, 0, 1) * y
        return np.stack((x, y, np.broadcast_to(z, np.shape(x))), axis=-1)

    # Include the defining heights and angles, so analytic points are also
    # represented by vertices rather than merely lying on a smooth idealization.
    heights = np.unique(np.r_[np.linspace(lower, rz - .4, int(resolution * .72)),
                              root_z, -31., 17., -12., 7., ear_z, ear_z - 2.,
                              -15. + .6 * variation])
    _, ear_radius_y = radii(ear_z)
    phis = [np.arccos((ear_front + side * asymmetry) / ear_radius_y) * side for side in (1, -1)]
    def frontal_angle(x, z):
        return np.arcsin(x / radii(z)[0])

    orbit_phis = [frontal_angle(side * 27., z) for side in (1, -1) for z in (-12., 7.)]
    bump_phis = [np.arccos((ear_front + side * asymmetry) / radii(ear_z - 2.)[1]) * side
                 for side in (1, -1)]
    concha_z = -15. + .6 * variation
    concha_y = -10. + variation + (7. if detail else 3.)
    concha_phis = [np.arccos((concha_y + side * asymmetry) / radii(concha_z)[1]) * side
                   for side in (1, -1)]
    angles = np.unique(np.r_[np.linspace(-np.pi, np.pi, resolution, endpoint=False), 0.,
                             phis, orbit_phis, bump_phis, concha_phis])
    angle_grid, height_grid = np.meshgrid(angles, heights)
    rings = surface(angle_grid, height_grid)
    vertices = np.vstack((rings.reshape(-1, 3), [[0., 0., lower], [0., 0., rz]]))
    faces = []
    width = len(angles)
    for row in range(len(heights) - 1):
        for col in range(width):
            a = row * width + col
            b = row * width + (col + 1) % width
            faces.extend(((a, b, a + width), (b, b + width, a + width)))
    last = (len(heights) - 1) * width
    for col in range(width):
        nxt = (col + 1) % width
        faces.extend(((len(vertices) - 2, nxt, col), (len(vertices) - 1, last + col, last + nxt)))
    points = {"Se": surface(np.asarray(0.), np.asarray(root_z))}
    for name, phi in zip(("TrR", "TrL"), phis):
        points[name] = surface(np.asarray(phi), np.asarray(ear_z))
    result = vertices, np.asarray(faces, dtype=np.int64)[:, [0, 2, 1]], points
    if not return_anchors:
        return result
    anchors = {
        "NoseTip": surface(np.asarray(0.), np.asarray(-31.)),
        "Glabella": surface(np.asarray(0.), np.asarray(17.)),
    }
    for side, suffix in ((1, "R"), (-1, "L")):
        anchors["Orb" + suffix] = surface(np.asarray(frontal_angle(side * 27., -12.)), np.asarray(-12.))
        anchors["Brow" + suffix] = surface(np.asarray(frontal_angle(side * 27., 7.)), np.asarray(7.))
        anchors["Concha" + suffix] = surface(np.asarray(concha_phis[0 if side == 1 else 1]), np.asarray(concha_z))
        anchors["TragusBump" + suffix] = surface(np.asarray(bump_phis[0 if side == 1 else 1]), np.asarray(ear_z - 2.))
    return *result, anchors


def make_auto_case(directory):
    """Write an unlabeled-for-inference STL; return separate mm reference points."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "demo-auto-anatomical.stl"
    vertices, faces, points = anatomical_phantom()
    write_stl(path, vertices, faces)
    return path, points


def compare_auto_models(directory, model_path):
    """Compare full raw-STL inference to analytic truth on synthetic variants.

    ``model_path`` names an explicitly supplied locally trusted NPZ. The
    algorithms receive only a freshly loaded STL; the reference points never
    enter inference. Output distances are millimetres, including the scanner
    unit variant. Coverage is reported alongside error so abstentions cannot
    disappear into an average over successful points. This is a reproducible
    technical demonstration, with no patient-performance interpretation.
    """
    from .automation import load_model, suggest
    from .atlas_model import predict_v3
    from .geometry import LANDMARKS, load_stl

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = load_model(model_path)
    angle = .67
    yaw = np.array([[np.cos(angle), -np.sin(angle), 0.],
                    [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    tilt = np.array([[1., 0., 0.], [0., np.cos(.38), -np.sin(.38)],
                     [0., np.sin(.38), np.cos(.38)]])
    variants = (
        ("baseline", 0., 0., np.eye(3), np.zeros(3), 1., True),
        ("smaller", -1., 0., np.eye(3), np.zeros(3), 1., True),
        ("larger", 1., 0., np.eye(3), np.zeros(3), 1., True),
        ("asymmetric", .4, 2., np.eye(3), np.zeros(3), 1., True),
        ("posed", 0., 0., yaw @ tilt, np.array([210., -70., 43.]), 1., True),
        ("scanner-metres", 0., 0., yaw @ tilt, np.array([.21, -.07, .043]), .001, True),
        ("subtle-ear", 0., 0., np.eye(3), np.zeros(3), 1., False),
    )
    rows = []
    for case, variation, asymmetry, rotation, translation, raw_per_mm, detail in variants:
        vertices, faces, truth = anatomical_phantom(variation=variation, asymmetry=asymmetry, detail=detail)
        vertices = vertices @ rotation.T * raw_per_mm + translation
        truth = {name: point @ rotation.T * raw_per_mm + translation for name, point in truth.items()}
        path = directory / f"anatomical-{case}.stl"
        write_stl(path, vertices, faces)
        mesh = load_stl(path)
        row = {"case": case, "stl": path.name, "mm_per_unit": 1. / raw_per_mm,
               "designed_tragus_detail": "pronounced" if detail else "subtle"}
        for algorithm, proposal in (("legacy", suggest(mesh)), ("atlas_v3", predict_v3(mesh, model)),
                                    ("atlas", suggest(mesh, model))):
            errors = {name: float(np.linalg.norm(proposal.points[name] - truth[name]) / raw_per_mm)
                      for name in LANDMARKS if name in proposal.points}
            row[algorithm] = {
                "version": proposal.version, "coverage": len(errors),
                "missing": [name for name in LANDMARKS if name not in errors],
                "errors_mm": errors, "reason": proposal.reason,
            }
        rows.append(row)
    report = {
        "synthetic": True, "scope": "Technical synthetic comparison; not clinical accuracy.",
        "model": str(Path(model_path).resolve()), "rows": rows,
    }
    for algorithm in ("legacy", "atlas_v3", "atlas"):
        errors = [error for row in rows for error in row[algorithm]["errors_mm"].values()]
        report[algorithm] = {
            "detected": len(errors), "possible": len(LANDMARKS) * len(rows),
            "complete_cases": sum(row[algorithm]["coverage"] == 3 for row in rows),
            "mean_returned_error_mm": float(np.mean(errors)) if errors else None,
            "maximum_returned_error_mm": max(errors) if errors else None,
        }
    report["by_designed_detail"] = {}
    for detail in ("pronounced", "subtle"):
        selected = [row for row in rows if row["designed_tragus_detail"] == detail]
        report["by_designed_detail"][detail] = {}
        for algorithm in ("legacy", "atlas_v3", "atlas"):
            errors = [value for row in selected for value in row[algorithm]["errors_mm"].values()]
            report["by_designed_detail"][detail][algorithm] = {
                "detected": len(errors), "possible": 3 * len(selected),
                "mean_returned_error_mm": float(np.mean(errors)) if errors else None,
                "maximum_returned_error_mm": max(errors) if errors else None,
            }
    destination = directory / "anatomical-comparison.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def write_stl(path, vertices, faces):
    triangles = vertices[faces]
    records = np.zeros(len(faces), dtype=[
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2"),
    ])
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(first, second)
    records["normal"] = normals / np.linalg.norm(normals, axis=1)[:, None]
    records["vertices"] = triangles
    with path.open("wb") as stream:
        stream.write(SYNTHETIC_HEADER.ljust(80, b" "))
        stream.write(struct.pack("<I", len(faces)))
        stream.write(records.tobytes())


def make_case(directory, case):
    directory.mkdir(parents=True, exist_ok=True)
    scan_id, _title = CASES[case]
    path = directory / f"{scan_id}.stl"
    vertices, faces, points = phantom(
        asymmetry=0.59 if case == "asymmetry" else 0.0, open_section=case == "rejected",
    )
    write_stl(path, vertices, faces)
    return path, points


def is_teaching_mesh(path):
    try:
        with path.open("rb") as stream:
            return stream.read(len(SYNTHETIC_HEADER)) == SYNTHETIC_HEADER
    except OSError:
        return False


def write_training_demo(directory):
    from .geometry import load_stl, measure

    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(9):
        scan_id = f"synthetic-{index:02}"
        mesh_path, annotation_path = (directory / f"{scan_id}.{extension}" for extension in ("stl", "json"))
        vertices, faces, points = phantom(asymmetry=0.02 * (index % 4), variation=index / 4 - 1)
        write_stl(mesh_path, vertices, faces)
        mesh = load_stl(mesh_path)
        reference = measure(mesh, points, 1.0)
        annotation_path.write_text(json.dumps({
            "scan_id": scan_id,
            "sha256": mesh.sha256,
            "synthetic": True,
            "points": {key: value.tolist() for key, value in points.items()},
            "mm_per_unit": 1.0,
            "expert_metrics": reference.values,
        }, indent=2), encoding="utf-8")
        rows.append({
            "scan_id": scan_id, "patient_id": f"phantom-{index:02}",
            "stl": mesh_path.name, "annotation": annotation_path.name,
            "split": "train" if index < 5 else "validation" if index < 7 else "holdout",
        })
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"synthetic": True, "seed": 42, "rows": rows}, indent=2), encoding="utf-8")
    return manifest


def export_examples(mesh_directory, output_directory):
    from PySide6.QtWidgets import QApplication
    from .geometry import GeometryError, load_stl, measure
    from .reports import Report, export_pair

    app = QApplication.instance() or QApplication([])
    output_directory.mkdir(parents=True, exist_ok=True)
    for case, (scan_id, _title) in CASES.items():
        started = perf_counter()
        path, points = make_case(mesh_directory, case)
        mesh = load_stl(path)
        try:
            result = measure(mesh, points, 1.0)
        except GeometryError as exc:
            result, status, reason = None, "rejected", str(exc)
        else:
            status, reason = "ok", ""
        report = Report(
            scan_id=scan_id, status=status, reason=reason, warnings=mesh.warnings, points=points,
            sources=dict.fromkeys(points, "manual"), mm_per_unit=1.0, measurement=result, synthetic=True,
        )
        export_pair(output_directory / f"{scan_id}.pdf", report)
        print(scan_id, status, f"{perf_counter() - started:.3f} s", reason or result.category)
    return app


def export_gui_examples(output_directory):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from .app import STYLE, Workbench

    application = QApplication([])
    application.setStyle("Fusion")
    application.setStyleSheet(STYLE)
    window = Workbench()
    window.show()
    QTest.qWait(150)
    window.view.start()
    output_directory.mkdir(parents=True, exist_ok=True)
    for case, (scan_id, _title) in CASES.items():
        started = perf_counter()
        window.open_demo(case)
        window.export(output_directory / f"{scan_id}.pdf")
        print(scan_id, window.status, f"{perf_counter() - started:.3f} s",
              window.reason or window.measurement.category)
    window.close()


def main():
    from .storage import data_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data_root() / "demo-reports")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--training", type=Path)
    action.add_argument("--compare-auto", type=Path, metavar="MODEL.npz",
                        help="Compare landmark errors on synthetic meshes with known coordinates")
    parser.add_argument("--with-3d", action="store_true", help="Include the native viewport in example reports")
    args = parser.parse_args()
    if args.compare_auto is not None:
        report = compare_auto_models(args.output, args.compare_auto)
        print(json.dumps({key: report[key] for key in ("atlas", "atlas_v3", "legacy")}, indent=2))
    elif args.training is not None:
        print(write_training_demo(args.training))
    elif args.with_3d:
        export_gui_examples(args.output)
    else:
        export_examples(data_root() / "demo", args.output)


if __name__ == "__main__":
    main()
