"""Benchmark automated geometry on the development folder, without writing scan data."""

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .automation import load_model, suggest
from .geometry import GeometryError, load_stl, load_stl_bytes, measure


def process(path, model=None):
    started = perf_counter()
    try:
        mesh = load_stl(path)
    except (GeometryError, OSError):
        return ("load_failed", perf_counter() - started, 0, 0, None, None)
    proposal = suggest(mesh, model)
    if not proposal.points:
        outcome, result = "manual_review", None
    elif len(proposal.points) != 3:
        outcome, result = "partial_proposal", None
    else:
        try:
            result = measure(mesh, proposal.points, 1.0)
        except GeometryError:
            outcome, result = "section_rejected", None
        else:
            outcome = "geometry_computed"
    return outcome, perf_counter() - started, path.stat().st_size, len(mesh.vertices), mesh, result


def reexport(mesh, rotation, offset):
    """Rotate, reorder and encode the same surface as a fresh binary STL in memory."""
    rng = np.random.default_rng(127)
    faces = mesh.faces[rng.permutation(len(mesh.faces))]
    starts = rng.integers(0, 3, (len(faces), 1))
    faces = np.take_along_axis(faces, (starts + np.arange(3)) % 3, axis=1)
    records = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attribute", "<u2")])
    records["xyz"] = (mesh.vertices @ rotation.T + offset)[faces]
    header = bytes(80) + len(faces).to_bytes(4, "little")
    return load_stl_bytes(header + records.tobytes())


def landmark_audit(paths, model):
    """Compare like-named landmarks after undoing the known rigid transform."""
    transforms = [(Rotation.from_euler("xyz", angles, degrees=True).as_matrix(), encode)
                  for angles, encode in (([33, -28, 67], False), ([-74, 107, 21], True))]
    offset = np.array([47., -72., 116.])
    rows = []
    for index, path in enumerate(paths, start=1):
        try:
            data = path.read_bytes()
        except OSError:
            rows.append({"input_index": index, "status": "read_failed"})
            continue
        try:
            mesh = load_stl_bytes(data)
        except GeometryError:
            rows.append({"scan_id": "scan-" + hashlib.sha256(data).hexdigest()[:12], "status": "load_failed"})
            continue
        del data
        original = suggest(mesh, model)
        row = {"scan_id": "scan-" + mesh.sha256[:12], "landmarks": sorted(original.points),
               "estimated": list(original.estimated)}
        for rotation, encode in transforms:
            try:
                moved = reexport(mesh, rotation, offset) if encode else replace(
                    mesh, vertices=mesh.vertices @ rotation.T + offset)
            except GeometryError:
                row["stl_roundtrip"] = {"status": "load_failed", "closed": False, "same_landmarks": False}
                continue
            proposal = suggest(moved, model)
            errors = {k: float(np.linalg.norm((xyz - offset) @ rotation - original.points[k]))
                      for k, xyz in proposal.points.items() if k in original.points}
            try:
                measure(moved, proposal.points, 1.0)
                closed = True
            except GeometryError:
                closed = False
            row["stl_roundtrip" if encode else "rigid"] = {
                "difference_mm": errors, "closed": closed, "estimated": list(proposal.estimated),
                "same_landmarks": proposal.points.keys() == original.points.keys(),
            }
        rows.append(row)
    return rows


def stability(paths, limit, model=None):
    rotation = Rotation.from_euler("xyz", [33, -28, 67], degrees=True).as_matrix()
    evaluated = repeated = stable = abstained = 0
    for path in paths:
        _outcome, _elapsed, _bytes, _vertices, mesh, first = process(path, model)
        if first is None:
            continue
        evaluated += 1
        _, _, _, _, _, again = process(path, model)
        if again is not None and agreed(first, again):
            repeated += 1
        rotated = replace(mesh, vertices=np.ascontiguousarray(mesh.vertices @ rotation.T))
        points = suggest(rotated, model).points
        if points:
            try:
                transformed = measure(rotated, points, 1.0)
            except GeometryError:
                abstained += 1
            else:
                stable += int(agreed(first, transformed))
        else:
            abstained += 1
        if evaluated == limit:
            break
    return {"evaluated": evaluated, "repeat_within_0_01": repeated, "rotated_within_0_01": stable,
            "rotation_unavailable": abstained}


def agreed(first, second):
    return all(abs(first.values[key] - second.values[key]) <= 0.01 for key in first.values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_directory", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rotation-sample", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, help="Evaluate the selected local weights, as in the desktop app")
    parser.add_argument("--landmark-audit", action="store_true",
                        help="Compare points after rotation and after binary STL re-export (millimetre scans)")
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit is not None and args.limit < 1) or args.rotation_sample < 0:
        parser.error("jobs/limit must be positive; rotation-sample must be nonnegative")
    paths = sorted(args.development_directory.rglob("*.stl"), key=lambda path: path.as_posix())[:args.limit]
    if not paths:
        parser.error("no STL in development directory")
    model = load_model(args.model) if args.model else None
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        outcomes = [(status, seconds, size, vertices)
                    for status, seconds, size, vertices, _mesh, _result in executor.map(partial(process, model=model), paths)]
    duration = perf_counter() - start
    statuses = Counter(row[0] for row in outcomes)
    times = np.asarray([row[1] for row in outcomes])
    sizes = [row[2] for row in outcomes if row[2]]
    vertices = [row[3] for row in outcomes if row[3]]
    report = {
        "development_scan_count": len(outcomes), "status": statuses,
        "proposal_count": statuses["geometry_computed"] + statuses["section_rejected"] + statuses["partial_proposal"],
        "geometry_fraction": statuses["geometry_computed"] / len(outcomes),
        "seconds_per_scan_load_suggest_measure": {
            "median": float(np.median(times)), "p95": float(np.percentile(times, 95)), "max": float(times.max()),
        },
        "stl_bytes_range": [min(sizes), max(sizes)] if sizes else None,
        "main_surface_vertices_range": [min(vertices), max(vertices)] if vertices else None,
        "jobs": args.jobs, "total_seconds": duration,
        "stability": stability(paths, args.rotation_sample, model) if args.rotation_sample else None,
        "expert_reference_count": 0,
    }
    if model is not None:
        report["model"] = model.get("atlas_id", model.get("version"))
    if args.landmark_audit:
        report["landmark_audit"] = landmark_audit(paths, model)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
