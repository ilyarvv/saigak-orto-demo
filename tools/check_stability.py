"""Re-run both automatic protocols on transformed STL surfaces.

This is a technical repeatability audit, not an anatomical accuracy study.
Results contain only aggregate values and short content hashes, never vertices,
landmark coordinates, file names, or patient identifiers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.release import WEIGHTS, checksum, frozen_runtime
from saigak_orto.automation import load_model, suggest
from saigak_orto.benchmark import reexport
from saigak_orto.caliper_landmarks import predict_caliper_landmarks
from saigak_orto.geometry import GeometryError, Mesh, SECTION_TITLES, load_stl, measure, measure_supraaural
from saigak_orto.occipital_profile import propose_posterior_points


MODES = tuple(SECTION_TITLES) + ("supraaural",)
METRICS = ("CI_pct", "CVA_mm", "CVAI_pct", "length_mm", "width_mm",
           "diagonal_1_mm", "diagonal_2_mm", "section_perimeter_mm")


def _orientation(proposal):
    if not proposal.orientation:
        return None
    orientation = dict(proposal.orientation)
    orientation["face_anchors"] = proposal.face_anchors or {}
    orientation["section_points"] = proposal.points
    return orientation


def evaluate(mesh: Mesh, model) -> dict:
    """Every call invokes the production automatic landmark predictors anew."""
    started = perf_counter()
    proposal = suggest(mesh, model)
    outcomes = {}
    points = proposal.points
    posterior = {}
    if len(points) == 3:
        from saigak_orto.geometry import anatomical_frame
        try:
            posterior = propose_posterior_points(mesh, anatomical_frame(points))
        except GeometryError:
            pass
    for mode in SECTION_TITLES:
        if len(points) != 3:
            outcomes[mode] = {"status": "landmark_abstention", "reason": "incomplete_section_landmarks"}
            continue
        required = () if mode == "level3" else (("occiput", "above") if mode == "above" else ("occiput",))
        if any(name not in posterior for name in required):
            outcomes[mode] = {"status": "posterior_abstention", "reason": "missing_posterior_point"}
            continue
        try:
            result = measure(mesh, points, 1., section_mode=mode,
                             **{name: posterior[name] for name in required})
        except GeometryError as exc:
            outcomes[mode] = {"status": "geometry_rejected", "reason": str(exc)}
        else:
            outcomes[mode] = {"status": "ok", "values": result.values,
                              "points": {**points, **{name: posterior[name] for name in required}}}
    try:
        caliper = predict_caliper_landmarks(mesh, orientation=_orientation(proposal))
        result = measure_supraaural(mesh, 1., caliper)
    except GeometryError as exc:
        outcomes["supraaural"] = {"status": "caliper_abstention", "reason": str(exc)}
    else:
        outcomes["supraaural"] = {"status": "ok", "values": result.values, "points": caliper}
    return {"modes": outcomes, "seconds": perf_counter() - started,
            "section_landmark_count": len(points), "caliper_route": "section_context" if proposal.orientation else "cold"}


def _variant(mesh: Mesh, name: str, seed: int, sigma: float):
    if name == "original":
        return mesh, None
    if name in ("rigid", "reexport"):
        rotation = Rotation.from_euler("xyz", [-74, 107, 21], degrees=True).as_matrix()
        offset = np.array([47., -72., 116.])
        if name == "reexport":
            return reexport(mesh, rotation, offset), (rotation, offset)
        return replace(mesh, vertices=np.ascontiguousarray(mesh.vertices @ rotation.T + offset)), (rotation, offset)
    if name == "noise":
        rng = np.random.default_rng(seed)
        return replace(mesh, vertices=np.ascontiguousarray(mesh.vertices + rng.normal(0, sigma, mesh.vertices.shape))), None
    raise ValueError(name)


def _drift(base, changed, transform):
    if base["status"] != "ok" or changed["status"] != "ok":
        return None
    metric = {key: abs(changed["values"][key] - base["values"][key])
              for key in base["values"] if key in changed["values"]}
    rotation, offset = transform if transform is not None else (None, None)
    landmark = {}
    for name in base["points"].keys() & changed["points"].keys():
        point = changed["points"][name]
        if rotation is not None:
            point = (point - offset) @ rotation
        landmark[name] = float(np.linalg.norm(point - base["points"][name]))
    return {"metric": metric, "landmark": landmark}


def run(paths, model, variants, seed, sigmas):
    started = perf_counter()
    rows = []
    input_hashes = []
    for index, path in enumerate(paths, 1):
        digest = checksum(path)
        input_hashes.append(digest)
        scan_id = "scan-" + digest[:12]
        try:
            mesh = load_stl(path)
        except (GeometryError, OSError) as exc:
            rows.append({"scan_id": scan_id, "load": "failed", "reason": str(exc)})
            print(f"{index}/{len(paths)} {scan_id} load_failed", flush=True)
            continue
        base = evaluate(mesh, model)
        results = {"original": base}
        for variant in variants:
            if variant == "noise":
                for sigma in sigmas:
                    label = f"noise_{sigma:g}"
                    variant_seed = int.from_bytes(hashlib.sha256(f"{seed}:{scan_id}:{label}".encode()).digest()[:8], "little")
                    changed_mesh, transform = _variant(mesh, variant, variant_seed, sigma)
                    results[label] = evaluate(changed_mesh, model)
                    results[label]["drift"] = {mode: _drift(base["modes"][mode], results[label]["modes"][mode], transform)
                                                for mode in MODES}
            else:
                changed_mesh, transform = _variant(mesh, variant, seed, 0.)
                results[variant] = evaluate(changed_mesh, model)
                results[variant]["drift"] = {mode: _drift(base["modes"][mode], results[variant]["modes"][mode], transform)
                                             for mode in MODES}
        rows.append({"scan_id": scan_id, "runs": results})
        print(f"{index}/{len(paths)} {scan_id} " + ", ".join(
            f"{name}:{sum(run['modes'][m]['status'] == 'ok' for m in MODES)}/4"
            for name, run in results.items()), flush=True)
    report = summarize(rows, model, variants, seed, sigmas, perf_counter() - started)
    report["input_hashes"] = input_hashes
    return report


def summarize(rows, model, variants, seed, sigmas, elapsed):
    labels = ["original"] + [f"noise_{sigma:g}" if variant == "noise" else variant
                             for variant in variants for sigma in (sigmas if variant == "noise" else (0,))]
    summary = {}
    for label in labels:
        by_mode = {}
        for mode in MODES:
            entries = [row["runs"][label] for row in rows if "runs" in row]
            outcomes = [entry["modes"][mode] for entry in entries]
            status = Counter(item["status"] for item in outcomes)
            reasons = Counter(item.get("reason", "") for item in outcomes if item["status"] != "ok")
            metric_drifts = defaultdict(list)
            point_drifts = defaultdict(list)
            for entry in entries:
                drift = entry.get("drift", {}).get(mode)
                if drift:
                    for key, value in drift["metric"].items():
                        metric_drifts[key].append(value)
                    for key, value in drift["landmark"].items():
                        point_drifts[key].append(value)
            stats = lambda values: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
                                    "max": float(max(values))} if values else None
            by_mode[mode] = {"evaluated": len(outcomes), "status_counts": dict(status),
                             "refusal_fraction": (len(outcomes) - status["ok"]) / len(outcomes) if outcomes else None,
                             "reasons": dict(reasons), "paired_success": len(next(iter(metric_drifts.values()), [])),
                             "metric_abs_drift": {key: stats(values) for key, values in metric_drifts.items()},
                             "landmark_drift_mm": {key: stats(values) for key, values in point_drifts.items()}}
        summary[label] = {"modes": by_mode, "seconds_per_scan": stats([row["runs"][label]["seconds"] for row in rows if "runs" in row])}
    return {"schema": "saigak-stability-v1", "model": model.get("atlas_id", model.get("version")),
            "units": {"coordinates": "mm (assumed 1 mm/STL unit)", "noise_sigma": "mm per vertex coordinate",
                      "CI_pct": "percentage points", "CVAI_pct": "percentage points", "others": "mm"},
            "seed": seed, "noise_sigmas_mm": sigmas, "variants": labels, "scans": len(rows),
            "load_failed": sum("load" in row for row in rows), "elapsed_seconds": elapsed,
            "summary": summary,
            "scan_status": [{"scan_id": row["scan_id"], "status": {
                label: {mode: row["runs"][label]["modes"][mode]["status"] for mode in MODES}
                for label in labels} if "runs" in row else {"load": "failed"}} for row in rows]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "saigak_orto/models/surface-atlas-v3.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sigma", type=float, action="append", dest="sigmas")
    parser.add_argument("--variants", nargs="+", choices=("rigid", "reexport", "noise"),
                        default=["rigid", "reexport", "noise"])
    args = parser.parse_args()
    sigmas = args.sigmas or [0.1, 0.3]
    if args.limit is not None and args.limit < 1 or any(not np.isfinite(v) or v <= 0 for v in sigmas):
        parser.error("limit and sigma must be positive")
    paths = sorted(args.directory.rglob("*.stl"), key=lambda path: path.as_posix())
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        parser.error("no STL files")
    root = Path(__file__).resolve().parents[1]
    frozen = frozen_runtime(root)
    model_sha256 = checksum(args.model)
    report = run(paths, load_model(args.model), args.variants, args.seed, sigmas)
    if frozen != frozen_runtime(root) or checksum(args.model) != model_sha256:
        raise SystemExit("Code or model changed during stability audit")
    report["frozen_sha256"] = {**frozen, WEIGHTS: model_sha256}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} in {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
