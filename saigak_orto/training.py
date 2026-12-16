"""Private, CPU-only grouped ExtraTrees experiments and held-out evaluation.

Manifest paths resolve relative to the manifest. See ``--help``. No scan or
annotation is transmitted. Reports distinguish synthetic and reviewed records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np

from .automation import (FEATURE_VERSION, VERSION, load_model, mesh_features,
                         suggest)
from .geometry import GeometryError, LANDMARKS, load_stl, measure

METRICS = ("CI_pct", "CVA_mm", "CVAI_pct")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_manifest(path: str | Path, seed: int = 42) -> list[dict[str, Any]]:
    path = Path(path).resolve()
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or not isinstance(document.get("rows"), list):
        raise ValueError("Manifest must be an object with a rows array")
    rows = []
    seen_scans: set[str] = set()
    for source in document["rows"]:
        if not isinstance(source, dict):
            raise ValueError("Manifest rows must be JSON objects")
        row = dict(source)
        for field in ("patient_id", "scan_id", "stl", "annotation"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Every row needs nonempty {field}")
        if row["scan_id"] in seen_scans:
            raise ValueError("Duplicate scan_id")
        seen_scans.add(row["scan_id"])
        row["stl"] = str((path.parent / row["stl"]).resolve())
        row["annotation"] = str((path.parent / row["annotation"]).resolve())
        row["synthetic"] = row.get("synthetic", document.get("synthetic", False))
        if type(row["synthetic"]) is not bool:
            raise ValueError("synthetic must be a JSON boolean")
        rows.append(row)
    if not rows:
        raise ValueError("Manifest has no rows")
    explicit = ["split" in row for row in rows]
    if any(explicit) and not all(explicit):
        raise ValueError("Set split on every row or omit it on every row")
    patients = sorted({row["patient_id"] for row in rows}, key=lambda p: _digest(f"{seed}:{p}"))
    if not any(explicit):
        if len(patients) < 3:
            raise ValueError("Automatic train/validation/holdout split needs at least three patients")
        count = max(1, int(round(len(patients) * .2)))
        split_by_patient = {p: ("holdout" if i < count else "validation" if i < 2 * count else "train")
                            for i, p in enumerate(patients)}
        for row in rows:
            row["split"] = split_by_patient[row["patient_id"]]
    patient_splits: dict[str, str] = {}
    resource_splits: dict[str, str] = {}
    for row in rows:
        split = row["split"]
        if split not in {"train", "validation", "holdout"}:
            raise ValueError("split must be train, validation, or holdout")
        for key, mapping in ((row["patient_id"], patient_splits),
                             (row["stl"], resource_splits), (row["annotation"], resource_splits)):
            if key in mapping and mapping[key] != split:
                raise ValueError("Patient or input file appears in more than one split")
            mapping[key] = split
    # Declared content hashes also prevent aliases across reserved splits without
    # opening a held-out STL during training.
    declared: dict[str, str] = {}
    for row in rows:
        if row.get("sha256"):
            digest = str(row["sha256"]).lower()
            if digest in declared and declared[digest] != row["split"]:
                raise ValueError("Declared scan hash overlaps splits")
            declared[digest] = row["split"]
    return rows


def _load(row: dict[str, Any]) -> tuple[Any, dict[str, np.ndarray], float, dict[str, float]]:
    annotation = json.loads(Path(row["annotation"]).read_text(encoding="utf-8-sig"))
    if not isinstance(annotation, dict):
        raise ValueError("Annotation must be a JSON object")
    if annotation.get("protocol", "section") != "section":
        raise ValueError("Landmark training requires a reviewed section annotation")
    if not row["synthetic"] and not (annotation.get("physician_reviewed") is True
                                    and annotation.get("landmarks_confirmed") is True):
        raise ValueError("Real records require physician_reviewed=true and landmarks_confirmed=true")
    if "scan_id" in annotation and annotation["scan_id"] != row["scan_id"]:
        raise ValueError("Annotation scan_id does not match manifest")
    points = {name: np.asarray(annotation["points"][name], dtype=float) for name in LANDMARKS}
    if any(p.shape != (3,) or not np.isfinite(p).all() for p in points.values()):
        raise ValueError("Annotation points must be finite triples")
    scale = annotation.get("mm_per_unit", row.get("mm_per_unit"))
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("mm_per_unit must be positive and finite")
    unit = float(scale)
    mesh = load_stl(row["stl"])
    for expected in (row.get("sha256"), annotation.get("sha256"), annotation.get("mesh_sha256")):
        if expected and str(expected).lower() != mesh.sha256.lower():
            raise ValueError("STL SHA-256 does not match annotation/manifest")
    # Validate landmark geometry with the same routine used in the application.
    measure(mesh, points, unit)
    expert = dict(annotation.get("expert_metrics", {}))
    expert.update(row.get("expert_metrics", {}))
    eligible = {key: float(value) for key, value in expert.items()
                if key in METRICS and isinstance(value, (int, float))
                and not isinstance(value, bool) and np.isfinite(value)}
    return mesh, points, unit, eligible


def _mesh_like(mesh: Any, vertices: np.ndarray) -> Any:
    return SimpleNamespace(vertices=vertices, faces=mesh.faces, sha256=mesh.sha256,
                           diagonal=float(np.linalg.norm(np.ptp(vertices, axis=0))), warnings=[],
                           boundary_indices=getattr(mesh, "boundary_indices", None))


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _summary(errors: list[float]) -> dict[str, Any]:
    return {"n": len(errors), "MAE": float(np.mean(errors)) if errors else None,
            "p95_absolute_error": float(np.percentile(errors, 95)) if errors else None}


def evaluate_rows(rows: list[dict[str, Any]], model: dict[str, Any] | None,
                  seed: int, stability: bool = True) -> dict[str, Any]:
    """Only explicitly supplied expert values enter metric accuracy summaries."""
    errors = {kind: {metric: [] for metric in METRICS} for kind in ("baseline", "model")}
    times: dict[str, list[float]] = {"baseline": [], "model": []}
    covered = {"baseline": 0, "model": 0}
    records = []
    patient_hashes = set(model.get("training_patient_hashes", [])) if model else set()
    scan_hashes = set(model.get("training_scan_hashes", [])) if model else set()
    for row in rows:
        record: dict[str, Any] = {"scan_key": _digest(row["scan_id"]), "synthetic": row["synthetic"]}
        # Reject, rather than silently exclude, potential train/evaluation leakage.
        if _digest(row["patient_id"]) in patient_hashes:
            raise ValueError("Evaluation patient was used in training")
        try:
            mesh, _, unit, expert = _load(row)
            if mesh.sha256 in scan_hashes:
                raise ValueError("Evaluation STL content was used in training")
        except (OSError, KeyError, GeometryError, ValueError) as exc:
            if "used in training" in str(exc):
                raise
            record["excluded_reason"] = str(exc)
            records.append(record)
            continue
        record["expert_metrics"] = expert
        for kind, candidate in (("baseline", None), ("model", model)):
            if kind == "model" and model is None:
                continue
            started = perf_counter()
            result = suggest(mesh, candidate)
            elapsed = perf_counter() - started
            times[kind].append(elapsed)
            detail: dict[str, Any] = {"seconds": elapsed, "proposed": bool(result.points), "reason": result.reason}
            if result.points:
                try:
                    measurement = measure(mesh, result.points, unit)
                    detail["metrics"] = measurement.values
                    covered[kind] += 1
                    for key, reference in expert.items():
                        if key in measurement.values and np.isfinite(measurement.values[key]):
                            errors[kind][key].append(abs(float(measurement.values[key]) - reference))
                    if stability:
                        rng = np.random.default_rng(seed)
                        displacements, pose_abstentions = [], 0
                        for _ in range(3):
                            rotation = _rotation(rng)
                            translation = rng.uniform(-2, 2, size=3) * float(mesh.diagonal)
                            moved = _mesh_like(mesh, np.asarray(mesh.vertices) @ rotation.T + translation)
                            proposal = suggest(moved, candidate)
                            if not proposal.points:
                                pose_abstentions += 1
                                continue
                            restored = {key: (value - translation) @ rotation for key, value in proposal.points.items()}
                            displacements.append(max(float(np.linalg.norm(restored[key] - result.points[key])) * unit
                                                     for key in LANDMARKS))
                        detail["pose_stability"] = {"rigid_poses": 3, "abstentions": pose_abstentions,
                                                    "max_landmark_displacement_mm": max(displacements) if displacements else None}
                except (GeometryError, ValueError) as exc:
                    detail["measurement_error"] = str(exc)
            record[kind] = detail
        records.append(record)
    summary = {}
    for kind in ("baseline", "model"):
        summary[kind] = {"input_sample_count": len(rows), "measured_sample_count": covered[kind],
                         "coverage": covered[kind] / len(rows) if rows else 0,
                         "metrics_against_explicit_expert_only": {key: _summary(values) for key, values in errors[kind].items()},
                         "runtime_seconds": {"n": len(times[kind]),
                                             "mean": float(np.mean(times[kind])) if times[kind] else None,
                                             "p95": float(np.percentile(times[kind], 95)) if times[kind] else None}}
    return {"input_sample_count": len(rows), "synthetic_sample_count": sum(row["synthetic"] for row in rows),
            "real_sample_count": sum(not row["synthetic"] for row in rows),
            "accuracy_scope": "Only explicit expert_metrics; synthetic records are not clinical validation.",
            "timing_scope": "Landmark proposal only; excludes STL loading and contour measurement.",
            "summary": summary, "records": records}


def train(args: argparse.Namespace) -> dict[str, Any]:
    import joblib
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor

    rows = read_manifest(args.manifest, args.seed)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if not training:
        raise ValueError("No training rows")
    if len({row["synthetic"] for row in rows}) > 1:
        raise ValueError("Use separate manifests for synthetic smoke tests and real evaluation")
    x, y, excluded = [], [], []
    training_patients, training_hashes = set(), set()
    rng = np.random.default_rng(args.seed)
    for row in training:
        try:
            mesh, points, _, _ = _load(row)
            features, pose = mesh_features(mesh)
            target_points = np.array([points[name] for name in LANDMARKS])
            x.append(features)
            y.append(pose.encode(target_points).ravel())
            training_patients.add(_digest(row["patient_id"]))
            training_hashes.add(mesh.sha256)
            # Affine shape and rigid pose augmentation applies exclusively to
            # training geometry and its matching landmarks.
            for _ in range(args.augment):
                rotation = _rotation(rng)
                affine = pose.axes @ np.diag(rng.uniform(.98, 1.02, 3)) @ pose.axes.T
                transform = rotation @ affine
                translation = rng.uniform(-1, 1, 3) * pose.scale
                moved = _mesh_like(mesh, (mesh.vertices - pose.origin) @ transform.T + translation)
                moved_points = (target_points - pose.origin) @ transform.T + translation
                try:
                    augmented_features, augmented_pose = mesh_features(moved)
                    x.append(augmented_features)
                    y.append(augmented_pose.encode(moved_points).ravel())
                except GeometryError:
                    pass
        except (OSError, KeyError, ValueError, GeometryError) as exc:
            excluded.append({"scan_key": _digest(row["scan_id"]), "reason": str(exc)})
    if not x:
        raise ValueError(f"No eligible, unambiguous training scans; exclusions={excluded}")
    estimator = ExtraTreesRegressor(n_estimators=args.trees, random_state=args.seed, n_jobs=1,
                                   min_samples_leaf=1, max_features=1.0)
    estimator.fit(np.asarray(x), np.asarray(y))
    model = {"version": VERSION, "feature_version": FEATURE_VERSION, "estimator": estimator,
             "seed": args.seed, "sklearn_version": sklearn.__version__,
             "training_patient_hashes": sorted(training_patients), "training_scan_hashes": sorted(training_hashes),
             "synthetic_only": all(row["synthetic"] for row in rows),
             "training_samples_including_augmentation": len(x)}
    report = {"algorithm": "CPU ExtraTreesRegressor", "seed": args.seed,
              "split_policy": "Explicit complete splits or seeded patient hash ordering; holdout never opened by train.",
              "patient_counts": {split: len({row["patient_id"] for row in rows if row["split"] == split})
                                 for split in ("train", "validation", "holdout")},
              "training_input_samples": len(training), "training_eligible_samples": len(training) - len(excluded),
              "training_samples_including_augmentation": len(x), "excluded_training": excluded,
              "validation": evaluate_rows(validation, model, args.seed, not args.no_stability)}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output, compress=3)
    _write(args.report, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit train split; compare baseline/model on validation only")
    fit.add_argument("manifest")
    fit.add_argument("--output", required=True, help="Trusted local .joblib model")
    fit.add_argument("--report", required=True)
    fit.add_argument("--trees", type=int, default=200)
    fit.add_argument("--augment", type=int, default=2)
    evaluation = commands.add_parser("evaluate", help="Evaluate a reserved split without fitting")
    evaluation.add_argument("manifest")
    evaluation.add_argument("--model", help="Trusted local .joblib model; omit for baseline only")
    evaluation.add_argument("--report", required=True)
    evaluation.add_argument("--split", choices=("validation", "holdout"), default="holdout")
    for command in (fit, evaluation):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--no-stability", action="store_true", help="Skip three rigid-pose repeats")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            if args.augment < 0 or args.trees < 1:
                raise ValueError("augment must be >= 0 and trees >= 1")
            report = train(args)
        else:
            rows = [row for row in read_manifest(args.manifest, args.seed) if row["split"] == args.split]
            if not rows:
                raise ValueError(f"No rows in {args.split} split")
            model = load_model(args.model) if args.model else None
            if model and bool(model.get("synthetic_only")) != all(row["synthetic"] for row in rows):
                raise ValueError("Synthetic smoke models and real evaluation records cannot be mixed")
            report = {"split": args.split, "seed": args.seed,
                      **evaluate_rows(rows, model, args.seed, not args.no_stability)}
            _write(args.report, report)
        print(json.dumps({"report": str(Path(args.report).resolve()), "status": "complete"}))
        return 0
    except (OSError, ValueError, KeyError, GeometryError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
