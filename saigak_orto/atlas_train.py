"""Train shape and landmark-search priors locally using only the development folder."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from . import atlas_model as atlas
from .atlas_pose import pose_candidates
from .automation import suggest
from .demo import phantom
from .geometry import GeometryError, LANDMARKS, Mesh, anatomical_frame, load_stl, measure
from .storage import annotation_path, load_annotation

_EXPERT_QUEUE = None
_QUEUE_CASES = {}


@dataclass
class Case:
    mesh: Mesh
    sample: np.ndarray
    poses: list
    features: np.ndarray
    expert: dict | None


def expert_annotation(mesh):
    if _EXPERT_QUEUE is not None:
        case = _QUEUE_CASES.get(mesh.sha256)
        if case is not None and case.get("review_versions"):
            review = case["review_versions"][-1]
            path = _EXPERT_QUEUE.root / "cases" / case["case_id"] / review["path"]
            data = load_annotation(path, expected_sha256=mesh.sha256)
            if (data.get("protocol") == "section" and data["physician_reviewed"]
                    and data["landmarks_confirmed"] and not data["synthetic"]
                    and set(data["points"]) == set(LANDMARKS)):
                data["_independent_reference"] = bool(review.get("independent"))
                return data
        return None
    saved = annotation_path("scan-" + mesh.sha256[:12])
    if saved.is_file():
        data = load_annotation(saved, expected_sha256=mesh.sha256)
        if (data.get("protocol", "section") == "section"
                and data["physician_reviewed"] and data["landmarks_confirmed"] and not data["synthetic"]
                and set(data["points"]) == set(LANDMARKS)):
            return data
    return None


def prepare(path):
    mesh = load_stl(path)
    sample = atlas.surface_sample(mesh)
    try:
        poses = pose_candidates(mesh)
    except GeometryError:
        poses = []
    return Case(mesh, sample, poses, np.asarray([atlas.descriptor(sample, p) for p in poses]), expert_annotation(mesh))


def known_pose(pose, points):
    frame = anatomical_frame(points)
    return SimpleNamespace(origin=pose.origin, scale=pose.scale,
                           axes=np.column_stack((frame.left, frame.anterior, frame.superior)))


def direction_examples(sample, pose):
    # These rotations are known wrong alternatives for a signed anchor frame.
    yield atlas.descriptor(sample, pose), 1
    for euler in ([180, 0, 0], [0, 180, 0], [0, 0, 180], [90, 0, 0], [-90, 0, 0],
                  [0, 0, 90], [0, 0, -90]):
        rotated = pose.axes @ Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
        other = SimpleNamespace(origin=pose.origin, scale=pose.scale, axes=rotated)
        yield atlas.descriptor(sample, other), 0


def fit(cases, seed):
    from sklearn.linear_model import LogisticRegression
    from .atlas_landmarks import localize

    usable = [case for case in cases if case.poses]
    if not usable:
        raise ValueError("No training surfaces with identifiable shape axes")
    # Scanner-specific variation and feature normalization use all training poses.
    # Give each patient equal weight regardless of the number of candidates.
    mean = np.mean([case.features.mean(axis=0) for case in usable], axis=0)
    variance = np.mean([((case.features - mean) ** 2).mean(axis=0) for case in usable], axis=0)
    scale = np.maximum(np.sqrt(variance), 0.07)
    anchors = []
    counts = Counter()
    for case in usable:
        if case.expert:
            pose = known_pose(case.poses[0], case.expert["points"])
            counts["expert_orientation"] += 1
            anchors.append((case.sample, pose, 5.0))
        elif case.poses[0].strong:
            counts["anatomical_weak_orientation"] += 1
            anchors.append((case.sample, case.poses[0], 1.0))
    # Synthetic teaching surfaces supply an absolute front / up convention.
    for variation in (-1.0, 0.3, 1.1):
        vertices, faces, points = phantom(variation=variation)
        mesh = Mesh(vertices, faces)
        sample = atlas.surface_sample(mesh)
        origin = sample.mean(axis=0)
        reference = SimpleNamespace(origin=origin, scale=np.sqrt(np.mean(np.sum((sample - origin)**2, axis=1))))
        anchors.append((sample, known_pose(reference, points), 1.0))
        counts["synthetic_orientation"] += 1
    data, target, weights = [], [], []
    for sample, pose, weight in anchors:
        for feature, label in direction_examples(sample, pose):
            data.append(feature)
            target.append(label)
            weights.append(weight)
    classifier = LogisticRegression(C=0.06, class_weight="balanced", random_state=seed, max_iter=500)
    classifier.fit(np.clip((np.asarray(data) - mean) / scale, -5, 5), target, sample_weight=weights)
    model = {"format": atlas.VERSION, "mean": mean, "scale": scale,
             "direction": classifier.coef_[0], "bias": classifier.intercept_[0]}

    aligned, targets, strengths = [], [], []
    per_point = Counter()
    for case in usable:
        try:
            if case.expert:
                pose = known_pose(case.poses[0], case.expert["points"])
                feat = np.clip((atlas.descriptor(case.sample, pose) - mean) / scale, -5, 5)
                points = case.expert["points"]
                evidence = dict.fromkeys(LANDMARKS, 6.0)
            else:
                index, feat = atlas.rank_poses(case.poses, case.features, model)
                pose = case.poses[index]
                try:
                    # Broad search height lets an ear supply weak evidence even on a cropped face.
                    q = (case.sample - pose.origin) @ pose.axes / pose.scale
                    low, high = np.quantile(q, [.01, .99], axis=0)
                    ear_center = low + (high - low) * [.5, .50, .39]
                    search = np.tile(ear_center, (3, 1))
                    search[0] = np.nan
                    search[1:, 0] = [high[0], low[0]]
                    points, evidence = localize(case.mesh, pose.origin, pose.axes, pose.scale, prior=search)
                except GeometryError:
                    points, evidence = {}, {}
        except GeometryError:
            continue
        aligned.append(feat)
        row = np.zeros((3, 3))
        weight = np.zeros(3)
        for i, name in enumerate(LANDMARKS):
            if name in points:
                row[i] = (np.asarray(points[name]) - pose.origin) @ pose.axes / pose.scale
                weight[i] = float(evidence[name])
                per_point[name] += 1
        targets.append(row)
        strengths.append(weight)
    if not aligned:
        raise ValueError("No usable orientation in training")
    data = np.asarray(aligned)
    offset, weights = np.asarray(targets), np.asarray(strengths)
    _, _, modes = np.linalg.svd(data - data.mean(axis=0), full_matrices=False)
    modes = modes[:min(8, len(data) - 1)]
    shape = data @ modes.T
    centers = np.zeros((3, 3))
    coef = np.zeros((3, len(modes), 3))
    trained = np.zeros(3, dtype=bool)
    for i in range(3):
        keep = weights[:, i] > 0
        if keep.sum() < 3:
            continue
        w = weights[keep, i]
        positions = offset[keep, i]
        center = np.median(positions, axis=0)
        # Downweight remote weak targets to limit the effect of misoriented scans.
        distance = np.linalg.norm(positions - center, axis=1)
        w = w * np.minimum(1, (np.median(distance) + 0.08) / np.maximum(distance, 1e-7))
        x = shape[keep]
        xm = np.average(x, axis=0, weights=w)
        ym = np.average(positions, axis=0, weights=w)
        xc = x - xm
        coef[i] = np.linalg.solve((xc.T * w) @ xc + 35 * np.eye(len(modes)),
                                  (xc.T * w) @ (positions - ym))
        centers[i] = ym - xm @ coef[i]
        trained[i] = True
    model.update(modes=modes, offset=centers, coef=coef, trained=trained)
    digest = hashlib.sha256()
    for key in sorted(model):
        digest.update(np.asarray(model[key]).tobytes())
    model["model_id"] = atlas.VERSION + "-" + digest.hexdigest()[:12]
    return model, {"fit_scans": len(cases), "scans_with_pose_candidates": len(usable),
                   "orientation_anchors": dict(counts), "aligned_real_scans": len(data),
                   "real_landmark_targets": dict(per_point), "learned_landmark_priors":
                   [key for key, is_fit in zip(LANDMARKS, trained) if is_fit]}


def evaluate(paths, model, jobs):
    def score(item):
        index, path = item
        started = perf_counter()
        mesh = load_stl(path)
        result = atlas.predict(mesh, model)
        seconds = perf_counter() - started
        closed = False
        if len(result.points) == len(LANDMARKS):
            try:
                measure(mesh, result.points, 1.0)
                closed = True
            except GeometryError:
                pass
        previous = suggest(mesh)
        rotation_check = None
        if index < 3:
            rotation = Rotation.from_rotvec([.57, -.39, .86]).as_matrix()
            offset = np.array([30., -80., 113.])
            rotated = Mesh(mesh.vertices @ rotation.T + offset, mesh.faces, boundary_indices=mesh.boundary_indices)
            transformed = atlas.predict(rotated, model)
            expected = {k: xyz @ rotation.T + offset for k, xyz in result.points.items()}
            shared = set(expected) & set(transformed.points)
            rotation_check = {"same_landmarks": set(expected) == set(transformed.points),
                              "compared": len(shared), "errors_mm": [
                                  float(np.linalg.norm(expected[k] - transformed.points[k])) for k in sorted(shared)]}
        errors = {}
        expert = expert_annotation(mesh)
        if expert and (_EXPERT_QUEUE is None or expert.get("_independent_reference")):
            factor = expert["mm_per_unit"]
            for name, point in result.points.items():
                errors[name] = float(np.linalg.norm(point - expert["points"][name]) * factor)
        return {"points": set(result.points), "baseline": len(previous.points),
                "expert": bool(expert and (_EXPERT_QUEUE is None or expert.get("_independent_reference"))),
                "errors": errors, "closed": closed, "seconds": seconds, "rotation": rotation_check}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(score, enumerate(paths)))
    checks = [r["rotation"] for r in rows if r["rotation"] is not None]
    displacements = [d for check in checks for d in check["errors_mm"]]
    return {"scans": len(rows), "all_three": sum(len(r["points"]) == 3 for r in rows),
            "partial": sum(0 < len(r["points"]) < 3 for r in rows),
            "none": sum(not r["points"] for r in rows),
            "closed_sections": sum(r["closed"] for r in rows),
            "load_and_inference_median_s": float(np.median([r["seconds"] for r in rows])),
            "rotation": {"scans": len(checks), "same_landmarks": sum(c["same_landmarks"] for c in checks),
                         "compared_points": len(displacements), "max_displacement_mm": max(displacements, default=None)},
            "baseline_all_three": sum(r["baseline"] == 3 for r in rows),
            "per_landmark": {k: sum(k in r["points"] for r in rows) for k in LANDMARKS},
            "with_expert_reference": sum(r["expert"] for r in rows),
            "expert_error_mm": {k: [r["errors"][k] for r in rows if k in r["errors"]] for k in LANDMARKS}}


def scan_hashes(folder):
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.rglob("*.stl")
            if path.is_file() and path.resolve().is_relative_to(folder)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--holdout-dir", type=Path,
                        help="Fit on every training STL and evaluate on a separate directory")
    parser.add_argument("--evaluate-model", type=Path,
                        help="Evaluate existing weights on the selected holdout or internal split")
    parser.add_argument("--output", type=Path, default=atlas.default_path())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patient-groups", type=Path, help="Private JSON mapping STL SHA-256 to patient ID")
    parser.add_argument("--expert-queue-root", type=Path,
                        help="Opt in to approved section reviews; requires --patient-groups")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.expert_queue_root is not None and args.patient_groups is None:
        parser.error("Approved expert queue training requires --patient-groups")
    global _EXPERT_QUEUE, _QUEUE_CASES
    if args.expert_queue_root is not None:
        from .expert_queue import ExpertQueue
        _EXPERT_QUEUE = ExpertQueue(args.expert_queue_root)
        section_cases = (case for case in _EXPERT_QUEUE.list_cases(status="approved")
                         if case["protocol"] == "section" and not case["synthetic"])
        _QUEUE_CASES = {}
        for case in section_cases:
            current = _QUEUE_CASES.get(case["sha256"])
            if current is None or case["updated_at"] > current["updated_at"]:
                _QUEUE_CASES[case["sha256"]] = case
    else:
        _EXPERT_QUEUE, _QUEUE_CASES = None, {}
    folder = args.training_dir.resolve()
    if folder.name != "сканы для обучения":
        parser.error("Select the partner directory «сканы для обучения»")
    training_hashes = scan_hashes(folder)
    if len(training_hashes) < 5 or args.jobs < 1:
        parser.error("At least five scans and one worker required")
    if len(set(training_hashes.values())) != len(training_hashes):
        parser.error("Duplicate STL content in training folder; review patient grouping")

    holdout_hashes = {}
    if args.holdout_dir is not None:
        holdout = args.holdout_dir.resolve()
        if holdout.is_relative_to(folder) or folder.is_relative_to(holdout):
            parser.error("Training and holdout directories must be separate and non-nested")
        holdout_hashes = scan_hashes(holdout)
        if not holdout_hashes:
            parser.error("The holdout directory must contain at least one STL")
        if len(set(holdout_hashes.values())) != len(holdout_hashes):
            parser.error("Duplicate STL content in the holdout directory")
        if set(training_hashes.values()).intersection(holdout_hashes.values()):
            parser.error("The same STL content is present in the training and holdout directories")

    hashes = training_hashes | holdout_hashes
    groups = {scan_hash: scan_hash for scan_hash in hashes.values()}
    if args.patient_groups:
        groups = json.loads(args.patient_groups.read_text(encoding="utf-8-sig"))
        if (not isinstance(groups, dict) or set(groups) != set(hashes.values())
                or not all(isinstance(v, str) and v.strip() for v in groups.values())):
            parser.error("Patient map must identify the patient for every input STL SHA-256")

    def split_order(value):
        return hashlib.sha256(f"{args.seed}/{value}".encode()).digest()

    paths = sorted(training_hashes, key=lambda path: split_order(hashes[path]))
    if holdout_hashes:
        fit_groups = {groups[value] for value in training_hashes.values()}
        if fit_groups.intersection(groups[value] for value in holdout_hashes.values()):
            parser.error("The same patient is present in the training and holdout directories")
        fitting = paths
        validation = sorted(holdout_hashes, key=lambda path: split_order(hashes[path]))
        hash_key, metrics_key = "holdout_hashes", "holdout"
    else:
        ordered = sorted(set(groups.values()), key=split_order)
        if len(ordered) < 2:
            parser.error("At least two independent groups required")
        fit_groups = set(ordered[:int(len(ordered) * .8)])
        fitting = [p for p in paths if groups[hashes[p]] in fit_groups]
        validation = [p for p in paths if groups[hashes[p]] not in fit_groups]
        hash_key, metrics_key = "validation_hashes", "internal_validation"
    validation_hashes = [hashes[p] for p in validation]

    if args.evaluate_model:
        model = atlas.read_model(args.evaluate_model)
        result = {"model": model["atlas_id"], hash_key: validation_hashes,
                  metrics_key: evaluate(validation, model, args.jobs)}
        directory = atlas.default_path().parent
        directory.mkdir(parents=True, exist_ok=True)
        report = directory / (model["atlas_id"] + "-app-evaluation.json")
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result[metrics_key]), flush=True)
        print(report)
        return
    print(f"Learning from {len(fitting)} training scans; {metrics_key}: {len(validation)}.", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        cases = list(pool.map(prepare, fitting))
    model, stats = fit(cases, args.seed)
    del cases
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, suffix=".npz", delete=False) as stream:
        np.savez_compressed(stream, **model)
        staged = Path(stream.name)
    try:
        loaded = atlas.read_model(staged)
        print(json.dumps(stats, ensure_ascii=False), flush=True)
        validation_stats = evaluate(validation, loaded, args.jobs)
        report = {"model": loaded["atlas_id"], "seed": args.seed, "training": stats,
                  "split_unit": "patient" if args.patient_groups else "unique_scan",
                  metrics_key: validation_stats, "fit_hashes": [hashes[p] for p in fitting],
                  hash_key: validation_hashes}
        dest.with_name(loaded["atlas_id"] + ".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(staged, dest)
        print(json.dumps(validation_stats, ensure_ascii=False), flush=True)
        print(dest)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
