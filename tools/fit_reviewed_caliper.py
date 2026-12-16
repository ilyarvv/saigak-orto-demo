"""Fit an opt-in eight-landmark prior from local physician-reviewed queue versions.

The release geometric prior and predictor are unchanged. A complete patient map
for the 100 development and 10 reserved STL files is required before fitting.
Only approved, real development cases with a versioned review are training data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saigak_orto.atlas_pose import _normalise
from saigak_orto.expert_queue import ExpertQueue
from saigak_orto.geometry import LATERAL_TITLES, load_stl, measure_supraaural
from saigak_orto.reviewed_caliper import FORMAT, model_id
from saigak_orto.storage import load_annotation


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def numbered(folder: Path, first: int, last: int) -> dict[str, Path]:
    paths = list(folder.rglob("*.stl"))
    expected = list(range(first, last + 1))
    if len(paths) != len(expected) or sorted(int(p.stem) for p in paths if p.stem.isdecimal()) != expected:
        raise ValueError(f"Ожидаются ровно STL {first}–{last} в {folder}")
    result = {digest(path): path for path in paths}
    if len(result) != len(paths):
        raise ValueError("Повтор STL внутри выборки")
    return result


def fit_reviewed(queue: ExpertQueue, development: dict[str, Path], holdout: dict[str, Path],
                 patient_groups: dict[str, str]) -> dict:
    """Build a model from latest approved version of each development case."""
    if set(development) & set(holdout):
        raise ValueError("Одинаковый STL есть в обучении и контроле")
    if (set(patient_groups) != set(development) | set(holdout) or
            not all(isinstance(v, str) and v.strip() for v in patient_groups.values())):
        raise ValueError("Нужна полная карта пациентов для 100+10 SHA-256")
    train_patients = {patient_groups[sha] for sha in development}
    holdout_patients = {patient_groups[sha] for sha in holdout}
    if train_patients & holdout_patients:
        raise ValueError("Один пациент есть в обучении и контроле")
    samples = {name: [] for name in LATERAL_TITLES}
    used, skipped = [], []
    for case in queue.list_cases(status="approved"):
        if case["protocol"] != "supraaural":
            continue
        sha = case["sha256"]
        if sha in holdout:
            continue  # Reserved scans are never opened by this fitting path.
        if sha not in development:
            skipped.append({"case_id": case["case_id"], "reason": "outside_development"})
            continue
        if case["synthetic"]:
            skipped.append({"case_id": case["case_id"], "reason": "synthetic"})
            continue
        expected_key = hashlib.sha256(patient_groups[sha].encode()).hexdigest()
        if case.get("patient_key") not in (None, expected_key):
            raise ValueError("Ключ пациента в очереди не совпадает с картой выборок")
        reviews = case.get("review_versions", [])
        if not reviews:
            skipped.append({"case_id": case["case_id"], "reason": "no_review_version"})
            continue
        path = queue.root / "cases" / case["case_id"] / reviews[-1]["path"]
        annotation = load_annotation(path, expected_sha256=sha)
        if (annotation["synthetic"] or annotation["protocol"] != "supraaural" or
                not annotation["physician_reviewed"] or not annotation["landmarks_confirmed"] or
                set(annotation["lateral_points"]) != set(LATERAL_TITLES)):
            skipped.append({"case_id": case["case_id"], "reason": "ineligible_annotation"})
            continue
        mesh = load_stl(development[sha])
        if mesh.sha256 != sha:
            raise ValueError("STL изменился после проверки SHA-256")
        measurement = measure_supraaural(mesh, annotation["mm_per_unit"], annotation["lateral_points"])
        axes = np.column_stack((measurement.frame.left, measurement.frame.anterior,
                                measurement.frame.superior))
        origin, scale, _, _, _ = _normalise(mesh)
        for name in LATERAL_TITLES:
            point = np.asarray(annotation["lateral_points"][name], dtype=float)
            samples[name].append(((point - origin) @ axes / scale).tolist())
        used.append({"case_id": case["case_id"], "scan_sha256": sha,
                     "review_version": reviews[-1]["version"]})
    if not used:
        raise ValueError("Нет проверенных восьмиточечных случаев в обучающей выборке")
    regions = {}
    for name, rows in samples.items():
        values = np.asarray(rows, dtype=float)
        center = np.median(values, axis=0)
        spread = 1.4826 * np.median(np.abs(values - center), axis=0)
        regions[name] = {"n": len(rows), "center": center.round(8).tolist(),
                         "spread": spread.round(8).tolist()}
    payload = {"format": FORMAT, "source": {"clinical_labels": len(used),
               "development_stls": len(development), "reserved_stls": len(holdout),
               "split_unit": "patient", "used_reviews": used,
               "development_hashes": sorted(development), "reserved_hashes": sorted(holdout)},
               "regions": regions}
    payload["model_id"] = model_id(payload)
    payload["training_exclusions"] = skipped
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", type=Path)
    parser.add_argument("--development-dir", type=Path, required=True)
    parser.add_argument("--holdout-dir", type=Path, required=True)
    parser.add_argument("--patient-groups", type=Path, required=True,
                        help="Private JSON mapping every STL SHA-256 to anonymous patient ID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        development = numbered(args.development_dir, 1, 100)
        holdout = numbered(args.holdout_dir, 101, 110)
        patients = json.loads(args.patient_groups.read_text(encoding="utf-8-sig"))
        result = fit_reviewed(ExpertQueue(args.queue_root), development, holdout, patients)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"model_id": result["model_id"], "clinical_labels": result["source"]["clinical_labels"]}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
