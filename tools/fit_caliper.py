"""Fit broad caliper search regions from the 100 unlabelled development STLs.

The fitted points are geometric *proxies*, not clinical annotations. Cached
orientation JSON may save time, but only its frame and source hash are read;
without it the bundled face model supplies the same orientation convention.
No measurement, annotation, clinical target, or demonstration scan is read.

Example (from mvp/):
  python tools/fit_caliper.py --development-dir "../сканы для обучения" \
      --orientation-cache "%LOCALAPPDATA%/Saigak-Orto/reviews/all-110-20261120-aab0df36/rows" \
      --output saigak_orto/models/caliper-population.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saigak_orto.atlas_model import installed_path, predict, read_model, surface_sample
from saigak_orto.atlas_landmarks import _sellion
from saigak_orto.atlas_pose import _normalise
from saigak_orto.geometry import GeometryError, load_stl


REGIONS = ("AboveEarL", "AboveEarR", "Glabella", "Opisthocranion",
           "FrontotemporaleL", "FrontotemporaleR", "LambdoidL", "LambdoidR")


def frame_from_dict(data):
    if not isinstance(data, dict):
        return None
    try:
        axes = np.column_stack([data[k] for k in ("left", "anterior", "superior")]).astype(float)
    except (KeyError, TypeError, ValueError):
        return None
    if axes.shape != (3, 3) or not np.isfinite(axes).all():
        return None
    if np.max(np.abs(axes.T @ axes - np.eye(3))) > .025 or np.linalg.det(axes) > -.95:
        return None
    return axes


def candidate(q, lo, span, name, root=None):
    """Observed surface proxy inside a deliberately broad anatomical band."""
    u = (q - lo) / span
    x, y, z = u.T
    root_z = None if root is None else (root[2] - lo[2]) / span[2]
    if name.startswith("AboveEar"):
        side = 1 if name.endswith("L") else -1
        mask = ((side * (x - .5) > .18) & (.16 < y) & (y < .78) & (.48 < z) & (z < .76))
        score = side * x
        upper = True
    elif name == "Glabella":
        if root_z is None:
            return None
        mask = ((abs(x - .5) < .075) & (y > .58) &
                (root_z + .01 < z) & (z < root_z + .11))
        score, upper = y, True
    elif name == "Opisthocranion":
        if root_z is None:
            return None
        mask = ((abs(x - .5) < .13) & (y < .47) &
                (root_z + .01 < z) & (z < root_z + .11))
        score, upper = y, False
    elif name.startswith("Frontotemporale"):
        if root_z is None:
            return None
        side = 1 if name.endswith("L") else -1
        # An outer brow region sits lateral to the observed ocular centers.
        # This broad geometric band was set from development face evidence;
        # the actual proxy is still selected from unlabelled surface relief.
        mask = ((.25 < side * (x - .5)) & (side * (x - .5) < .38) &
                (y > .54) & (root_z + .01 < z) & (z < root_z + .15))
        score, upper = y, True
    else:
        side = 1 if name.endswith("L") else -1
        mask = ((.13 < side * (x - .5)) & (side * (x - .5) < .38) &
                (y < .48) & (.58 < z) & (z < .84))
        score, upper = y, False
    ids = np.flatnonzero(mask)
    if len(ids) < 25:
        return None
    cut = np.quantile(score[ids], .95 if upper else .05)
    edge = ids[score[ids] >= cut] if upper else ids[score[ids] <= cut]
    if len(edge) < 2:
        return None
    middle = np.median(q[edge], axis=0)
    return q[edge[np.argmin(np.sum((q[edge] - middle) ** 2, axis=1))]]


def distribution(rows):
    values = np.asarray(rows, dtype=float)
    center = np.median(values, axis=0)
    mad = 1.4826 * np.median(np.abs(values - center), axis=0)
    bounds = np.quantile(values, [.05, .95], axis=0)
    return {"n": len(values), "center": center.round(6).tolist(),
            "spread": mad.round(6).tolist(), "bounds_05_95": bounds.round(6).tolist()}


def cached_frame(folder, index, digest, expected_model):
    path = folder / f"{index}.json"
    if not path.is_file():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row.get("id") != index or row.get("split") != "development" or
            row.get("sha256") != digest or row.get("model") != expected_model):
        raise ValueError(f"Orientation cache mismatch for development scan {index}")
    return frame_from_dict(row.get("orientation"))


def fit(folder, cache=None, expected_training_sha256=None):
    folder = folder.resolve()
    paths = sorted(folder.rglob("*.stl"), key=lambda path: int(path.stem) if path.stem.isdecimal() else -1)
    if (len(paths) != 100 or not all(p.stem.isdecimal() for p in paths) or
            sorted(int(p.stem) for p in paths) != list(range(1, 101))):
        raise ValueError("Exactly the numbered 1..100 development STLs are required; no demo files")
    hashes = {int(p.stem): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if len(set(hashes.values())) != 100:
        raise ValueError("Duplicate development STL content")
    joined = hashlib.sha256("".join(hashes[i] for i in range(1, 101)).encode()).hexdigest()
    if expected_training_sha256 is not None and joined.lower() != expected_training_sha256.lower():
        raise ValueError("The 100 STL hashes differ from --expected-training-sha256")
    model_path = installed_path()
    if model_path is None:
        raise ValueError("Bundled face orientation model is required")
    model = read_model(model_path)
    region_rows = {name: [] for name in REGIONS}
    span_rows = []
    frame_count = 0
    cache_count = 0
    for path in paths:
        index = int(path.stem)
        mesh = load_stl(path)
        origin, scale, _, _, _ = _normalise(mesh)
        sample = surface_sample(mesh)
        # Principal radii retain a shape summary even when the signed frame abstains.
        radii = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(sample.T)), 0)) / scale
        span_rows.append(radii)
        axes = cached_frame(cache, index, hashes[index], model["atlas_id"]) if cache else None
        if axes is not None:
            cache_count += 1
        else:
            axes = frame_from_dict(predict(mesh, model).orientation)
        if axes is None:
            print(f"{index}: orientation abstained", flush=True)
            continue
        frame_count += 1
        q = (sample - origin) @ axes / scale
        lo, hi = np.quantile(q, [.01, .99], axis=0)
        span = hi - lo
        if np.min(span) <= 0:
            continue
        root = None
        vertex_q = (mesh.vertices - origin) @ axes / scale
        vertex_lo, vertex_hi = np.quantile(vertex_q, [.01, .99], axis=0)
        try:
            root_index, _, _ = _sellion(vertex_q, (vertex_lo[0] + vertex_hi[0]) / 2,
                                        vertex_lo, vertex_hi - vertex_lo, None)
            proposed = vertex_q[root_index]
            relative = (proposed - vertex_lo) / (vertex_hi - vertex_lo)
            # Gross inversion/crop guard: a nasal-root proxy belongs to the
            # central lower face, not the chin, crown, or occipital surface.
            if abs(relative[0] - .5) < .12 and relative[1] > .57 and .18 < relative[2] < .68:
                root = proposed
        except GeometryError:
            pass
        supported = 0
        for name in REGIONS:
            point = candidate(q, lo, span, name, root)
            if point is not None:
                region_rows[name].append(point)
                supported += 1
        print(f"{index}: oriented; {supported}/8 proxies", flush=True)
    if (frame_count < 90 or
            any(len(region_rows[name]) < (60 if name in
                {"Glabella", "Opisthocranion", "FrontotemporaleL", "FrontotemporaleR"} else 90)
                for name in REGIONS)):
        raise ValueError("Insufficient oriented surface support for population fit")
    result = {
        "format": "caliper-population-v1",
        "coordinate_frame": "(surface_point - area_weighted_origin) @ pose.axes / area_weighted_scale",
        "intended_use": "Broad unlabeled geometric search prior; each point needs independent surface evidence and human review",
        "source": {"development_stls": 100, "unique_sha256": 100,
                   "ordered_hash_set_sha256": joined, "oriented": frame_count,
                   "orientation_model": model["atlas_id"],
                   "demo_stls": 0,
                   "clinical_labels": 0},
        "rotation_invariant_principal_radii": distribution(span_rows),
        "regions": {name: distribution(region_rows[name]) for name in REGIONS},
    }
    print(f"Cached orientation frames used: {cache_count}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-dir", required=True, type=Path)
    parser.add_argument("--orientation-cache", type=Path)
    parser.add_argument("--expected-training-sha256", help="Optional aggregate digest for a fixed development corpus")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.expected_training_sha256 is not None and (
            len(args.expected_training_sha256) != 64 or
            any(c not in "0123456789abcdefABCDEF" for c in args.expected_training_sha256)):
        parser.error("--expected-training-sha256 must be a SHA-256 hex digest")
    output = fit(args.development_dir, args.orientation_cache, args.expected_training_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}: {output['source']}")


if __name__ == "__main__":
    main()
