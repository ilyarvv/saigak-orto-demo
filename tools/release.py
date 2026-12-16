"""Build the handoff from the working application, or verify an unpacked handoff."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


MANIFEST = Path("verification/release-manifest.json")
APPLICATION_VERSION = "6.4.1"
ATLAS_ID = "surface-atlas-v3-028f9f40916c"
MODEL = f"face-context-v{APPLICATION_VERSION}+{ATLAS_ID}"
TRAINING_MODEL = "face-context-v6.3+" + ATLAS_ID
TRAINING_SPLIT = {"fit_scans": 100, "holdout_scans": 10}
FIT_HASHES_SHA256 = "c62c7bc8ff35c1cf4a8b3c8e09d9405709c974f6e353f5ecad340236e80f6165"
HOLDOUT_HASHES_SHA256 = "5e5229aba3a64180498053cc17be24192759ff60607c1643f1eaac97eca2372a"
ORDERED_INPUT_HASH_SET = "5aa6d796873a440b7167289054bfd08ac8bd78583dbee506cc00025d7a080a4e"
WEIGHTS = "saigak_orto/models/surface-atlas-v3.npz"
WEIGHTS_SHA256 = "c3dcb0829de4992da517bbde7dfe75c94747ae7cc75ef39f348fd8022118d147"
CALIPER_WEIGHTS = "saigak_orto/models/caliper-population.json"
GUIDES = ("method.md", "pitch.md", "verification.md", "retraining.md", "face-localization.md",
          "api.md", "asymmetry.md", "stability.md", "expert-queue.md", "acceptance-110-summary.json",
          "status-5.2-5.3.md", "acceptance-6.3.json", "stability-6.3.json",
          "acceptance-6.4.json", "stability-6.4.json", "acceptance-6.4.1.json", "stability-6.4.1.json")
EVIDENCE = (
    "RESULTS.md", "release-training.json", "release-training-80-20-v6.3.2.json",
    "reference-training.json", "retraining-check.json",
    "train-100-holdout-10.json", "synthetic-validation.json", "synthetic-holdout.json",
    "caliper-validation.json",
)


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen_runtime(root):
    """Fingerprint predictors, bundled resources and source used in both audits."""
    package = root / "saigak_orto"
    paths = sorted(path for path in package.rglob("*")
                   if path.is_file() and path.suffix in {".py", ".json", ".npz", ".ply", ".onnx"})
    return {path.relative_to(root).as_posix(): checksum(path) for path in paths}


def verify_training_report(path):
    """Keep the active atlas tied to a disjoint 100/10 source audit."""
    report = json.loads(path.read_text(encoding="utf-8"))
    fit = report.get("fit_hashes")
    holdout = report.get("holdout_hashes")
    valid_digest = lambda value: isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value)
    if (report.get("model") != TRAINING_MODEL or report.get("seed") != 42
            or report.get("split_unit") != "unique_scan"
            or not isinstance(fit, list) or len(fit) != 100
            or not isinstance(holdout, list) or len(holdout) != 10
            or not all(map(valid_digest, fit + holdout))
            or len(set(fit)) != 100 or len(set(holdout)) != 10
            or set(fit).intersection(holdout)
            or hashlib.sha256("".join(fit).encode("ascii")).hexdigest() != FIT_HASHES_SHA256
            or hashlib.sha256("".join(holdout).encode("ascii")).hexdigest() != HOLDOUT_HASHES_SHA256
            or report.get("training", {}).get("fit_scans") != 100
            or report.get("holdout", {}).get("scans") != 10):
        raise ValueError("Atlas training report does not prove a disjoint 100/10 fit")
    return report


def verify_current_evidence(root):
    """Reject coverage measured with another runtime or another source tree."""
    acceptance = json.loads((root / "docs/acceptance-6.4.1.json").read_text(encoding="utf-8"))
    stability = json.loads((root / "docs/stability-6.4.1.json").read_text(encoding="utf-8"))
    if (acceptance.get("scans") != 110 or acceptance.get("development") != 100
            or acceptance.get("demo") != 10 or acceptance.get("errors") != 0
            or stability.get("model") != MODEL or stability.get("scans") != 10
            or stability.get("load_failed") != 0 or stability.get("seed") != 20261121
            or stability.get("variants") != ["original", "rigid", "noise_0.3"]
            or stability.get("noise_sigmas_mm") != [0.3]):
        raise ValueError("Acceptance or stability evidence is not for the current 6.4.1 release")
    frozen = acceptance.get("frozen_sha256")
    current = frozen_runtime(root)
    if frozen != {**current, "ordered_input_hash_set": ORDERED_INPUT_HASH_SET}:
        raise ValueError("Acceptance evidence differs from the current runtime or 110 STL inputs")
    if stability.get("frozen_sha256") != current:
        raise ValueError("Stability evidence differs from the current runtime")
    if frozen[WEIGHTS] != WEIGHTS_SHA256:
        raise ValueError("Acceptance evidence used different atlas weights")


def payload(root):
    """Only known program resources, synthetic examples and offline dependencies."""
    files = [
        root / name for name in ("run.cmd", "install-offline.cmd", "requirements.txt",
                                 "requirements-dev.txt", "tools/release.py", "tools/fit_caliper.py",
                                 "tools/check_caliper.py", "tools/check_all_scans.py", "tools/check_stability.py",
                                 "tools/fit_reviewed_caliper.py", "tools/export_supraaural_example.py",
                                 CALIPER_WEIGHTS, ".gitignore")
    ]
    files.extend((root / "saigak_orto").rglob("*.py"))
    for resource in ("models/surface-atlas-v3.npz", "models/face_detection_yunet_2023mar.onnx",
                     "models/face_detection_yunet_LICENSE.txt", "reference_head/landmark_patches.npz",
                     "reference_head/template_xy.ply", "reference_head/LICENSE.txt", "reference_head/NOTICE.md"):
        files.append(root / "saigak_orto" / resource)
    files.extend((root / "tests").rglob("*.py"))
    wheels = list((root / "wheelhouse").glob("*.whl"))
    if not wheels:
        raise ValueError(f"Offline dependencies missing from {root / 'wheelhouse'}")
    files.extend(wheels)
    files.extend(root / "docs" / guide for guide in GUIDES)
    for case in ("normal", "asymmetry", "rejected", "supraaural"):
        files.extend(root / "docs/examples" / f"demo-{case}.{ext}" for ext in ("pdf", "csv"))
    return {p.relative_to(root).as_posix(): p for p in files}


def verify(root):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    expected = manifest["files"]
    if (manifest.get("application_version") != APPLICATION_VERSION or manifest["model"] != MODEL
            or manifest.get("training_model") != TRAINING_MODEL
            or manifest.get("training_split") != TRAINING_SPLIT
            or manifest.get("fit_hashes_sha256") != FIT_HASHES_SHA256
            or manifest.get("holdout_hashes_sha256") != HOLDOUT_HASHES_SHA256
            or manifest.get("ordered_input_hash_set") != ORDERED_INPUT_HASH_SET
            or expected.get(WEIGHTS) != WEIGHTS_SHA256):
        raise ValueError("Model identity does not match the release")
    training = verify_training_report(root / "verification/release-training.json")
    stability = json.loads((root / "docs/stability-6.4.1.json").read_text(encoding="utf-8"))
    if sorted(stability["input_hashes"]) != sorted(training["holdout_hashes"]):
        raise ValueError("Stability inputs differ from the ten held-out STL files")
    verify_current_evidence(root)
    validation = json.loads((root / "verification/caliper-validation.json").read_text(encoding="utf-8"))
    if expected.get(CALIPER_WEIGHTS) != validation["weights_sha256"]:
        raise ValueError("Caliper weights differ from the validated weights")
    if expected.get("saigak_orto/caliper_landmarks.py") != validation["predictor_sha256"]:
        raise ValueError("Caliper predictor differs from the validated predictor")
    entries = set(payload(root)) | {"APP.md", "README.md"} | {"verification/" + name for name in EVIDENCE}
    if entries != set(expected):
        raise ValueError("Unexpected or missing release entries: " + ", ".join(sorted(entries ^ set(expected))))
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or checksum(path) != digest:
            raise ValueError(f"Missing or modified release file: {name}")
    print(f"{MODEL}: verified {len(expected)} files.", flush=True)
    return expected


def build(source, kit, archive):
    verify_current_evidence(source)
    sources = payload(source)
    sources["APP.md"] = source / "README.md"
    sources["README.md"] = kit / "README.md"
    sources.update({"verification/" + name: kit / "verification" / name for name in EVIDENCE})
    digests = {name: checksum(p) for name, p in sorted(sources.items())}
    if digests[WEIGHTS] != WEIGHTS_SHA256:
        raise ValueError("Bundled weights or training report belong to a different model")
    verify_training_report(sources["verification/release-training.json"])
    for name, src in sources.items():
        dest = kit / name
        if src != dest and (not dest.is_file() or checksum(dest) != digests[name]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    manifest = {"application_version": APPLICATION_VERSION, "model": MODEL,
                "training_model": TRAINING_MODEL, "training_split": TRAINING_SPLIT,
                "fit_hashes_sha256": FIT_HASHES_SHA256,
                "holdout_hashes_sha256": HOLDOUT_HASHES_SHA256,
                "ordered_input_hash_set": ORDERED_INPUT_HASH_SET,
                "default_section": "above", "files": digests}
    (kit / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify(kit)
    if archive:
        if archive.suffix.lower() != ".zip":
            raise ValueError("The archive must have the .zip extension")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=archive.parent) as temp:
            staged = Path(temp) / archive.name
            with ZipFile(staged, "w", compression=ZIP_DEFLATED) as output:
                for name in sorted([*digests, MANIFEST.as_posix()]):
                    entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    entry.compress_type = ZIP_STORED if name.endswith(".whl") else ZIP_DEFLATED
                    entry.create_system = 3
                    entry.external_attr = 0o100644 << 16
                    with (kit / name).open("rb") as src, output.open(entry, "w") as dest:
                        shutil.copyfileobj(src, dest)
            staged.replace(archive)
        print(archive.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Verify this extracted release against its manifest")
    pack = sub.add_parser("build", help="Sync the sibling reproducibility kit from mvp")
    pack.add_argument("--zip", type=Path, help="Also create the distributable ZIP")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.command == "verify":
        verify(root)
    else:
        if root.name != "mvp":
            parser.error("Build from the mvp source tree")
        build(root, root.parent / "reproducibility", args.zip)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
