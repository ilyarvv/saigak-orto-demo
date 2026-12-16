import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from saigak_orto import atlas_train


def test_release_weights_take_precedence_over_a_previous_local_training_run(tmp_path, monkeypatch):
    model = atlas_train.atlas
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    previous_weights = model.default_path()
    previous_weights.parent.mkdir(parents=True)
    previous_weights.write_bytes(b"previous user's atlas")
    assert model.installed_path() == Path(model.__file__).with_name("models") / "surface-atlas-v3.npz"
    monkeypatch.setattr(model, "__file__", str(tmp_path / "standalone" / "atlas_model.py"))
    assert model.installed_path() == previous_weights


@pytest.fixture
def scan_folders(tmp_path):
    training = tmp_path / "сканы для обучения"
    holdout = tmp_path / "сканы для проверки"
    for directory, count in ((training, 5), (holdout, 2)):
        directory.mkdir()
        for index in range(count):
            (directory / f"{index}.stl").write_text(f"{directory.name} {index}", encoding="utf-8")
    return training, holdout


@pytest.mark.parametrize("external_holdout", [False, True])
def test_report_records_exact_scans_used_for_training_and_evaluation(
    scan_folders, tmp_path, monkeypatch, external_holdout,
):
    training, holdout = scan_folders
    output = tmp_path / "atlas.npz"
    args = ["atlas_train", "--training-dir", str(training), "--output", str(output)]
    if external_holdout:
        args.extend(["--holdout-dir", str(holdout)])
    monkeypatch.setattr(sys, "argv", args)

    fit_scans = []
    evaluated_scans = []

    def fit(cases, seed):
        fit_scans.extend(cases)
        return {"weights": np.array([seed])}, {"fit_scans": len(cases)}

    def evaluate(paths, model, jobs):
        evaluated_scans.extend(paths)
        return {"scans": len(paths)}

    monkeypatch.setattr(atlas_train, "prepare", lambda path: path)
    monkeypatch.setattr(atlas_train, "fit", fit)
    monkeypatch.setattr(atlas_train, "evaluate", evaluate)
    monkeypatch.setattr(atlas_train.atlas, "read_model", lambda path: {"atlas_id": "test-atlas"})

    atlas_train.main()

    assert output.is_file()
    assert set(fit_scans).isdisjoint(evaluated_scans)
    report = json.loads((tmp_path / "test-atlas.json").read_text(encoding="utf-8"))
    if external_holdout:
        assert set(fit_scans) == set(training.glob("*.stl"))
        assert set(evaluated_scans) == set(holdout.glob("*.stl"))
        assert report["holdout"] == {"scans": 2}
        assert report["holdout_hashes"] == [hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in evaluated_scans]
    else:
        assert len(fit_scans) == 4
        assert set(fit_scans + evaluated_scans) == set(training.glob("*.stl"))
        assert report["internal_validation"] == {"scans": 1}
    assert report["fit_hashes"] == [hashlib.sha256(p.read_bytes()).hexdigest() for p in fit_scans]


def test_rejects_copied_scan_across_directories(scan_folders, monkeypatch, capsys):
    training, holdout = scan_folders
    (holdout / "copy.stl").write_bytes((training / "0.stl").read_bytes())
    monkeypatch.setattr(sys, "argv", ["atlas_train", "--training-dir", str(training),
                                     "--holdout-dir", str(holdout)])

    with pytest.raises(SystemExit) as error:
        atlas_train.main()

    assert error.value.code == 2
    assert "The same STL content is present" in capsys.readouterr().err


def test_rejects_same_patient_across_directories(scan_folders, tmp_path, monkeypatch, capsys):
    training, holdout = scan_folders
    patients = {hashlib.sha256(path.read_bytes()).hexdigest(): path.stem
                for directory in scan_folders for path in directory.glob("*.stl")}
    patient_map = tmp_path / "patients.json"
    patient_map.write_text(json.dumps(patients), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["atlas_train", "--training-dir", str(training),
                                     "--holdout-dir", str(holdout), "--patient-groups", str(patient_map)])

    with pytest.raises(SystemExit) as error:
        atlas_train.main()

    assert error.value.code == 2
    assert "The same patient is present" in capsys.readouterr().err
