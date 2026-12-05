from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from src import cicids2017_binary as runner
from src.cicids2017 import CICProtocol, SOURCE_COLUMNS, SOURCE_DATES, feature_fingerprints, prepare_chunk
from src.cicids2017_protocol import partition_support, temporal_membership


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def protocol():
    return runner.BinaryProtocol("observed-behaviour", include_lightgbm=False)


@pytest.fixture
def frozen_factory(tmp_path):
    def make(name="fixture", flip_test=False):
        root = tmp_path / name
        project, raw, study = root / "project", root / "raw", root / "membership"
        raw.mkdir(parents=True)
        study.mkdir()
        for filename in runner.SOURCE_PATHS:
            target = project / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / filename, target)
        policy = CICProtocol(attempted_policy="observed-behaviour")
        release = {"files": {}, "rows": 40, "columns": 91}
        batches = []
        for day, (filename, date) in enumerate(SOURCE_DATES.items(), 1):
            rows = []
            for i in range(8):
                attack = bool((i // 2) % 2)
                if filename == "friday.csv" and flip_test:
                    attack = not attack
                row = dict.fromkeys(SOURCE_COLUMNS, "0")
                row.update({"id": str(i), "Flow ID": f"synthetic-{day}-{i}", "Src IP": "192.0.2.1", "Dst IP": "198.51.100.2",
                    "Src Port": str(day * 1000 + i // 2), "Dst Port": "443", "Protocol": "6",
                    "Timestamp": f"{date} 12:00:{i:02}.000000", "Flow Duration": "1000000",
                    "Flow Bytes/s": str(day * 100 + i // 2), "ICMP Code": "-1", "ICMP Type": "-1",
                    "Label": "FTP-Patator" if attack else "BENIGN", "Attempted Category": "-1"})
                rows.append(row)
            frame = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
            path = raw / filename
            frame.to_csv(path, index=False)
            release["files"][filename] = {"rows": 8, "bytes": path.stat().st_size, "sha256": runner.digest(path)}
            batch = prepare_chunk(frame, source_file=filename, row_offset=0, protocol=policy)
            metadata = batch.metadata.copy()
            metadata["feature_group"] = feature_fingerprints(batch.features, policy)
            metadata["attack_category"] = batch.attack_categories
            metadata["binary_label"] = batch.binary_labels
            batches.append(metadata)
        membership = pd.concat(batches)
        roles = temporal_membership(membership, membership.feature_group, policy)
        membership = membership.drop(columns="feature_group").join(roles)
        membership.to_parquet(study / "membership.parquet", index=True)
        (project / "docs/cicids2017_release.json").write_text(json.dumps(release))
        manifest = {"protocol": runner.PROTOCOL_VERSION, "release": release, "policy": asdict(policy),
                    "code_sha256": {name: runner.digest(project / name) for name in ("src/cicids2017.py", "src/cicids2017_protocol.py")}}
        audit = {"primary_label_support": partition_support(membership, membership.binary_label, membership.attack_category),
                 "prepared_rows": len(membership), "actual_rows": membership.partition.value_counts().to_dict(),
                 "independent_checks": {"rows_read_back": len(membership), "retained_cross_partition_groups": 0}}
        runner.write_json(study / "input_manifest.json", manifest)
        runner.write_json(study / "audit_report.json", audit)
        runner.write_json(study / "quarantine.json", [])
        complete = {"training_executed": False, "artifacts": {name: {"bytes": (study / name).stat().st_size,
                    "sha256": runner.digest(study / name)} for name in
                    ("membership.parquet", "input_manifest.json", "audit_report.json", "quarantine.json")}}
        runner.write_json(study / "COMPLETE.json", complete)
        return {"study": study, "raw": raw, "output": root / "new-output", "project": project,
                "sha": runner.digest(study / "membership.parquet"), "membership": membership, "release": release}
    return make


def arguments(fixture, protocol):
    return (fixture["study"], fixture["raw"], fixture["output"], fixture["project"], fixture["sha"], protocol)


def rewrite_membership(fixture, frame):
    frame.to_parquet(fixture["study"] / "membership.parquet", index=True)
    path = fixture["study"] / "COMPLETE.json"
    complete = json.loads(path.read_text())
    data = fixture["study"] / "membership.parquet"
    complete["artifacts"]["membership.parquet"] = {"bytes": data.stat().st_size, "sha256": runner.digest(data)}
    path.write_text(json.dumps(complete))
    fixture["sha"] = runner.digest(data)


def test_verification_does_not_fit_or_create_output(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    def fail(*a, **kw):
        pytest.fail("Verification must not fit any estimator")
    monkeypatch.setattr(runner.DummyClassifier, "fit", fail)
    monkeypatch.setattr(runner.LogisticRegression, "fit", fail)
    plan, membership = runner.make_plan(*arguments(fixture, protocol))
    assert plan["training_executed"] is False and len(membership) == 40
    assert plan["selection_metric"] == "validation dependency-group-balanced F1"
    assert not fixture["output"].exists()


@pytest.mark.parametrize("workers", [0, 3, True, 1.5])
def test_invalid_worker_limits(workers):
    with pytest.raises(ValueError):
        runner.BinaryProtocol("observed-behaviour", workers=workers)


@pytest.mark.parametrize("changes", [{"attempted_policy": "guess"}, {"include_lightgbm": 1},
    {"seed": True}, {"seed": 7}, {"seed": 42.0}, {"seed": "42"}])
def test_protocol_decisions_are_explicit(changes):
    with pytest.raises(ValueError):
        runner.BinaryProtocol(**{"attempted_policy": "observed-behaviour", **changes})


@pytest.mark.parametrize("part", ["membership.parquet", "input_manifest.json", "audit_report.json"])
def test_changed_frozen_artifacts_fail_before_training(frozen_factory, part):
    fixture = frozen_factory()
    with (fixture["study"] / part).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="identity"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])


def test_wrong_approved_digest_and_changed_preparation_code_fail(frozen_factory):
    fixture = frozen_factory()
    with pytest.raises(ValueError, match="approved"):
        runner.load_frozen_study(fixture["study"], "0" * 64, fixture["project"])
    with (fixture["project"] / "src/cicids2017.py").open("a") as stream:
        stream.write("\n# changed fixture\n")
    with pytest.raises(ValueError, match="implementation"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])


def test_frozen_artifact_traversal_and_symlinks_are_rejected(frozen_factory):
    fixture = frozen_factory()
    with pytest.raises(ValueError, match="Unsafe"):
        runner._safe_artifact(fixture["study"], "../outside")
    link = fixture["study"] / "linked.json"
    link.symlink_to(fixture["study"] / "input_manifest.json")
    with pytest.raises(ValueError, match="symbolic"):
        runner._safe_artifact(fixture["study"], link.name)


@pytest.mark.parametrize("which", ["project", "raw", "study"])
def test_output_cannot_touch_protected_trees(frozen_factory, which):
    fixture = frozen_factory()
    with pytest.raises(ValueError, match="outside"):
        runner.validate_destination(fixture[which] / "new", fixture["project"], fixture["study"], fixture["raw"])


def test_existing_and_symlink_output_rejected(frozen_factory):
    fixture = frozen_factory()
    fixture["output"].mkdir()
    sentinel = fixture["output"] / "sentinel"
    sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError):
        runner.validate_destination(fixture["output"], fixture["project"], fixture["study"], fixture["raw"])
    linked = fixture["output"].parent / "linked-output"
    linked.symlink_to(fixture["output"], target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        runner.validate_destination(linked / "new", fixture["project"], fixture["study"], fixture["raw"])
    assert sentinel.read_text() == "unchanged"


def test_overlap_is_rejected_even_if_artifact_is_rehashed(frozen_factory):
    fixture = frozen_factory()
    frame = fixture["membership"].copy()
    first = frame.index[frame.partition.eq("fit")][0]
    last = frame.index[frame.partition.eq("test")][0]
    frame.loc[last, "feature_group"] = frame.loc[first, "feature_group"]
    rewrite_membership(fixture, frame)
    with pytest.raises(ValueError, match="overlapping"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])


def test_inconsistent_targets_and_missing_rows_fail(frozen_factory):
    fixture = frozen_factory()
    frame = fixture["membership"].copy()
    frame.iloc[0, frame.columns.get_loc("binary_label")] = 1
    rewrite_membership(fixture, frame)
    with pytest.raises(ValueError, match="targets"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])
    rewrite_membership(fixture, fixture["membership"].iloc[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])


def test_whole_groups_cannot_move_between_capture_day_roles(frozen_factory):
    fixture = frozen_factory()
    frame = fixture["membership"].copy()
    fitting = frame.index[frame.partition.eq("fit")][:2]
    testing = frame.index[frame.partition.eq("test")][:2]
    frame.loc[fitting, "partition"] = "test"
    frame.loc[testing, "partition"] = "fit"
    assert frame.partition.value_counts().to_dict() == fixture["membership"].partition.value_counts().to_dict()
    rewrite_membership(fixture, frame)
    with pytest.raises(ValueError, match="capture-day"):
        runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])


def test_raw_capture_and_reconstructed_vector_changes_fail(frozen_factory, protocol):
    fixture = frozen_factory()
    loaded, _, _ = runner.load_frozen_study(fixture["study"], fixture["sha"], fixture["project"])
    loaded.loc[loaded.partition.eq("fit"), "feature_group"] = "wrong"
    with pytest.raises(ValueError, match="fingerprints"):
        runner.load_partition("fit", loaded, fixture["raw"], fixture["release"], protocol)
    with (fixture["raw"] / "monday.csv").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="capture"):
        runner.make_plan(*arguments(fixture, protocol))


def test_probabilities_use_class_one_not_column_position():
    class Reversed:
        classes_ = np.array([1, 0])
        def predict_proba(self, X):
            return np.array([[.8, .2], [.1, .9]])
    assert runner.attack_probability(Reversed(), np.zeros((2, 2)), pd.Index(["a", "b"])).tolist() == [.8, .1]
    Reversed.classes_ = np.array([0])
    with pytest.raises(ValueError, match="both binary"):
        runner.attack_probability(Reversed(), np.zeros((2, 2)), pd.Index(["a", "b"]))


def test_complete_synthetic_run_freezes_selection_before_test(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    roles, transformers, fit_lengths = [], [], []
    load = runner.load_partition
    make_preprocessor = runner.make_preprocessor
    dummy_fit, logistic_fit = runner.DummyClassifier.fit, runner.LogisticRegression.fit
    def tracked_load(role, *values):
        roles.append(role)
        if role == "test":
            frozen = json.loads((fixture["output"] / "SELECTION_FROZEN.json").read_text())
            assert runner.digest(fixture["output"] / "selection.json") == frozen["selection_sha256"]
            assert runner.digest(fixture["output"] / "selected_pipeline.joblib") == frozen["pipeline_sha256"]
        return load(role, *values)
    def tracked_preprocessing(policy):
        transform = make_preprocessor(policy)
        transformers.append(transform)
        return transform
    def tracked_dummy(self, X, y, **kw):
        fit_lengths.append(len(y))
        assert np.mean(kw["sample_weight"]) == pytest.approx(1)
        return dummy_fit(self, X, y, **kw)
    def tracked_logistic(self, X, y, **kw):
        fit_lengths.append(len(y))
        return logistic_fit(self, X, y, **kw)
    monkeypatch.setattr(runner, "load_partition", tracked_load)
    monkeypatch.setattr(runner, "make_preprocessor", tracked_preprocessing)
    monkeypatch.setattr(runner.DummyClassifier, "fit", tracked_dummy)
    monkeypatch.setattr(runner.LogisticRegression, "fit", tracked_logistic)
    out = runner.build_evaluation(*arguments(fixture, protocol))
    assert roles == ["fit", "validation", "test"] and fit_lengths == [24, 24]
    assert len(transformers) == 1
    columns = transformers[0].transformers_[0][2]
    assert transformers[0].named_transformers_["numeric"].mean_[columns.index("Flow Bytes/s")] == pytest.approx(201.5)
    selection = json.loads((out / "selection.json").read_text())
    assert selection["refit_on_validation"] is False
    test = json.loads((out / "test_metrics.json").read_text())
    assert test["selected_threshold"]["rows"] == 8
    assert test["selected_threshold"]["threshold"] == selection["threshold"]
    complete = json.loads((out / "COMPLETE.json").read_text())
    assert complete["automatic_promotion"] is False
    assert all(runner.digest(out / name) == value for name, value in complete["files_sha256"].items())
    with pytest.raises(FileExistsError):
        runner.build_evaluation(*arguments(fixture, protocol))


def test_test_labels_cannot_change_the_selected_model_or_cutoff(frozen_factory, protocol):
    one, two = frozen_factory("one"), frozen_factory("two", flip_test=True)
    first, second = (runner.build_evaluation(*arguments(value, protocol)) for value in (one, two))
    a, b = (json.loads((path / "selection.json").read_text()) for path in (first, second))
    assert a == b


def test_failed_test_stage_has_no_completion_marker(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    original = runner.load_partition
    def fail_test(role, *values):
        if role == "test":
            assert (fixture["output"] / "SELECTION_FROZEN.json").exists()
            raise ValueError("simulated failure")
        return original(role, *values)
    monkeypatch.setattr(runner, "load_partition", fail_test)
    with pytest.raises(ValueError, match="simulated"):
        runner.build_evaluation(*arguments(fixture, protocol))
    assert not (fixture["output"] / "COMPLETE.json").exists()


def test_cli_defaults_to_verification_only(frozen_factory, monkeypatch, capsys):
    fixture = frozen_factory()
    spec = importlib.util.spec_from_file_location("cic_cli", ROOT / "scripts/evaluate_cicids2017.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "PROJECT_ROOT", fixture["project"])
    monkeypatch.setattr(cli, "build_evaluation", lambda *a: pytest.fail("No execute flag supplied"))
    cli.main(["--membership-study", str(fixture["study"]), "--expected-membership-sha256", fixture["sha"],
              "--raw-dir", str(fixture["raw"]), "--output-dir", str(fixture["output"]),
              "--attempted-policy", "observed-behaviour", "--without-lightgbm"])
    assert json.loads(capsys.readouterr().out)["training_executed"] is False
    assert not fixture["output"].exists()


def test_lightgbm_roster_is_bounded_and_not_silently_skipped(monkeypatch):
    pytest.importorskip("lightgbm")
    models = runner.candidate_estimators(runner.BinaryProtocol("observed-behaviour"))
    assert len(models) == 4
    for name, model in models.items():
        if name.startswith("LightGBM"):
            assert model.n_jobs == 2 and model.n_estimators == 200 and model.max_bin == 63
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    with pytest.raises(RuntimeError, match="Requested LightGBM"):
        runner.candidate_estimators(runner.BinaryProtocol("observed-behaviour"))


def test_full_lightgbm_roster_on_synthetic_rows_only(frozen_factory):
    pytest.importorskip("lightgbm")
    fixture = frozen_factory()
    out = runner.build_evaluation(*arguments(fixture, runner.BinaryProtocol("observed-behaviour")))
    selection = json.loads((out / "selection.json").read_text())
    assert len(selection["candidates"]) == 4
    assert all(row["eligible"] for row in selection["candidates"])


def test_nonconverged_candidate_is_ineligible(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    original = runner.LogisticRegression.fit
    def nonconverged(self, *a, **kw):
        result = original(self, *a, **kw)
        warnings.warn("synthetic convergence failure", runner.ConvergenceWarning)
        return result
    monkeypatch.setattr(runner.LogisticRegression, "fit", nonconverged)
    out = runner.build_evaluation(*arguments(fixture, protocol))
    selection = json.loads((out / "selection.json").read_text())
    assert selection["selected_model"] == "Prior baseline" and selection["baseline_won"]
    assert next(row for row in selection["candidates"] if row["model"] == "Logistic Regression")["eligible"] is False


def test_selection_artifact_changes_prevent_completion(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    original = runner.load_partition
    def tamper(role, *values):
        if role == "test":
            with (fixture["output"] / "selection.json").open("a") as stream:
                stream.write(" ")
        return original(role, *values)
    monkeypatch.setattr(runner, "load_partition", tamper)
    with pytest.raises(ValueError, match="Selection artifacts changed"):
        runner.build_evaluation(*arguments(fixture, protocol))
    assert not (fixture["output"] / "COMPLETE.json").exists()


def test_frozen_metadata_changes_during_execution_prevent_completion(frozen_factory, protocol, monkeypatch):
    fixture = frozen_factory()
    original = runner.load_partition
    def tamper(role, *values):
        if role == "test":
            with (fixture["study"] / "input_manifest.json").open("a") as stream:
                stream.write(" ")
        return original(role, *values)
    monkeypatch.setattr(runner, "load_partition", tamper)
    with pytest.raises(ValueError, match="preparation artifact changed"):
        runner.build_evaluation(*arguments(fixture, protocol))
    assert not (fixture["output"] / "COMPLETE.json").exists()


def test_attempted_target_sensitivity_is_explicit_and_nonmutating():
    frame = pd.DataFrame({"raw_label": ["BENIGN", "Botnet - Attempted", "Botnet"]})
    original = frame.copy(deep=True)
    assert runner._targets(frame, runner.BinaryProtocol("observed-behaviour")).tolist() == ["BENIGN", "BENIGN", "Botnet"]
    assert runner._targets(frame, runner.BinaryProtocol("attack-intent")).tolist() == ["BENIGN", "Botnet", "Botnet"]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("values", [[[.1, .2]], [[np.nan, .8]], [[-.1, 1.1]], [[.1, .2, .7]]])
def test_invalid_estimator_probabilities_fail(values):
    class Invalid:
        classes_ = np.array([0, 1])
        def predict_proba(self, X):
            return np.array(values)
    with pytest.raises(ValueError, match="invalid binary"):
        runner.attack_probability(Invalid(), np.zeros((1, 2)), pd.Index(["a"]))
