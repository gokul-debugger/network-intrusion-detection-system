"""Contracts for the archived research release; no model fitting or raw inputs."""

import hashlib
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence():
    return json.loads((ROOT / "docs/cicids2017_baseline.json").read_text())


def test_release_keeps_the_original_experiment_identity(evidence):
    assert evidence["schema_version"] == 1
    assert evidence["release_id"] == "cicids2017-baseline-v1"
    assert evidence["archived_evaluation_version"] == "cicids2017-binary-v1-draft"
    metadata = json.loads((ROOT / "docs/cicids2017_release.json").read_text())
    assert evidence["dataset"] == metadata["dataset"]
    assert evidence["archive_sha256"] == metadata["archive_sha256"]
    for digest in evidence["evidence_sha256"].values():
        assert re.fullmatch(r"[a-f0-9]{64}", digest)


def test_cohort_accounting_and_capture_order(evidence):
    cohort = evidence["cohort"]
    assert cohort["raw_rows"] == (
        cohort["quarantined_rows"] + cohort["overlap_purged_rows"] + cohort["retained_rows"]
    )
    assert sum(cohort[role]["rows"] for role in ("fit", "validation", "test")) == cohort["retained_rows"]
    assert cohort["fit"]["days"] == ["Monday", "Tuesday", "Wednesday"]
    assert cohort["validation"]["days"] == ["Thursday"]
    assert cohort["test"]["days"] == ["Friday"]
    for role in ("fit", "validation", "test"):
        assert 0 < cohort[role]["groups"] <= cohort[role]["rows"]
    assert re.fullmatch(r"[a-f0-9]{64}", evidence["membership_sha256"])


def test_selection_is_the_archived_validation_winner(evidence):
    policy = evidence["protocol"]
    assert policy["attempted_policy"] == "observed-behaviour"
    assert policy["predictors"] == 80 and policy["ports_included"] is False
    assert policy["refit_on_validation"] is False
    assert policy["test_used_for_selection"] is False
    assert policy["automatic_promotion"] is False
    selection = evidence["selection"]
    winner = max(
        (c for c in selection["candidates"] if c["eligible"]),
        key=lambda c: c["validation_group_balanced_f1"],
    )
    assert winner["model"] == selection["model"] == "Logistic Regression"
    assert winner["threshold"] == selection["threshold"] == 0.011275872858215935
    assert evidence["selected_validation"]["threshold"] == selection["threshold"]
    assert evidence["test"]["selected_threshold"]["threshold"] == selection["threshold"]
    assert evidence["test"]["default_0_5"]["threshold"] == 0.5
    # A better test reference score must not silently replace the validation choice.
    assert evidence["test"]["default_0_5"]["group_balanced_metrics"]["f1"] > (
        evidence["test"]["selected_threshold"]["group_balanced_metrics"]["f1"]
    )


@pytest.mark.parametrize("report_name", ["selected_threshold", "default_0_5"])
@pytest.mark.parametrize("metric_name", ["row_metrics", "group_balanced_metrics"])
def test_published_metrics_match_their_confusion_masses(evidence, report_name, metric_name):
    report = evidence["test"][report_name]
    assert report["rows"] == evidence["cohort"]["test"]["rows"]
    assert report["groups"] == evidence["cohort"]["test"]["groups"]
    support = report["group_support"]
    assert support["benign_groups"] + support["attack_groups"] - support["mixed_target_groups"] == report["groups"]
    metrics = report[metric_name]
    tn, fp, fn, tp = (metrics["confusion"][k] for k in ("tn", "fp", "fn", "tp"))
    total = tn + fp + fn + tp
    assert total == pytest.approx(report["rows"], rel=1e-9)
    for name, expected in {
        "accuracy": (tn + tp) / total, "precision": tp / (tp + fp),
        "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (tn + fp),
    }.items():
        assert metrics[name] == pytest.approx(expected, rel=1e-9)
    assert 0 <= metrics["average_precision"] <= 1
    assert 0 <= metrics["roc_auc"] <= 1


def test_failure_cases_cannot_disappear_from_the_release(evidence):
    report = evidence["test"]["selected_threshold"]
    categories = report["per_category"]
    assert sum(c["rows"] for c in categories.values()) == report["rows"]
    assert categories["BENIGN"]["measure"] == "false_positive_rate"
    assert categories["Botnet"]["rows"] == categories["Botnet"]["groups"] == 736
    assert categories["Botnet"]["row_rate"] == categories["Botnet"]["group_balanced_rate"] == 0
    assert categories["Portscan"]["row_rate"] == pytest.approx(0.9162926080997825)
    assert categories["Portscan"]["group_balanced_rate"] == pytest.approx(0.20485271606384167)
    validation = evidence["selected_validation"]["per_category"]
    for category in ("Web Attack - Brute Force", "Web Attack - XSS"):
        assert validation[category]["row_rate"] == validation[category]["group_balanced_rate"] == 0
    for category in ("Botnet", "DDoS", "Portscan"):
        assert categories[category]["measure"] == "attack_detection_recall"
    for name in ("README.md", "docs/cicids2017_baseline.md"):
        text = (ROOT / name).read_text()
        assert "0.00%" in text and "20.49%" in text and "736" in text


def test_runtime_source_is_the_evaluated_implementation(evidence):
    expected_files = {
        "src/cicids2017.py", "src/cicids2017_protocol.py", "src/cicids2017_metrics.py",
        "src/cicids2017_binary.py", "scripts/evaluate_cicids2017.py", "requirements-cicids2017.txt",
    }
    assert set(evidence["runtime_source_sha256"]) == expected_files
    for name, expected in evidence["runtime_source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_aggregate_is_path_free_and_does_not_claim_dataset_rights(evidence):
    distribution = evidence["distribution"]
    assert distribution["contents"] == ["code", "documentation", "aggregate metrics"]
    for key in (
        "public_dataset_redistribution_cleared", "raw_data_included",
        "row_predictions_included", "model_bundle_included", "ctu_work_included",
    ):
        assert distribution[key] is False
    text = json.dumps(evidence, allow_nan=False)
    assert not re.search(r"/Users/|/private/|/tmp/|[A-Z]:\\", text)
    assert "redistribution permissions remain unresolved" in (ROOT / "docs/cicids2017_baseline.md").read_text()


def test_ci_installs_the_parquet_dependency_for_research_tests():
    workflow = (ROOT / ".github/workflows/evaluation-tests.yml").read_text()
    assert "-r requirements-cicids2017.txt" in workflow
    assert "pyarrow" in (ROOT / "requirements-cicids2017.txt").read_text()
