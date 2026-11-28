import hashlib
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS
from src.dashboard_inputs import parse_connection_csv, safe_csv
from src.legacy_dashboard import CLASSES, DEFAULT_BUNDLE, load_legacy_bundle


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_HASHES = {
    "binary.pkl": "23a1b011042dcc995b508549ae1a1f3b9a0683a81c681d059db9638d38d1a6d3",
    "multiclass.pkl": "b1aed563c74d2b37688dc2c53f203b2a3c8654fbb460f036f8addbb8450e4a15",
    "examples.csv": "e6847ecccff515f1afbb4ca76a0a5c7b3a78edd3becf579b9abf79f4445682a1",
}


@pytest.fixture(scope="module")
def legacy():
    return load_legacy_bundle()


def test_release_copies_preserve_the_original_notebook_bytes():
    for name, expected in ORIGINAL_HASHES.items():
        assert hashlib.sha256((DEFAULT_BUNDLE / name).read_bytes()).hexdigest() == expected


def test_legacy_predictions_match_all_frozen_original_outputs(legacy):
    result = legacy.predict(legacy.examples[FEATURE_COLUMNS])
    reference = json.loads((DEFAULT_BUNDLE / "reference_predictions.json").read_bytes())
    for task, classes in CLASSES.items():
        assert result[f"{task}_prediction"].tolist() == reference[task]["prediction"]
        np.testing.assert_allclose(result[[f"{task}_p_{label}" for label in classes]],
                                   reference[task]["probabilities"], rtol=0, atol=1e-12)
    assert result.binary_prediction.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
    assert result.multiclass_prediction.tolist() == ["normal"] * 5 + ["dos", "dos", "probe", "normal", "normal"]


def test_legacy_exported_inputs_are_accepted_by_the_upgrade(legacy):
    features = legacy.examples[FEATURE_COLUMNS]
    parsed = parse_connection_csv(safe_csv(features))
    assert len(parsed) == 10 and list(parsed.columns) == FEATURE_COLUMNS
    assert not any(name in parsed for name in ["binary_label", "attack_category", "attack_type"])
    pd.testing.assert_frame_equal(legacy.predict(parsed), legacy.predict(features))


@pytest.mark.parametrize("filename", ["binary.pkl", "multiclass.pkl", "examples.csv", "reference_predictions.json"])
def test_corrupt_legacy_assets_are_rejected_before_deserialization(tmp_path, monkeypatch, filename):
    target = tmp_path / "bundle"
    shutil.copytree(DEFAULT_BUNDLE, target)
    (target / filename).write_bytes(b"corrupt")
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Corrupt assets must never be loaded"))
    with pytest.raises(ValueError, match="checksum"):
        load_legacy_bundle(target)


def test_legacy_asset_paths_cannot_be_added_to_the_manifest(tmp_path, monkeypatch):
    target = tmp_path / "bundle"
    shutil.copytree(DEFAULT_BUNDLE, target)
    manifest = json.loads((target / "manifest.json").read_bytes())
    manifest["files_sha256"]["../private.pkl"] = "bad"
    (target / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(joblib, "load", lambda *args: pytest.fail("Unexpected paths must not load"))
    with pytest.raises(ValueError, match="Unexpected or missing"):
        load_legacy_bundle(target)


def test_legacy_dependencies_match_the_frozen_release(legacy):
    pins = dict(line.split("==") for line in (ROOT / "app/legacy/requirements.txt").read_text().splitlines())
    for name, expected in legacy.manifest["model_packages"].items():
        assert pins[name] == expected


def test_legacy_app_preserves_predictions_without_server_file_controls(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src import web_traffic

    def forbidden(*args, **kwargs):
        pytest.fail("The hosted original demo must not read or append server logs")

    monkeypatch.setattr(web_traffic, "append_simulated_traffic", forbidden)
    monkeypatch.setattr(web_traffic, "load_access_log", forbidden)
    app = AppTest.from_file(str(ROOT / "app/legacy/app.py"), default_timeout=30).run()
    assert not app.exception and not app.error and not app.text_input
    assert [metric.value for metric in app.metric[:2]] == ["Normal", "NORMAL"]
    app.selectbox[0].set_value(5).run()
    assert not app.exception and [metric.value for metric in app.metric[:2]] == ["Attack", "DOS"]
    next(button for button in app.button if button.label == "Refresh demo traffic").click().run()
    assert not app.exception and app.session_state["legacy_log_seed"] == 43
    other = AppTest.from_file(str(ROOT / "app/legacy/app.py"), default_timeout=30).run()
    assert "legacy_log_seed" not in other.session_state


def test_export_requires_trust_and_refuses_to_overwrite_the_bundle():
    from scripts.export_legacy_dashboard_bundle import export_bundle
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DEFAULT_BUNDLE.iterdir()}
    with pytest.raises(ValueError, match="trust"):
        export_bundle()
    with pytest.raises(FileExistsError, match="already exists"):
        export_bundle(trust_models=True)
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DEFAULT_BUNDLE.iterdir()}
    assert before == after
