"""Preview contracts exercise the frozen reference models without fitting."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS
from src.dashboard_bundle import DEFAULT_BUNDLE
from src.dashboard_inputs import MAX_UPLOAD_BYTES, demo_log
from ui_preview.server import create_app


@pytest.fixture(scope="module")
def client():
    from unittest.mock import patch
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from lightgbm import LGBMClassifier
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in DEFAULT_BUNDLE.iterdir() if path.is_file()}
    with patch.object(Pipeline, "fit", side_effect=AssertionError("No fitting")), patch.object(ColumnTransformer, "fit", side_effect=AssertionError("No fitting")), patch.object(StandardScaler, "fit", side_effect=AssertionError("No fitting")), patch.object(OneHotEncoder, "fit", side_effect=AssertionError("No fitting")), patch.object(LGBMClassifier, "fit", side_effect=AssertionError("No fitting")):
        with TestClient(create_app(), base_url="http://127.0.0.1:8530") as client:
            yield client
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}


def test_bootstrap_and_reference_prediction_parity(client):
    meta = client.get("/api/bootstrap").json()
    assert meta["dataset"] == "NSL-KDD" and len(meta["features"]) == 41
    data = client.get("/api/reference").json()
    assert len(data["rows"]) == 50
    by_id = {row["id"]: row for row in data["rows"]}
    release = client.app.state.bundle
    expected, _ = release.predict(release.examples[FEATURE_COLUMNS])
    np.testing.assert_array_equal([by_id[index]["attack_probability"] for index in range(50)], expected.attack_probability)
    for index in range(50):
        assert by_id[index]["features"] == release.examples.iloc[index][FEATURE_COLUMNS].to_dict()
    assert [row["reference_label"] for row in data["rows"][:5]] == ["normal", "dos", "probe", "r2l", "u2r"]


def test_manual_and_csv_use_identical_inference(client):
    frame = client.app.state.bundle.examples.iloc[:2][FEATURE_COLUMNS]
    features = frame.to_dict(orient="records")
    manual = client.post("/api/predict", json={"features": features, "threshold": .5})
    upload = client.post("/api/connections?threshold=.5", content=frame.to_csv(index=False).encode(), headers={"Content-Type": "text/csv"})
    assert manual.status_code == upload.status_code == 200
    assert manual.json() == upload.json()
    assert all(row["source_row"] is None for row in manual.json()["rows"])
    assert all(row["reference_label"] is None for row in manual.json()["rows"])


@pytest.mark.parametrize("threshold", ["nan", "inf", "-0.1", "1.1", "banana"])
def test_invalid_thresholds(client, threshold):
    assert client.get(f"/api/reference?threshold={threshold}").status_code == 422


@pytest.mark.parametrize("payload", [[], {}, {"features": []}, {"features": [{}]}, {"features": [], "model_path": "/tmp/not-allowed"}])
def test_invalid_prediction_inputs(client, payload):
    assert client.post("/api/predict", json=payload).status_code == 422


def test_body_size_nonfinite_and_content_type(client):
    assert client.post("/api/connections", content=b"x" * (MAX_UPLOAD_BYTES + 1)).status_code == 413
    assert client.post("/api/predict", content=b'{"features": NaN}', headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/api/predict", content=b"{}").status_code == 415
    assert client.post("/api/predict", content=b"{").status_code == 415
    assert client.post("/api/predict", content=b"{", headers={"Content-Type": "application/json"}).status_code == 422


def test_cross_origin_and_untrusted_hosts_are_rejected(client):
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    response = client.post("/api/predict", json={"features": []}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    response = client.post("/api/predict", json={"features": []}, headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


def test_static_security_and_no_server_file_access(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "script-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert client.get("/assets/../../pyproject.toml").status_code == 404
    assert client.get("/models/binary.joblib").status_code == 404
    assert client.get("/assets/vendor/lucide.min.js").status_code == 200
    assert client.get("/assets/plotly.js").status_code == 200


def test_benchmarks_are_frozen_and_harder_subset_is_explicit(client):
    release = client.app.state.bundle
    for key in ("historical_test", "harder_test"):
        data = client.get(f"/api/evidence?benchmark={key}").json()
        assert data["benchmark"] == key and data["metrics"] == release.metrics[key]
        assert data["threshold"] == release.manifest["binary_threshold"]
    assert client.get("/api/evidence?benchmark=other").status_code == 422


@pytest.mark.parametrize("task,label", [("binary", "1"), ("multiclass", "normal")])
def test_shap_additivity_uses_existing_models(client, task, label):
    features = client.app.state.bundle.examples.iloc[0][FEATURE_COLUMNS].to_dict()
    response = client.post("/api/explain", json={"features": features, "task": task, "label": label})
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["features"]) == 41
    assert result["error"] < 1e-5
    assert result["base"] + sum(row["contribution"] for row in result["features"]) == pytest.approx(result["output"], abs=1e-5)
    global_data = client.get(f"/api/importance?task={task}").json()
    assert global_data["sample_rows"] == 32 and global_data["background_rows"] == 64


def test_explanation_boundaries(client):
    assert client.post("/api/explain", json={"features": []}).status_code == 422
    assert client.post("/api/explain", json={"features": {}, "task": "bad"}).status_code == 422
    assert client.get("/api/importance?task=bad").status_code == 422


def test_log_masking_rules_and_input_boundaries(client):
    masked = client.get("/api/logs").json()
    plain = client.get("/api/logs?masked=false").json()
    assert masked["source"] == "synthetic" and masked["summary"]["requests"] == 180
    assert masked["summary"] == plain["summary"]
    assert all("/" in row["ip"] for row in masked["rows"])
    assert all("/" not in row["ip"] for row in plain["rows"])
    assert client.post("/api/logs", content=demo_log()).json()["source"] == "upload"
    assert client.post("/api/logs", content=b"invalid").status_code == 422
    assert client.get("/api/logs?seed=-1").status_code == 422
    assert client.get("/api/logs?masked=bad").status_code == 422


def test_template_and_inputs_are_not_saved_as_history(client):
    response = client.get("/api/template.csv")
    frame = pd.read_csv(__import__("io").BytesIO(response.content))
    assert list(frame.columns) == FEATURE_COLUMNS and len(frame) == 5
    assert "no-store" in response.headers["cache-control"]
    assert client.get("/api/history").status_code == 404
