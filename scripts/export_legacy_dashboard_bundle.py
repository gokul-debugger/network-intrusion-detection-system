"""Freeze copies of the original notebook models for a separate hosted demo."""

import argparse
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import warnings

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS  # noqa: E402
from src.dashboard_inputs import validate_connections  # noqa: E402


def export_bundle(trust_models=False):
    if trust_models is not True:
        raise ValueError("Explicit trust is required for executable notebook model files.")
    output = ROOT / "dashboard_assets/legacy_v1"
    if output.exists():
        raise FileExistsError("The frozen legacy bundle already exists; do not overwrite it.")
    sources = {
        "binary.pkl": ROOT / "Models/binary_intrusion_model.pkl",
        "multiclass.pkl": ROOT / "Models/multiclass_attack_model.pkl",
        "examples.csv": ROOT / "reports/example_connections.csv",
    }
    content = {name: path.read_bytes() for name, path in sources.items()}
    examples = pd.read_csv(BytesIO(content["examples.csv"]), float_precision="round_trip")
    features = validate_connections(examples[FEATURE_COLUMNS])
    reference, classes = {}, {}
    with warnings.catch_warnings(), threadpool_limits(limits=2):
        warnings.simplefilter("error", InconsistentVersionWarning)
        for task in ("binary", "multiclass"):
            model = joblib.load(BytesIO(content[f"{task}.pkl"]))
            if type(model.named_steps["model"]).__name__ != "HistGradientBoostingClassifier":
                raise ValueError("Expected the original HistGradientBoosting notebook models.")
            classes[task] = model.classes_.tolist()
            reference[task] = {
                "prediction": model.predict(features).tolist(),
                "probabilities": model.predict_proba(features).tolist(),
            }
    content["reference_predictions.json"] = (json.dumps(reference, indent=2, allow_nan=False) + "\n").encode()
    manifest = {
        "bundle_version": 1,
        "edition": "original-notebook-models",
        "dataset": "NSL-KDD",
        "source_code_ref": "b006b99818c6c7c742228f772e67e3b4890a3ce9",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "feature_columns": FEATURE_COLUMNS,
        "model_classes": classes,
        "model_packages": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
        "runtime_note": "Export-verified runtime, not a recovered historical training environment.",
        "model_serialization": "Byte-for-byte copies of original notebook models; no refit or reserialization.",
        "decision_policy": "Original model.predict, with its original default decision policy.",
        "example_policy": "All ten original notebook demo rows; not an evaluation sample; no U2R example.",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(content[name]).hexdigest()
                          for name, path in sources.items()},
        "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in content.items()},
    }
    for name, path in sources.items():
        if path.read_bytes() != content[name]:
            raise ValueError("Original artifacts changed during export.")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in content.items():
        (output / name).write_bytes(data)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trust-local-models", action="store_true")
    args = parser.parse_args()
    print(export_bundle(trust_models=args.trust_local_models))
