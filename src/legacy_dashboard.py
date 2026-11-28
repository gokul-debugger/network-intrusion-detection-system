"""Frozen original-model resources for the cloud-safe legacy launcher."""

from dataclasses import dataclass, field
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from threading import RLock

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import FEATURE_COLUMNS
from src.dashboard_inputs import validate_connections


DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "dashboard_assets/legacy_v1"
FILES = {"binary.pkl", "multiclass.pkl", "examples.csv", "reference_predictions.json"}
CLASSES = {"binary": [0, 1], "multiclass": ["dos", "normal", "probe", "r2l", "u2r"]}


@dataclass
class LegacyBundle:
    manifest: dict
    models: dict
    examples: pd.DataFrame
    lock: RLock = field(default_factory=RLock)

    def predict(self, frame):
        features = validate_connections(frame)
        result = pd.DataFrame(index=features.index)
        with self.lock, threadpool_limits(limits=2):
            for task, model in self.models.items():
                probabilities = np.asarray(model.predict_proba(features), dtype=float)
                if (probabilities.shape != (len(features), len(CLASSES[task]))
                        or not np.isfinite(probabilities).all()
                        or (probabilities < 0).any() or (probabilities > 1).any()
                        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-7, rtol=0)):
                    raise ValueError("The original model returned invalid probabilities.")
                result[f"{task}_prediction"] = model.predict(features)
                for index, label in enumerate(CLASSES[task]):
                    result[f"{task}_p_{label}"] = probabilities[:, index]
        return result


def load_legacy_bundle(path=DEFAULT_BUNDLE):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_bytes())
    if (manifest.get("bundle_version") != 1 or manifest.get("edition") != "original-notebook-models"
            or manifest.get("feature_columns") != FEATURE_COLUMNS or manifest.get("model_classes") != CLASSES):
        raise ValueError("Unsupported original-model release or schema.")
    if platform.python_version().split(".")[:2] != manifest["python"].split(".")[:2]:
        raise ValueError("Use Python 3.12 for the frozen original-model release.")
    for name, expected in manifest["model_packages"].items():
        if version(name) != expected:
            raise ValueError("Install app/legacy/requirements.txt for the original-model release.")
    if set(manifest.get("files_sha256", {})) != FILES:
        raise ValueError("Unexpected or missing original-model release files.")
    content = {name: (path / name).read_bytes() for name in FILES}
    for name, data in content.items():
        if hashlib.sha256(data).hexdigest() != manifest["files_sha256"][name]:
            raise ValueError(f"Original-model release checksum failed: {name}")
    models = {task: joblib.load(BytesIO(content[f"{task}.pkl"])) for task in CLASSES}
    for task, model in models.items():
        if (model.classes_.tolist() != CLASSES[task]
                or list(model.feature_names_in_) != FEATURE_COLUMNS
                or type(model.named_steps["model"]).__name__ != "HistGradientBoostingClassifier"):
            raise ValueError("Original model identity, feature schema, or classes changed.")
    examples = pd.read_csv(BytesIO(content["examples.csv"]), float_precision="round_trip")
    validate_connections(examples[FEATURE_COLUMNS])
    return LegacyBundle(manifest, models, examples)
