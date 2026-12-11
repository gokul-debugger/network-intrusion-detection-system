"""Exercise the installed dashboard outside its checkout without model fitting."""

import argparse
import hashlib
from importlib import metadata, resources, util
import json
import os
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory


def main():
    if not __debug__:
        raise RuntimeError("Verification must run without Python optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="New JSON evidence file outside the checkout")
    parser.add_argument("--reference-predictions", type=Path, help="Optional same-input source prediction CSV")
    parser.add_argument("--check-legacy", action="store_true", help="Also verify coexistence with intrusion-monitor-workbench 0.1.0a1")
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[1]
    if Path.cwd().is_relative_to(checkout) or util.find_spec("src") is not None:
        raise RuntimeError("Run with the installed environment, outside the checkout, without PYTHONPATH")
    import network_intrusion_monitor
    if Path(network_intrusion_monitor.__file__).resolve().is_relative_to(checkout):
        raise RuntimeError("The source checkout was imported instead of the installed wheel")
    compatibility = check_legacy_installation() if args.check_legacy else None
    with TemporaryDirectory(prefix="intrusion-package-check-") as temp:
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["MPLCONFIGDIR"] = str(Path(temp) / "matplotlib")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        result = exercise(args.reference_predictions)
    if compatibility:
        result["legacy_compatibility"] = compatibility
    if args.report:
        destination = args.report.resolve()
        if destination.is_relative_to(checkout):
            raise ValueError("Test evidence belongs outside the checkout")
        with destination.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result, indent=2))


def check_legacy_installation():
    current = metadata.distribution("network-intrusion-monitor")
    legacy = metadata.distribution("intrusion-monitor-workbench")
    assert legacy.version == "0.1.0a1"
    current_files = {Path(current.locate_file(name)).resolve() for name in current.files}
    legacy_files = {Path(legacy.locate_file(name)).resolve() for name in legacy.files}
    assert not current_files & legacy_files, "Distributions must not own the same files or launchers"
    for namespace in ("network_intrusion_monitor", "intrusion_monitor_workbench"):
        subprocess.run([sys.executable, "-P", "-m", namespace, "--check"], check=True, capture_output=True, text=True)
    return {"legacy_version": legacy.version, "overlapping_installed_files": 0, "both_module_launchers_pass": True}


def exercise(reference_predictions):
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from lightgbm import LGBMClassifier, LGBMModel
    from streamlit.testing.v1 import AppTest
    from network_intrusion_monitor.cli import verify_runtime

    fitting_attempts = []
    def forbidden(*args, **kwargs):
        fitting_attempts.append(True)
        raise AssertionError("Fitting is prohibited during installed-dashboard checks")
    for estimator in (ColumnTransformer, DummyClassifier, HistGradientBoostingClassifier,
                      RandomForestClassifier, LogisticRegression, Pipeline, OneHotEncoder,
                      StandardScaler, LGBMClassifier, LGBMModel):
        estimator.fit = forbidden

    package = resources.files("network_intrusion_monitor")
    manifest = json.loads(package.joinpath("runtime-manifest.json").read_text())
    with resources.as_file(package.joinpath("_app")) as app_root:
        verify_runtime(app_root, manifest)
        before = {name: sha(app_root / name) for name in manifest["files_sha256"]}
        app = AppTest.from_file(str(app_root / "app/modern_app.py"), default_timeout=45).run()
        assert not app.exception and not app.error
        assert any(metric.label == "Attack score" for metric in app.metric)

        # Only the app child/test process exposes its private compatibility tree.
        from src.config import FEATURE_COLUMNS
        from src.dashboard_bundle import load_bundle
        from src import dashboard_inputs as inputs
        release = load_bundle()
        predictions, unknown = release.predict(release.examples[FEATURE_COLUMNS])
        assert not unknown
        selected = predictions.iloc[[0, 12, 22, 31, 44]]
        np.testing.assert_allclose(selected.attack_probability,
            [.000457649183416, .999995193924616, .002138688032633, .000438217406732, .66073843485836],
            atol=1e-12, rtol=0)
        assert selected.binary_prediction.tolist() == ["Normal", "Attack", "Normal", "Normal", "Attack"]
        assert selected.attack_category.tolist() == ["normal", "dos", "normal", "normal", "normal"]
        if reference_predictions:
            expected = pd.read_csv(reference_predictions, float_precision="round_trip")
            pd.testing.assert_frame_equal(predictions, expected, check_exact=False, atol=1e-12, rtol=0)

        template = release.examples.iloc[:3][FEATURE_COLUMNS]
        parsed = inputs.parse_connection_csv(template[FEATURE_COLUMNS[::-1]].to_csv(index=False).encode())
        pd.testing.assert_frame_equal(parsed, inputs.validate_connections(template))
        rejected = 0
        for bad in (b"", b"bad csv", b"x" * (inputs.MAX_UPLOAD_BYTES + 1)):
            try:
                inputs.parse_connection_csv(bad)
            except ValueError:
                rejected += 1
        assert rejected == 3
        logs, audit = inputs.parse_log_upload(inputs.demo_log())
        assert len(logs) == audit["accepted"] == 180

        app.segmented_control(key="connection_mode").set_value("Manual input").run()
        assert not app.exception and len(app.number_input) == 38
        next(button for button in app.button if button.label == "Run detection").click().run()
        assert not app.exception and not app.error
        app.session_state["private_package_marker"] = "first session only"
        checked_pages = ["Connections"]
        for page, title in (("pages/traffic.py", "Traffic logs"),
                            ("pages/evidence.py", "Model evidence"),
                            ("pages/explanations.py", "Explanations")):
            app.switch_page(page).run()
            assert not app.exception and not app.error
            checked_pages.append(title)
        for task in ("Binary", "Attack category"):
            if task != "Binary":
                next(control for control in app.segmented_control if control.label == "Explanation task").set_value(task).run()
            next(button for button in app.button if button.label == "Compute explanation").click().run(timeout=45)
            assert not app.exception and not app.error
            assert any(metric.label == "Reconstruction error" for metric in app.metric)
        assert len(app.session_state["private_shap"]) == 2
        app.switch_page("pages/evidence.py").run()
        next(control for control in app.segmented_control if control.label == "Benchmark").set_value("KDDTest-21").run()
        assert not app.exception and any("dependent subset" in warning.value for warning in app.warning)
        second = AppTest.from_file(str(app_root / "app/modern_app.py"), default_timeout=45).run()
        assert not second.exception and not second.error
        assert "private_package_marker" not in second.session_state
        assert not fitting_attempts
        assert before == {name: sha(app_root / name) for name in before}
        return {"pages": checked_pages, "prediction_rows": len(predictions),
                "frozen_reference_predictions_match": True, "full_source_parity_checked": bool(reference_predictions),
                "manual_input": True, "csv_validation": True, "synthetic_logs": audit["accepted"],
                "binary_and_category_shap": True, "harder_benchmark": True,
                "session_isolation": True, "fitting_attempts": 0,
                "packaged_resources_unchanged": len(before)}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
