"""Check the wheel's browser UI outside the checkout using its real launcher."""

import argparse
import hashlib
from importlib import resources, util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(reference_predictions=None):
    if not __debug__:
        raise RuntimeError("Verification must run without Python optimization")
    import numpy as np
    import pandas as pd
    import network_intrusion_monitor
    from network_intrusion_monitor.cli import verify_runtime

    checkout = Path(__file__).resolve().parents[1]
    if (Path.cwd().is_relative_to(checkout) or util.find_spec("src") is not None
            or Path(network_intrusion_monitor.__file__).resolve().is_relative_to(checkout)):
        raise RuntimeError("Use the installed environment outside the checkout, without PYTHONPATH")
    opener = build_opener(ProxyHandler({}))
    package = resources.files("network_intrusion_monitor")
    manifest = json.loads(package.joinpath("runtime-manifest.json").read_text())
    with resources.as_file(package.joinpath("_app")) as app_root, TemporaryDirectory(prefix="intrusion-ui-check-") as temp:
        verify_runtime(app_root, manifest)
        before = {name: digest(app_root / name) for name in manifest["files_sha256"]}
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def request(path, data=None, headers=None, expected=200):
            if isinstance(data, dict):
                data = json.dumps(data, allow_nan=False).encode()
                headers = {"Content-Type": "application/json", **(headers or {})}
            try:
                response = opener.open(Request(base + path, data=data, headers=headers or {}), timeout=45)
            except HTTPError as error:
                response = error
            with response:
                content = response.read()
                assert response.status == expected, (path, response.status, content[:200])
                if "application/json" in response.headers.get("Content-Type", ""):
                    return json.loads(content)
                return content

        log_path = Path(temp) / "server.log"
        with log_path.open("w") as log:
            environment = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            process = subprocess.Popen(
                [sys.executable, "-B", "-P", "-m", "network_intrusion_monitor", "--headless", "--port", str(port)],
                cwd=temp, env=environment, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name == "posix",
            )
            try:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    assert process.poll() is None, log_path.read_text()
                    try:
                        request("/health")
                        break
                    except (URLError, TimeoutError):
                        time.sleep(0.1)
                else:
                    raise RuntimeError("Installed UI did not become healthy")
                assert b"Network Intrusion Monitor" in request("/")
                for asset in ("app.js", "styles.css", "vendor/lucide.min.js"):
                    assert hashlib.sha256(request(f"/assets/{asset}")).hexdigest() == before[f"ui_preview/static/{asset}"]
                assert len(request("/assets/plotly.js")) > 100_000
                meta = request("/api/bootstrap")
                assert len(meta["features"]) == 41 and meta["dataset"] == "NSL-KDD"
                reference = request("/api/reference")
                rows = sorted(reference["rows"], key=lambda row: row["id"])
                assert len(rows) == 50
                selected = [rows[index]["attack_probability"] for index in (0, 12, 22, 31, 44)]
                np.testing.assert_allclose(selected, [.000457649183416, .999995193924616, .002138688032633, .000438217406732, .66073843485836], atol=1e-12, rtol=0)
                if reference_predictions:
                    expected = pd.read_csv(reference_predictions, float_precision="round_trip")
                    pd.testing.assert_frame_equal(pd.DataFrame(rows)[expected.columns], expected, check_exact=False, atol=1e-12, rtol=0)
                features = rows[0]["features"]
                manual = request("/api/predict", {"features": [features]})
                assert manual["rows"][0]["attack_probability"] == rows[0]["attack_probability"]
                assert b"protocol_type" in request("/api/template.csv")
                csv = pd.DataFrame([features], columns=meta["features"]).to_csv(index=False).encode()
                assert request("/api/connections", csv, {"Content-Type": "text/csv"})["rows"] == manual["rows"]
                for benchmark in ("historical_test", "harder_test"):
                    assert request(f"/api/evidence?benchmark={benchmark}")["benchmark"] == benchmark
                for task, label in (("binary", "1"), ("multiclass", "normal")):
                    assert request(f"/api/importance?task={task}")["rows"]
                    explanation = request("/api/explain", {"features": features, "task": task, "label": label})
                    assert len(explanation["features"]) == 41 and explanation["error"] < 1e-5
                    assert abs(explanation["base"] + sum(row["contribution"] for row in explanation["features"]) - explanation["output"]) < 1e-5
                masked, plain = request("/api/logs"), request("/api/logs?masked=false")
                assert masked["summary"] == plain["summary"] and masked["summary"]["requests"] == 180
                assert masked["source"] == "synthetic" and masked["masked"]
                request("/", headers={"Host": "untrusted.invalid"}, expected=400)
                request("/api/predict", {"features": []}, {"Origin": "https://untrusted.invalid"}, expected=403)
                request("/api/predict", {"features": [{}]}, expected=422)
                request("/api/connections", b"x" * (2 * 1024 * 1024 + 1), expected=413)
                request("/api/history", expected=404)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                try:
                    code = process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    process.wait()
                    raise RuntimeError("Installed launcher did not stop cleanly")
            assert code == 143, (code, log_path.read_text())
        assert before == {name: digest(app_root / name) for name in before}
        assert util.find_spec("src") is None and util.find_spec("ui_preview") is None
    return {"ui": "browser", "pages": ["Connections", "Model evidence", "Explanations", "Traffic logs"],
            "reference_rows": 50, "source_parity_checked": bool(reference_predictions), "manual_and_csv": True,
            "binary_and_category_shap": True, "synthetic_logs": 180, "origin_host_and_upload_limits": True,
            "static_resources_match": True, "packaged_resources_unchanged": len(before),
            "isolated_import_namespace": True, "launcher_shutdown": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-predictions", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = check(args.reference_predictions)
    if args.report:
        path = args.report.resolve()
        if path.is_relative_to(Path(__file__).resolve().parents[1]):
            raise ValueError("Test reports belong outside the checkout")
        with path.open("x") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))
