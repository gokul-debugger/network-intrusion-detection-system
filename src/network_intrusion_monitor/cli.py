"""Launch the installed reference dashboard on loopback without training."""

import argparse
from contextlib import ExitStack
import hashlib
from importlib import metadata, resources
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import __version__


PACKAGE = "network_intrusion_monitor"
ENTRYPOINT = "app/modern_app.py"
CONFIG = ".streamlit/config.toml"
UI_RESOURCES = {"ui_preview/server.py", "ui_preview/static/index.html", "ui_preview/static/app.js",
                "ui_preview/static/styles.css", "ui_preview/static/vendor/lucide.min.js", "ui_preview/static/vendor/LICENSE"}


class PackageError(ValueError):
    """Installed assets or dependencies cannot support the frozen release."""


def port_number(value):
    try:
        port = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("port must be an integer between 1 and 65535") from error
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def verify_runtime(app_root, manifest):
    if sys.version_info[:2] != (3, 12):
        raise PackageError("This reference release requires Python 3.12")
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 2 or manifest.get("dataset") != "NSL-KDD reference"
            or manifest.get("python") != "3.12"):
        raise PackageError("Unsupported package resource manifest")
    entries = manifest.get("files_sha256", {})
    if (not isinstance(entries, dict) or not isinstance(manifest.get("runtime_packages"), dict)
            or not manifest["runtime_packages"]
            or not ({ENTRYPOINT, CONFIG, "dashboard_assets/reference_v1/manifest.json"} | UI_RESOURCES) <= entries.keys()):
        raise PackageError("The installed dashboard resources are incomplete")
    for name, expected in entries.items():
        relative = PurePosixPath(name)
        path = app_root.joinpath(*relative.parts)
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or path.is_symlink() or not path.resolve().is_relative_to(app_root.resolve())
                or not path.is_file()):
            raise PackageError(f"Missing or unsafe dashboard resource: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise PackageError(f"Dashboard resource checksum failed: {name}; reinstall the trusted wheel")
    for name, expected in manifest["runtime_packages"].items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError as error:
            raise PackageError(f"Missing {name}=={expected}; install the wheel with its dependencies") from error
        if actual != expected:
            raise PackageError(f"The reference release requires {name}=={expected}; found {actual}")


def dashboard_command(app_root, port, headless, ui="browser"):
    if ui == "browser":
        command = [sys.executable, "-P", "-m", "network_intrusion_monitor.web", "--port", str(port)]
        return [*command, "--headless"] if headless else command
    return [
        sys.executable, "-P", "-m", "streamlit", "run", str(app_root / ENTRYPOINT),
        "--server.address=127.0.0.1", f"--server.port={port}",
        f"--server.headless={'true' if headless else 'false'}",
        "--server.enableXsrfProtection=true", "--server.enableCORS=true",
        "--server.maxUploadSize=2", "--server.fileWatcherType=none",
        "--client.showErrorDetails=none", "--browser.gatherUsageStats=false",
    ]


def child_environment(workdir):
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("STREAMLIT_", "UVICORN_")) and key not in {"PYTHONPATH", "PYTHONHOME", "MPLCONFIGDIR"}}
    environment.update({"MPLBACKEND": "Agg",
                        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONSAFEPATH": "1"})
    return environment


def run_dashboard(command, workdir):
    process = subprocess.Popen(command, cwd=workdir, env=child_environment(workdir))
    previous = {}
    stopped = []

    def stop(signum, frame):
        stopped.append(signum)
        if process.poll() is None:
            process.terminate()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        while True:
            try:
                code = process.wait(timeout=5 if stopped else 0.5)
                break
            except subprocess.TimeoutExpired:
                if stopped:
                    process.kill()
                    code = process.wait()
                    break
        return 128 + int(stopped[0]) if stopped else code if code >= 0 else 128 - code
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"Network Intrusion Monitor {__version__}")
    parser.add_argument("--port", type=port_number, default=8501, help="Local port (default: 8501)")
    parser.add_argument("--headless", action="store_true", help="Do not open a browser automatically")
    parser.add_argument("--ui", choices=("browser", "streamlit"), default="browser",
                        help="Local interface (default: browser); streamlit retains the earlier dashboard")
    parser.add_argument("--check", action="store_true", help="Verify installed resources and dependency versions, then exit")
    args = parser.parse_args(argv)
    try:
        with ExitStack() as stack:
            package = resources.files(PACKAGE)
            manifest = json.loads(package.joinpath("runtime-manifest.json").read_text())
            app_root = stack.enter_context(resources.as_file(package.joinpath("_app")))
            verify_runtime(app_root, manifest)
            if args.check:
                print(f"Network Intrusion Monitor {__version__}: {len(manifest['files_sha256'])} resources verified; NSL-KDD reference; Python 3.12")
                return 0
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.bind(("127.0.0.1", args.port))
            except OSError as error:
                raise PackageError(f"Cannot use local port {args.port}; choose another with --port") from error
            workdir = Path(stack.enter_context(TemporaryDirectory(prefix="intrusion-monitor-")))
            (workdir / ".streamlit").mkdir()
            shutil.copyfile(app_root / CONFIG, workdir / CONFIG)
            print(f"Opening Network Intrusion Monitor at http://127.0.0.1:{args.port}/ (Ctrl+C to stop)", flush=True)
            return run_dashboard(dashboard_command(app_root, args.port, args.headless, args.ui), workdir)
    except (PackageError, OSError, json.JSONDecodeError) as error:
        print(f"network-intrusion-monitor: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
