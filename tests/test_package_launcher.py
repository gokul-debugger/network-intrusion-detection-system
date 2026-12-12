"""Launcher contracts use synthetic files and never fit or deserialize a model."""

import argparse
from contextlib import nullcontext
import hashlib
from importlib import metadata
import json
from pathlib import Path
import signal
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest

from src.network_intrusion_monitor import cli


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def resources(tmp_path, monkeypatch):
    package = tmp_path / "package"
    app = package / "_app"
    contents = {
        cli.ENTRYPOINT: b"print('synthetic app')\n",
        cli.CONFIG: b"[server]\nenableCORS = true\n",
        "dashboard_assets/reference_v1/manifest.json": b"{}\n",
    }
    contents.update({name: b"synthetic UI resource\n" for name in cli.UI_RESOURCES})
    hashes = {}
    for name, content in contents.items():
        target = app / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = {"schema_version": 2, "dataset": "NSL-KDD reference", "python": "3.12",
                "runtime_packages": {"example-runtime": "1.0"}, "files_sha256": hashes}
    (package / "runtime-manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(cli.resources, "files", lambda name: package)
    monkeypatch.setattr(cli.metadata, "version", lambda name: "1.0")
    return app, manifest


def test_metadata_pins_match_the_existing_application():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    expected = set((ROOT / "app/requirements.txt").read_text().splitlines())
    expected.update((ROOT / "requirements-ui.txt").read_text().splitlines())
    assert set(project["dependencies"]) == expected
    assert project["requires-python"] == ">=3.12,<3.13"
    assert project["name"] == "network-intrusion-monitor"
    assert project["scripts"] == {"network-intrusion-monitor": "network_intrusion_monitor.cli:main"}
    assert not any("pyarrow" in item or "jupyter" in item for item in project["dependencies"])


def test_package_namespace_does_not_shadow_the_legacy_distribution():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert cli.PACKAGE == "network_intrusion_monitor"
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/network_intrusion_monitor"]
    assert config["tool"]["hatch"]["version"]["path"] == "src/network_intrusion_monitor/__init__.py"


@pytest.mark.parametrize("value", ["0", "65536", "-1", "abc", "1.5"])
def test_invalid_ports_are_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.port_number(value)


@pytest.mark.parametrize("value", ["1", "8501", "65535"])
def test_valid_ports(value):
    assert cli.port_number(value) == int(value)


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_help_and_version_do_not_require_resources(monkeypatch, capsys, flag):
    def forbidden(*args):
        raise AssertionError("Resource access was not expected")
    monkeypatch.setattr(cli.resources, "files", forbidden)
    with pytest.raises(SystemExit) as error:
        cli.main([flag])
    assert error.value.code == 0
    if flag == "--version":
        assert "Network Intrusion Monitor" in capsys.readouterr().out


def test_checks_do_not_spawn_a_dashboard(resources, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_dashboard", lambda *args: pytest.fail("Unexpected dashboard launch"))
    assert cli.main(["--check"]) == 0
    assert f"{len(resources[1]['files_sha256'])} resources verified" in capsys.readouterr().out


def test_corrupt_resource_is_rejected_before_launch(resources, monkeypatch, capsys):
    app, _ = resources
    (app / cli.ENTRYPOINT).write_text("changed")
    monkeypatch.setattr(cli, "run_dashboard", lambda *args: pytest.fail("Corrupt app launched"))
    assert cli.main(["--check"]) == 1
    assert "checksum failed" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["../escape", "/absolute", "app\\escape.py"])
def test_unsafe_resource_paths_fail(resources, name):
    app, manifest = resources
    manifest["files_sha256"][name] = "0" * 64
    with pytest.raises(cli.PackageError, match="unsafe"):
        cli.verify_runtime(app, manifest)


def test_symlink_resource_fails(resources, tmp_path):
    app, manifest = resources
    source = app / cli.ENTRYPOINT
    outside = tmp_path / "outside.py"
    source.replace(outside)
    source.symlink_to(outside)
    with pytest.raises(cli.PackageError, match="unsafe"):
        cli.verify_runtime(app, manifest)


@pytest.mark.parametrize("change", ["wrong-schema", "wrong-dataset", "missing-entry"])
def test_manifest_contract(resources, change):
    app, manifest = resources
    if change == "wrong-schema":
        manifest["schema_version"] = 99
    elif change == "wrong-dataset":
        manifest["dataset"] = "CIC-IDS2017"
    else:
        del manifest["files_sha256"][cli.ENTRYPOINT]
    with pytest.raises(cli.PackageError):
        cli.verify_runtime(app, manifest)


def test_wrong_dependency_version_fails(resources, monkeypatch):
    app, manifest = resources
    monkeypatch.setattr(cli.metadata, "version", lambda name: "2.0")
    with pytest.raises(cli.PackageError, match="requires example-runtime==1.0"):
        cli.verify_runtime(app, manifest)


def test_missing_dependency_fails(resources, monkeypatch):
    app, manifest = resources
    def missing(name):
        raise metadata.PackageNotFoundError(name)
    monkeypatch.setattr(cli.metadata, "version", missing)
    with pytest.raises(cli.PackageError, match="Missing example-runtime"):
        cli.verify_runtime(app, manifest)


def test_command_is_loopback_bounded_and_does_not_enable_training(tmp_path):
    command = cli.dashboard_command(tmp_path, 8520, True, "streamlit")
    assert command[:5] == [sys.executable, "-P", "-m", "streamlit", "run"]
    assert command[5] == str(tmp_path / cli.ENTRYPOINT)
    for value in ("--server.address=127.0.0.1", "--server.port=8520", "--server.headless=true",
                  "--server.enableXsrfProtection=true", "--server.enableCORS=true", "--server.maxUploadSize=2"):
        assert value in command
    assert "--execute" not in command and not any("train" in value for value in command)


@pytest.mark.parametrize("headless", [True, False])
def test_default_command_runs_packaged_browser_child(tmp_path, headless):
    command = cli.dashboard_command(tmp_path, 8520, headless)
    assert command[:4] == [sys.executable, "-P", "-m", "network_intrusion_monitor.web"]
    assert command[4:6] == ["--port", "8520"]
    assert ("--headless" in command) == headless
    assert not any(str(tmp_path) in value for value in command)


@pytest.mark.parametrize("ui", ["browser", "streamlit"])
def test_interface_selection_reaches_the_launcher(resources, monkeypatch, ui):
    observed = []
    monkeypatch.setattr(cli, "run_dashboard", lambda command, workdir: observed.append(command) or 0)
    monkeypatch.setattr(cli.socket, "socket", lambda *args: nullcontext(SimpleNamespace(bind=lambda address: None)))
    assert cli.main(["--ui", ui, "--headless"]) == 0
    assert ("network_intrusion_monitor.web" in observed[0]) == (ui == "browser")


def test_missing_browser_asset_is_rejected_before_launch(resources, monkeypatch):
    app, _ = resources
    (app / "ui_preview/static/app.js").unlink()
    monkeypatch.setattr(cli, "run_dashboard", lambda *args: pytest.fail("Incomplete UI launched"))
    assert cli.main(["--check"]) == 1


def test_child_does_not_inherit_pythonpath_or_streamlit_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", "/untrusted")
    monkeypatch.setenv("PYTHONHOME", "/untrusted")
    monkeypatch.setenv("STREAMLIT_SERVER_ENABLE_CORS", "false")
    monkeypatch.setenv("UVICORN_HOST", "0.0.0.0")
    monkeypatch.setenv("MPLCONFIGDIR", "/untrusted")
    monkeypatch.setenv("INTRUSION_TEST_MARKER", "retained")
    environment = cli.child_environment(tmp_path)
    assert not any(key.startswith(("STREAMLIT_", "UVICORN_")) for key in environment)
    assert "PYTHONPATH" not in environment and "PYTHONHOME" not in environment
    assert "MPLCONFIGDIR" not in environment
    assert environment["INTRUSION_TEST_MARKER"] == "retained"


def test_launcher_uses_private_workdir_and_removes_it(resources, monkeypatch):
    app, _ = resources
    original = Path.cwd()
    observed = []
    def run(command, workdir):
        assert workdir != original and not workdir.is_relative_to(app)
        assert (workdir / cli.CONFIG).read_bytes() == (app / cli.CONFIG).read_bytes()
        assert Path.cwd() == original
        observed.append(workdir)
        return 23
    monkeypatch.setattr(cli, "run_dashboard", run)
    monkeypatch.setattr(cli.socket, "socket", lambda *args: nullcontext(SimpleNamespace(bind=lambda address: None)))
    assert cli.main(["--headless", "--port", "8520"]) == 23
    assert observed and not observed[0].exists()


def test_occupied_port_does_not_start_a_second_server(resources, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_dashboard", lambda *args: pytest.fail("Port conflict ignored"))
    def occupied(address):
        raise OSError("Address already in use")
    monkeypatch.setattr(cli.socket, "socket", lambda *args: nullcontext(SimpleNamespace(bind=occupied)))
    assert cli.main(["--port", "8520"]) == 1
    assert "choose another with --port" in capsys.readouterr().err


def test_shutdown_forwards_termination_and_restores_signal_handlers(monkeypatch, tmp_path):
    handlers, restored = {}, []
    class Process:
        returncode = None
        terminated = False
        def poll(self):
            return self.returncode
        def terminate(self):
            self.terminated = True
        def wait(self, timeout=None):
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            self.returncode = -15
            return self.returncode
    process = Process()
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *args, **kwargs: process)
    def register(signum, handler):
        if callable(handler):
            handlers[signum] = handler
        else:
            restored.append(signum)
        return signal.SIG_DFL
    monkeypatch.setattr(cli.signal, "signal", register)
    assert cli.run_dashboard(["synthetic"], tmp_path) == 143
    assert process.terminated and set(restored) == {signal.SIGINT, signal.SIGTERM}


def test_unresponsive_child_is_killed_after_bounded_shutdown(monkeypatch, tmp_path):
    handlers = {}
    class Process:
        returncode = None
        killed = False
        def poll(self):
            return self.returncode
        def terminate(self):
            pass
        def kill(self):
            self.killed = True
            self.returncode = -9
        def wait(self, timeout=None):
            if self.killed:
                return self.returncode
            if not handlers.get("sent"):
                handlers["sent"] = True
                handlers[signal.SIGINT](signal.SIGINT, None)
            raise subprocess.TimeoutExpired("synthetic", timeout)
    process = Process()
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *args, **kwargs: process)
    def register(signum, handler):
        handlers[signum] = handler
        return signal.SIG_DFL
    monkeypatch.setattr(cli.signal, "signal", register)
    assert cli.run_dashboard(["synthetic"], tmp_path) == 130
    assert process.killed
