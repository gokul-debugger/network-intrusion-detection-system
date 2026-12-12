"""Browser startup remains bounded and independent of a graphical session."""

from threading import Event
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys

import pytest
import uvicorn

from src.network_intrusion_monitor import web


def test_browser_does_not_open_before_startup_or_after_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(web.webbrowser, "open", calls.append)
    class Stopped:
        ticks = 0
        def wait(self, timeout):
            self.ticks += 1
            return self.ticks == 2
    web.open_when_ready(SimpleNamespace(started=False), Stopped(), "http://127.0.0.1:8520/")
    assert not calls


def test_browser_opens_once_after_startup(monkeypatch):
    calls = []
    monkeypatch.setattr(web.webbrowser, "open", calls.append)
    web.open_when_ready(SimpleNamespace(started=True), Event(), "http://127.0.0.1:8520/")
    assert calls == ["http://127.0.0.1:8520/"]


def test_browser_failure_does_not_stop_the_server(monkeypatch, caplog):
    def fail(url):
        raise OSError("No graphical desktop")
    monkeypatch.setattr(web.webbrowser, "open", fail)
    web.open_when_ready(SimpleNamespace(started=True), Event(), "http://127.0.0.1:8520/")
    assert "open http://127.0.0.1:8520/ manually" in caplog.text


def test_headless_server_is_loopback_single_process_and_ignores_proxy_headers(monkeypatch):
    seen = []
    class Server:
        started = True
        def __init__(self, config):
            self.config = config
        def run(self):
            seen.append(self.config)
    monkeypatch.setattr(uvicorn, "Server", Server)
    monkeypatch.setattr(web, "Thread", lambda **kwargs: pytest.fail("Headless mode opened a browser"))
    web.serve(object(), 8520, True)
    config = seen[0]
    assert config.host == "127.0.0.1" and config.port == 8520
    assert config.workers == 1 and not config.reload and not config.proxy_headers
    assert not config.access_log and config.timeout_graceful_shutdown <= 5


def test_startup_failure_stops_the_browser_waiter(monkeypatch):
    observed = []
    class Opener:
        def __init__(self, **kwargs):
            self.stopped = kwargs["args"][1]
        def start(self):
            observed.append("started")
        def join(self, timeout):
            assert self.stopped.is_set() and timeout == 1
            observed.append("joined")
    def fail():
        raise OSError("Port unavailable")
    monkeypatch.setattr(uvicorn, "Server", lambda config: SimpleNamespace(run=fail))
    monkeypatch.setattr(web, "Thread", Opener)
    with pytest.raises(OSError, match="Port unavailable"):
        web.serve(object(), 8520, False)
    assert observed == ["started", "joined"]


def test_unsuccessful_startup_cannot_exit_as_success(monkeypatch):
    monkeypatch.setattr(uvicorn, "Server", lambda config: SimpleNamespace(run=lambda: None, started=False))
    with pytest.raises(RuntimeError, match="did not start"):
        web.serve(object(), 8520, True)


def test_installed_ui_verifier_rejects_python_optimization():
    script = Path(__file__).resolve().parents[1] / "scripts/check_installed_ui.py"
    result = subprocess.run([sys.executable, "-B", "-O", "-P", str(script)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Verification must run without Python optimization" in result.stderr
