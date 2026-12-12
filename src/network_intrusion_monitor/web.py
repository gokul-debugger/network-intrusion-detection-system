"""Serve the packaged browser UI only on loopback."""

import argparse
from importlib import resources
import json
import logging
import sys
from threading import Event, Thread
import webbrowser

from .cli import PACKAGE, port_number, verify_runtime


def open_when_ready(server, stopped, url):
    while not stopped.wait(0.1):
        if server.started:
            try:
                webbrowser.open(url)
            except Exception:
                logging.getLogger(__name__).warning("Could not open a browser; open %s manually", url)
            return


def serve(app, port, headless):
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=port, access_log=False,
                            proxy_headers=False, workers=1, timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    stopped = Event()
    opener = None
    if not headless:
        opener = Thread(target=open_when_ready, args=(server, stopped, f"http://127.0.0.1:{port}/"), daemon=True)
        opener.start()
    try:
        server.run()
        if not server.started:
            raise RuntimeError("The local dashboard did not start; check the server output")
    finally:
        stopped.set()
        if opener is not None:
            opener.join(timeout=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=port_number, default=8501)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)
    package = resources.files(PACKAGE)
    manifest = json.loads(package.joinpath("runtime-manifest.json").read_text())
    with resources.as_file(package.joinpath("_app")) as app_root:
        verify_runtime(app_root, manifest)
        # Only this dedicated child exposes the verified private resource tree.
        sys.path.insert(0, str(app_root))
        try:
            from ui_preview.server import create_app
            serve(create_app(), args.port, args.headless)
        finally:
            sys.path.remove(str(app_root))


if __name__ == "__main__":
    main()
