"""Starts the dashboard on this Mac only."""
from __future__ import annotations

import errno
import fcntl
import secrets
import socket
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager

import uvicorn

from api.app import create_app
from core.telemetry import project_root

HOST = "127.0.0.1"
DEFAULT_PORT = 8765


@contextmanager
def _only_dashboard() -> Iterator[None]:
    """Allow one dashboard at a time, because a second one would take the first one's runs for dead."""
    path = project_root() / "monitoring" / "dashboard.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as lock:  # macOS frees the lock when the program ends, even after a crash
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The dashboard is already open. Use that one, or close it first.") from exc
        yield


def _claim_port(port: int) -> socket.socket:
    try:
        return socket.create_server((HOST, port))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise RuntimeError(f"Another program uses port {port}. Choose another one with --port.") from exc
        raise


def serve(port: int = DEFAULT_PORT, *, open_browser: bool = True) -> int:
    with _only_dashboard(), _claim_port(port) as listener:
        token = secrets.token_urlsafe(32)
        # After "#", so the browser never sends it in an address or a log.
        link = f"http://{HOST}:{port}/#token={token}"
        print(f"Dashboard: {link}\nThis link gives full access, so do not share it. Press Ctrl-C to stop.", flush=True)
        if open_browser:
            webbrowser.open(link)
        config = uvicorn.Config(create_app(token=token), access_log=False, log_level="warning")
        uvicorn.Server(config).run(sockets=[listener])
    return 0
