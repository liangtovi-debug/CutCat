"""Single-instance window guard using OS-level QLockFile + QLocalServer IPC.

Ensures only one CutCat desktop window runs per user session. Launching a
second copy forwards an activation signal to the running window, restores and
raises it to the foreground, and exits cleanly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Callable

from PySide6.QtCore import QLockFile, Qt
from PySide6.QtNetwork import QLocalServer, QLocalSocket


def default_instance_key() -> str:
    home = str(Path.home().resolve()).encode('utf-8', errors='replace')
    digest = hashlib.sha256(home).hexdigest()[:12]
    return f'cutcat-lumen-single-{digest}'


def bring_window_to_front(window) -> None:
    """Restore a minimized window and bring it to the desktop foreground."""
    if window is None:
        return
    state = window.windowState()
    if state & Qt.WindowState.WindowMinimized:
        window.setWindowState((state & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        window.showNormal()
    else:
        window.show()
    window.raise_()
    window.activateWindow()
    if sys.platform == 'win32':
        try:
            import ctypes
            hwnd = int(window.winId())
            user32 = ctypes.windll.user32
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


class SingleInstanceGuard:
    """Atomic per-user single-instance lock with local-socket activation IPC."""

    def __init__(self, key: str | None = None, *, lock_dir: Path | None = None):
        self.key = key or default_instance_key()
        base_dir = Path(lock_dir) if lock_dir is not None else Path(tempfile.gettempdir())
        base_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = base_dir / f'{self.key}.lock'
        self._lock = QLockFile(str(self.lock_path))
        # Stale-PID detection runs immediately when a previous process died ungracefully.
        self._lock.setStaleLockTime(0)
        self._server: QLocalServer | None = None
        self._callbacks: list[Callable[[dict], None]] = []
        self._acquired = False

    @property
    def is_primary(self) -> bool:
        return self._acquired

    def on_activate(self, callback: Callable[[dict], None]) -> None:
        self._callbacks.append(callback)

    def attach_window(self, window) -> None:
        self.on_activate(lambda _payload: bring_window_to_front(window))

    def acquire(self, *, activate_payload: dict | None = None, connect_timeout_ms: int = 800) -> bool:
        """Acquire primary ownership, or signal the running primary and return False."""
        if self._lock.tryLock(50):
            self._acquired = True
            self._start_server()
            return True
        # Another live process holds the lock — notify it to raise its window.
        self._notify_primary(activate_payload or {'action': 'activate'}, timeout_ms=connect_timeout_ms)
        return False

    def _start_server(self) -> None:
        QLocalServer.removeServer(self.key)
        server = QLocalServer()
        if not server.listen(self.key):
            QLocalServer.removeServer(self.key)
            server.listen(self.key)
        server.newConnection.connect(self._handle_connection)
        self._server = server

    def _handle_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            if sock is None:
                continue
            sock.waitForReadyRead(300)
            raw = bytes(sock.readAll()).decode('utf-8', errors='replace').strip()
            try:
                payload = json.loads(raw) if raw else {'action': 'activate'}
                if not isinstance(payload, dict):
                    payload = {'action': 'activate'}
            except ValueError:
                payload = {'action': 'activate'}
            sock.write(b'OK\n')
            sock.flush()
            sock.waitForBytesWritten(300)
            sock.disconnectFromServer()
            sock.deleteLater()
            for cb in list(self._callbacks):
                cb(payload)

    def _notify_primary(self, payload: dict, *, timeout_ms: int = 800) -> bool:
        sock = QLocalSocket()
        sock.connectToServer(self.key)
        if not sock.waitForConnected(timeout_ms):
            sock.deleteLater()
            return False
        data = (json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8')
        sock.write(data)
        sock.flush()
        sock.waitForBytesWritten(timeout_ms)
        acked = sock.waitForReadyRead(timeout_ms) and b'OK' in bytes(sock.readAll())
        sock.disconnectFromServer()
        sock.deleteLater()
        return acked

    def release(self) -> None:
        if self._server is not None:
            try:
                self._server.close()
                self._server.deleteLater()
            except RuntimeError:
                pass
            self._server = None
        if self._acquired:
            QLocalServer.removeServer(self.key)
            self._lock.unlock()
            self._acquired = False
