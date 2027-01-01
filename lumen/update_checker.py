"""Non-blocking GitHub release metadata checks for the desktop app."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

from PySide6.QtCore import QObject, QThread, Signal


RELEASES_URL = 'https://api.github.com/repos/liangtovi-debug/CutCat/releases?per_page=10'
_VERSION = re.compile(r'^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$')


@dataclass(frozen=True)
class ReleaseInfo:
    tag: str
    name: str
    url: str
    published_at: str
    prerelease: bool
    download_url: str = ''


def parse_version(value: str) -> tuple[int, int, int, tuple[int, tuple]]:
    match = _VERSION.fullmatch(str(value).strip())
    if not match:
        return (0, 0, 0, (0, ''))
    major, minor, patch = (int(match.group(index)) for index in range(1, 4))
    pre = match.group(4)
    # Stable releases sort above prereleases for the same numeric version.
    if pre is None:
        return (major, minor, patch, (1, ()))
    tokens = []
    for token in pre.split('.'):
        tokens.append((0, int(token)) if token.isdigit() else (1, token))
    return (major, minor, patch, (0, tuple(tokens)))


def newer_release(releases: list[dict], current: str) -> ReleaseInfo | None:
    current_key = parse_version(current)
    candidates = []
    for item in releases:
        if not isinstance(item, dict) or item.get('draft'):
            continue
        tag = item.get('tag_name')
        if not isinstance(tag, str) or not _VERSION.fullmatch(tag):
            continue
        key = parse_version(tag)
        if key > current_key:
            dl_url = ''
            for asset in (item.get('assets') or ()):
                if isinstance(asset, dict):
                    aname = str(asset.get('name') or '').lower()
                    aurl = str(asset.get('browser_download_url') or '')
                    if aurl.startswith('https://') and aname.endswith('.zip') and 'windows' in aname:
                        dl_url = aurl
                        break
            candidates.append((key, str(item.get('published_at') or ''), ReleaseInfo(
                tag=tag,
                name=str(item.get('name') or tag),
                url=str(item.get('html_url') or ''),
                published_at=str(item.get('published_at') or ''),
                prerelease=bool(item.get('prerelease')),
                download_url=dl_url,
            )))
    if not candidates:
        return None
    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return candidates[0][2]


class _ReleaseWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, current: str, parent=None):
        super().__init__(parent)
        self.current = current
        self.cancelled = threading.Event()

    def run(self):
        if self.cancelled.is_set():
            return
        try:
            request = Request(RELEASES_URL, headers={
                'Accept': 'application/vnd.github+json',
                'User-Agent': 'CutCat-update-checker',
            })
            with urlopen(request, timeout=5) as response:
                payload = json.loads(response.read(512 * 1024).decode('utf-8'))
            if not isinstance(payload, list):
                raise ValueError('GitHub returned an invalid release list')
            self.completed.emit(newer_release(payload, self.current))
        except (OSError, HTTPError, URLError, ValueError, json.JSONDecodeError) as exc:
            if not self.cancelled.is_set():
                self.failed.emit(str(exc))


class UpdateChecker(QObject):
    """Own one short-lived worker and never block the Qt GUI thread."""

    available = Signal(object)
    failed = Signal(str)

    def __init__(self, current: str, parent=None):
        super().__init__(parent)
        self._current = current
        self._worker: _ReleaseWorker | None = None

    def check(self):
        if self._worker is not None and self._worker.isRunning():
            return
        worker = _ReleaseWorker(self._current, self)
        self._worker = worker
        worker.completed.connect(self._complete)
        worker.failed.connect(self._failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _complete(self, info):
        self.available.emit(info)

    def _failed(self, message):
        self.failed.emit(message)

    def close(self):
        worker = self._worker
        if worker is None:
            return
        worker.cancelled.set()
        if worker.isRunning():
            worker.quit()
            worker.wait(250)
        self._worker = None

