"""Persistent ★ Favorites & Recently-Used Asset Store (Effects, Live FX, Transitions, Titles)."""
from __future__ import annotations

import json
from pathlib import Path
import threading


DEFAULT_FAVORITES_PATH = Path.home() / '.cutcat' / 'favorites.json'
_MAX_RECENT = 16


class AssetFavoritesStore:
    """Thread-safe JSON-backed store for starred favorites and MRU asset keys."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser() if path else DEFAULT_FAVORITES_PATH
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, list[str]]] = {'favorites': {}, 'recent': {}}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                favs = raw.get('favorites')
                recs = raw.get('recent')
                if isinstance(favs, dict):
                    self._data['favorites'] = {str(k): [str(x) for x in v] for k, v in favs.items() if isinstance(v, list)}
                if isinstance(recs, dict):
                    self._data['recent'] = {str(k): [str(x) for x in v[:_MAX_RECENT]] for k, v in recs.items() if isinstance(v, list)}
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        except OSError:
            pass

    def is_favorite(self, bucket: str, key: str) -> bool:
        with self._lock:
            return str(key) in self._data['favorites'].get(str(bucket), ())

    def toggle_favorite(self, bucket: str, key: str) -> bool:
        """Toggle favorite status for ``key`` in ``bucket``; returns new True/False state."""
        b, k = str(bucket), str(key)
        with self._lock:
            lst = self._data['favorites'].setdefault(b, [])
            if k in lst:
                lst.remove(k)
                state = False
            else:
                lst.append(k)
                state = True
            self._save()
            return state

    def list_favorites(self, bucket: str) -> list[str]:
        with self._lock:
            return list(self._data['favorites'].get(str(bucket), ()))

    def record_recent(self, bucket: str, key: str) -> list[str]:
        b, k = str(bucket), str(key)
        with self._lock:
            lst = self._data['recent'].setdefault(b, [])
            if k in lst:
                lst.remove(k)
            lst.insert(0, k)
            del lst[_MAX_RECENT:]
            self._save()
            return list(lst)

    def list_recent(self, bucket: str) -> list[str]:
        with self._lock:
            return list(self._data['recent'].get(str(bucket), ()))


_GLOBAL_STORE: AssetFavoritesStore | None = None


def default_favorites_store() -> AssetFavoritesStore:
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None:
        _GLOBAL_STORE = AssetFavoritesStore()
    return _GLOBAL_STORE
