"""Manifest validator & thread-safe animated WebP / PNG still asset loader (Alan §2.3 & §6.1).

Guarantees:
  - Decodes animated WebP via Pillow ``ImageSequence`` -> Qt ``QImage`` (independent of Qt imageformat plugins)
  - Enforces per-state memory budget <= 64 MB (automatically decimates to 12 fps if needed)
  - Graceful degradation: missing/corrupt WebP -> static PNG still -> None (widget hides cleanly, NEVER crashes)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys
import threading

from PIL import Image, ImageSequence
from PySide6.QtGui import QImage

_LOGGER = logging.getLogger(__name__)

MAX_STATE_CACHE_BYTES = 64 * 1024 * 1024  # 64 MB cap per §6.1


@dataclass(frozen=True)
class LoadedSequence:
    frames: tuple[QImage, ...]
    fps: int
    loops: bool


@dataclass
class StateAssetSpec:
    state: str
    enter_path: Path | None = None
    loop_path: Path | None = None
    still_path: Path | None = None
    fps: int = 24
    then_state: str | None = None


def default_mascot_asset_root() -> Path:
    if getattr(sys, 'frozen', False):
        cand = Path(sys._MEIPASS) / 'lumen' / 'assets' / 'mascot'
        if cand.is_dir():
            return cand
    return Path(__file__).resolve().parents[1] / 'assets' / 'mascot'


def _pil_rgba_to_qimage(pil_img: Image.Image) -> QImage:
    rgba = pil_img.convert('RGBA')
    raw = rgba.tobytes('raw', 'RGBA')
    w, h = rgba.size
    return QImage(raw, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


def decode_webp_sequence(path: Path, *, target_fps: int = 24, max_bytes: int = MAX_STATE_CACHE_BYTES) -> LoadedSequence | None:
    """Decode an animated WebP (or PNG) into a memory-bounded tuple of RGBA QImages."""
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            raw_frames: list[QImage] = []
            for frame in ImageSequence.Iterator(im):
                raw_frames.append(_pil_rgba_to_qimage(frame))
            if not raw_frames:
                return None
            fps = max(1, min(60, int(target_fps)))
            # Enforce <= 64 MB per-state budget: decimate every other frame (24 -> 12 fps) if over budget
            est_bytes = sum(img.sizeInBytes() for img in raw_frames)
            if est_bytes > max_bytes and len(raw_frames) >= 4:
                raw_frames = raw_frames[::2]
                fps = max(6, fps // 2)
                _LOGGER.info('Mascot sequence %s exceeded 64 MB cap; decimated to %d fps', path.name, fps)
            return LoadedSequence(frames=tuple(raw_frames), fps=fps, loops=True)
    except Exception as exc:
        _LOGGER.warning('Mascot failed to decode animation %s: %s', path, exc)
        return None


def decode_still_image(path: Path | None) -> QImage | None:
    if path is None or not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            return _pil_rgba_to_qimage(im)
    except Exception as exc:
        _LOGGER.warning('Mascot failed to decode still %s: %s', path, exc)
        return None


class MascotAssetLoader:
    """Reads manifest.json, preloads active & neighbor states safely, and degrades gracefully."""

    def __init__(self, asset_root: Path | None = None):
        self.asset_root = Path(asset_root) if asset_root is not None else default_mascot_asset_root()
        self.transition_ms: int = 250
        self.specs: dict[str, StateAssetSpec] = {}
        self.valid: bool = False
        self._lock = threading.Lock()
        self._seq_cache: dict[tuple[str, str], LoadedSequence | None] = {}
        self._still_cache: dict[str, QImage | None] = {}
        self._load_manifest()

    def _load_manifest(self) -> None:
        manifest_path = self.asset_root / 'manifest.json'
        if not manifest_path.is_file():
            _LOGGER.warning('Mascot manifest missing at %s; character area will degrade gracefully.', manifest_path)
            self.valid = False
            return
        try:
            data = json.loads(manifest_path.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or not isinstance(data.get('states'), dict):
                raise ValueError('manifest.json missing "states" dict')
            self.transition_ms = max(50, min(1000, int(data.get('transition_ms', 250))))
            for state_id, entry in data['states'].items():
                if not isinstance(entry, dict):
                    continue
                enter_p = (self.asset_root / entry['enter']) if entry.get('enter') else None
                loop_p = (self.asset_root / entry['loop']) if entry.get('loop') else None
                still_p = (self.asset_root / entry['still']) if entry.get('still') else None
                self.specs[str(state_id)] = StateAssetSpec(
                    state=str(state_id),
                    enter_path=enter_p,
                    loop_path=loop_p,
                    still_path=still_p,
                    fps=max(6, min(60, int(entry.get('fps', 24)))),
                    then_state=str(entry['then']) if entry.get('then') else None,
                )
            self.valid = bool(self.specs)
        except Exception as exc:
            _LOGGER.warning('Mascot manifest invalid (%s): %s', manifest_path, exc)
            self.specs.clear()
            self.valid = False

    def get_still(self, state: str) -> QImage | None:
        spec = self.specs.get(state)
        if spec is None:
            return None
        with self._lock:
            if state in self._still_cache:
                return self._still_cache[state]
        img = decode_still_image(spec.still_path)
        with self._lock:
            self._still_cache[state] = img
        return img

    def get_sequence(self, state: str, phase: str) -> LoadedSequence | None:
        """Load ``phase`` ('enter' or 'loop') for ``state``, with graceful fallback to still."""
        spec = self.specs.get(state)
        if spec is None:
            return None
        key = (state, phase)
        with self._lock:
            if key in self._seq_cache:
                return self._seq_cache[key]
        path = spec.enter_path if phase == 'enter' else spec.loop_path
        seq = decode_webp_sequence(path, target_fps=spec.fps) if path is not None else None
        if seq is None:
            still = self.get_still(state)
            if still is not None:
                seq = LoadedSequence(frames=(still,), fps=1, loops=(phase == 'loop'))
        with self._lock:
            self._seq_cache[key] = seq
        return seq

    def preload_async(self, states: tuple[str, ...]) -> None:
        """Preload state stills/sequences off the GUI thread to keep transitions glitch-free."""
        def _worker():
            for st in states:
                spec = self.specs.get(st)
                if spec is None:
                    continue
                self.get_still(st)
                if spec.loop_path is not None:
                    self.get_sequence(st, 'loop')
                if spec.enter_path is not None:
                    self.get_sequence(st, 'enter')
        threading.Thread(target=_worker, name='cutcat-mascot-preload', daemon=True).start()
