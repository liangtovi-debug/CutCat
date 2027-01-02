"""Smart Background Render Cache & Red/Amber/Blue Timeline Status Engine.

Classifies timeline video clips that carry heavy non-destructive processing
(Live FX Stack, Clip Effects, overlapping FX Adjustment Tracks, Portrait Beauty,
Cinema Optics, Spatial Keying, Masks, Stabilization, Speed/Interpolation,
Transform/Motion, Composite, or active Color Grade / 3D LUT), computes strict
per-clip fingerprints, manages disk-backed pre-rendered cache segments, and runs
an idle-debounced, non-blocking, immediately cancellable background Qt worker.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass, replace
import hashlib
import json
import logging
from pathlib import Path
import threading
from typing import Any

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from .i18n import tr

LOGGER = logging.getLogger('cutcat.smart_cache')

DEFAULT_SMART_CACHE_DIR = Path.home() / '.cutcat' / 'render_cache'

_ACTIVE_CACHE_LOCK = threading.Lock()
_ACTIVE_CACHE_MANAGER: 'SmartRenderCacheManager | None' = None


def _is_cancelled(cancel: Any) -> bool:
    if cancel is None:
        return False
    if hasattr(cancel, 'is_set') and callable(cancel.is_set):
        return bool(cancel.is_set())
    if callable(cancel):
        return bool(cancel())
    return False


def _cancel_event_for(cancel: Any) -> threading.Event | None:
    """Adapt either threading.Event or a zero-arg callable to a threading.Event for RenderEngine."""
    if cancel is None:
        return None
    if isinstance(cancel, threading.Event):
        return cancel
    if hasattr(cancel, 'is_set') and callable(cancel.is_set):
        return cancel
    if callable(cancel):
        class _CallableEventAdapter:
            def is_set(self) -> bool:
                return bool(cancel())
        return _CallableEventAdapter()  # type: ignore[return-value]
    return None


def register_active_cache_manager(manager: 'SmartRenderCacheManager | None') -> None:
    """Register the active workspace SmartRenderCacheManager so live playback bypasses heavy FX on Blue clips."""
    global _ACTIVE_CACHE_MANAGER
    with _ACTIVE_CACHE_LOCK:
        _ACTIVE_CACHE_MANAGER = manager


def active_cache_manager() -> 'SmartRenderCacheManager | None':
    with _ACTIVE_CACHE_LOCK:
        return _ACTIVE_CACHE_MANAGER


def _overlapping_effect_clips(clip: Any, project: Any) -> tuple[Any, ...]:
    if project is None or clip is None:
        return ()
    c_start = int(getattr(clip, 'start', 0))
    c_end = int(getattr(clip, 'end', c_start + int(getattr(clip, 'duration', 0))))
    found = []
    for ec in getattr(project, 'effect_clips', ()):
        if not getattr(ec, 'enabled', True):
            continue
        ec_start = int(getattr(ec, 'start', 0))
        ec_end = int(getattr(ec, 'end', ec_start + int(getattr(ec, 'duration', 0))))
        if ec_start < c_end and ec_end > c_start:
            found.append(ec)
    return tuple(sorted(found, key=lambda e: (int(getattr(e, 'track', 0)), int(getattr(e, 'start', 0)), str(getattr(e, 'id', '')))))


def resolve_cached_segment_for_clip(
    project: Any,
    clip: Any,
    media: Any,
    manager: 'SmartRenderCacheManager | None' = None,
) -> Path | None:
    """Return the fingerprint-verified cached MP4 for a Blue heavy clip, or None if not cached/disabled."""
    mgr = manager if manager is not None else active_cache_manager()
    if mgr is None or not mgr.enabled or clip is None or media is None:
        return None
    if not clip_needs_smart_cache(clip, project):
        return None
    fp = clip_cache_fingerprint(clip, media, project, max_height=mgr.max_height)
    if mgr.has_valid_cache(fp):
        return mgr.cache_path_for(fp)
    return None


CACHE_STATE_CLEAN = 'clean'
CACHE_STATE_NEEDS = 'needs_cache'
CACHE_STATE_RENDERING = 'rendering'
CACHE_STATE_CACHED = 'cached'

CACHE_STATE_COLORS: dict[str, str | None] = {
    CACHE_STATE_CLEAN: None,
    CACHE_STATE_NEEDS: '#EF4444',      # Red: heavy FX, needs background render
    CACHE_STATE_RENDERING: '#F59E0B',  # Amber: background pre-rendering now
    CACHE_STATE_CACHED: '#38BDF8',     # Electric Blue: cached & fingerprint-matched
}


@dataclass(frozen=True)
class SmartRenderSpan:
    """Timeline span status rendered on the top Smart Render Bar."""
    clip_id: str
    clip_name: str
    track: int
    start_frame: int
    end_frame: int
    state: str
    fingerprint: str
    cache_path: Path | None
    reason: str


def _safe_serialize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, 'to_dict') and callable(obj.to_dict):
        try:
            return _safe_serialize(obj.to_dict())
        except Exception:
            pass
    if is_dataclass(obj):
        try:
            return _safe_serialize(asdict(obj))
        except Exception:
            return repr(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(x) for x in obj]
    return str(obj)


def clip_heavy_reasons(clip: Any, project: Any = None) -> tuple[str, ...]:
    """Return human-readable reason tags explaining why a clip benefits from smart background caching."""
    reasons: list[str] = []
    fx_stk = getattr(clip, 'live_fx_stack', None)
    if fx_stk is not None and hasattr(fx_stk, 'has_active_nodes') and fx_stk.has_active_nodes():
        reasons.append('Live FX')
    if any(getattr(e, 'enabled', False) for e in getattr(clip, 'effects', ())):
        reasons.append('Effects')
    if _overlapping_effect_clips(clip, project):
        reasons.append('FX Track')
    beauty = getattr(clip, 'beauty', None)
    if beauty is not None:
        active = beauty.is_active() if hasattr(beauty, 'is_active') else bool(getattr(beauty, 'enabled', False))
        if active:
            reasons.append('Beauty')
    optics = getattr(clip, 'optics', None)
    if optics is not None:
        if hasattr(optics, 'is_active'):
            opt_active = optics.is_active()
        elif hasattr(optics, 'is_default'):
            opt_active = bool(getattr(optics, 'enabled', True)) and not optics.is_default()
        else:
            opt_active = bool(getattr(optics, 'enabled', False))
        if opt_active:
            reasons.append('Optics')
    mask = getattr(clip, 'mask', None)
    if mask is not None:
        m_active = mask.is_active() if hasattr(mask, 'is_active') else bool(getattr(mask, 'enabled', False))
        if m_active:
            reasons.append('Mask')
    spatial_key = getattr(clip, 'spatial_key', None)
    if spatial_key is not None:
        sk_active = spatial_key.is_active() if hasattr(spatial_key, 'is_active') else bool(getattr(spatial_key, 'enabled', False))
        if sk_active:
            reasons.append('Spatial Key')
    stab = getattr(clip, 'stabilization', None)
    if stab is not None and getattr(stab, 'enabled', False):
        reasons.append('Stabilization')
    grade = getattr(clip, 'grade', None)
    if grade is not None and getattr(grade, 'enabled', False):
        has_lut = bool(getattr(grade, 'lut_path', ''))
        from .model import Grade
        is_def = (grade == Grade())
        if has_lut or not is_def:
            reasons.append('Color LUT' if has_lut else 'Color Grade')
    spd = getattr(clip, 'speed', 1)
    interp = str(getattr(clip, 'frame_interpolation', 'none') or 'none')
    shutter = float(getattr(clip, 'motion_blur_shutter', 0.0) or 0.0)
    if spd != 1 or interp != 'none' or shutter > 0.5:
        reasons.append('Speed / Interp')
    comp = getattr(clip, 'composite', None)
    if comp is not None:
        op = float(getattr(comp, 'opacity', 1.0))
        bm = str(getattr(comp, 'blend_mode', 'normal') or 'normal')
        if op < 0.999 or bm != 'normal':
            reasons.append('Composite')
    tr_cfg = getattr(clip, 'transform', None)
    if tr_cfg is not None and hasattr(tr_cfg, 'is_identity'):
        if not tr_cfg.is_identity():
            reasons.append('Transform')
    elif getattr(clip, 'motion_keyframes', ()):
        reasons.append('Motion')
    return tuple(reasons)


def clip_needs_smart_cache(clip: Any, project: Any = None) -> bool:
    """True when clip carries heavy non-destructive processing worth background caching."""
    return len(clip_heavy_reasons(clip, project)) > 0


def clip_cache_fingerprint(clip: Any, media: Any, project: Any, *, max_height: int = 720) -> str:
    """Compute strict SHA-256 fingerprint for one clip so any edit invalidates ONLY this clip."""
    media_path = str(getattr(media, 'path', '') or '')
    media_mtime = 0
    if media_path:
        try:
            st = Path(media_path).stat()
            media_mtime = int(st.st_mtime_ns) ^ int(st.st_size)
        except OSError:
            media_mtime = 0
    c_start = int(getattr(clip, 'start', 0))
    c_dur = int(getattr(clip, 'duration', 0))
    fx_layers = []
    for ec in _overlapping_effect_clips(clip, project):
        rel_s = max(0, int(ec.start) - c_start)
        rel_e = min(c_dur, int(ec.end) - c_start)
        if rel_e > rel_s:
            fx_layers.append({
                'track': int(ec.track),
                'rel_start': rel_s,
                'rel_end': rel_e,
                'effects': _safe_serialize(getattr(ec, 'effects', ())),
            })
    payload = {
        'v': 2,
        'max_h': int(max_height),
        'proj_w': int(getattr(project, 'width', 1920)),
        'proj_h': int(getattr(project, 'height', 1080)),
        'fps': round(float(getattr(project, 'fps', 30.0)), 4),
        'media_id': str(getattr(clip, 'media_id', '')),
        'media_path': media_path,
        'media_sig': media_mtime,
        'source_in': str(getattr(clip, 'source_in', 0)),
        'duration': c_dur,
        'speed': str(getattr(clip, 'speed', 1)),
        'frame_interpolation': str(getattr(clip, 'frame_interpolation', 'none') or 'none'),
        'motion_blur_shutter': float(getattr(clip, 'motion_blur_shutter', 0.0) or 0.0),
        'enabled': bool(getattr(clip, 'enabled', True)),
        'live_fx_stack': _safe_serialize(getattr(clip, 'live_fx_stack', None)),
        'effects': _safe_serialize(getattr(clip, 'effects', ())),
        'fx_track_layers': fx_layers,
        'grade': _safe_serialize(getattr(clip, 'grade', None)),
        'beauty': _safe_serialize(getattr(clip, 'beauty', None)),
        'optics': _safe_serialize(getattr(clip, 'optics', None)),
        'mask': _safe_serialize(getattr(clip, 'mask', None)),
        'spatial_key': _safe_serialize(getattr(clip, 'spatial_key', None)),
        'composite': _safe_serialize(getattr(clip, 'composite', None)),
        'stabilization': _safe_serialize(getattr(clip, 'stabilization', None)),
        'transform': _safe_serialize(getattr(clip, 'transform', None)),
        'motion_keyframes': _safe_serialize(getattr(clip, 'motion_keyframes', ())),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()[:20]


class SmartRenderCacheManager:
    """Disk-backed smart background render cache manager with per-clip fingerprint invalidation."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        enabled: bool = True,
        auto_idle_render: bool = True,
        max_height: int = 720,
        max_cache_bytes: int = 4 * 1024 ** 3,
    ):
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else DEFAULT_SMART_CACHE_DIR
        self.enabled = bool(enabled)
        self.auto_idle_render = bool(auto_idle_render)
        self.max_height = max(240, int(max_height))
        self.max_cache_bytes = max(32 * 1024 ** 2, int(max_cache_bytes))
        self._lock = threading.Lock()
        self._rendering_ids: set[str] = set()

    def enforce_quota(self, *, protected: frozenset[str] = frozenset()):
        from .project_autosave import enforce_disk_cache_quota
        return enforce_disk_cache_quota(
            self.cache_dir,
            max_bytes=self.max_cache_bytes,
            protected_names=protected,
            suffixes=('.mp4',),
        )

    def cache_path_for(self, fingerprint: str) -> Path:
        return self.cache_dir / f'clip_{fingerprint}.mp4'

    def has_valid_cache(self, fingerprint: str) -> bool:
        p = self.cache_path_for(fingerprint)
        try:
            return p.is_file() and p.stat().st_size >= 512
        except OSError:
            return False

    def mark_rendering(self, clip_id: str) -> None:
        with self._lock:
            self._rendering_ids.add(str(clip_id))

    def unmark_rendering(self, clip_id: str) -> None:
        with self._lock:
            self._rendering_ids.discard(str(clip_id))

    def is_rendering(self, clip_id: str) -> bool:
        with self._lock:
            return str(clip_id) in self._rendering_ids

    def classify_project(self, project: Any) -> list[SmartRenderSpan]:
        """Classify all video clips on the timeline into Clean / Red / Amber / Blue cache spans."""
        if project is None:
            return []
        media_map = {m.id: m for m in getattr(project, 'media', ())}
        spans: list[SmartRenderSpan] = []
        for clip in sorted(getattr(project, 'clips', ()), key=lambda c: (c.start, c.track, c.id)):
            if not project.is_video_track(clip.track):
                continue
            media = media_map.get(clip.media_id)
            if media is None or not getattr(media, 'has_video', False):
                continue
            reasons = clip_heavy_reasons(clip, project)
            if not reasons:
                spans.append(SmartRenderSpan(
                    clip_id=clip.id,
                    clip_name=str(getattr(media, 'name', clip.id)),
                    track=int(clip.track),
                    start_frame=int(clip.start),
                    end_frame=int(clip.end),
                    state=CACHE_STATE_CLEAN,
                    fingerprint='',
                    cache_path=None,
                    reason='',
                ))
                continue
            fp = clip_cache_fingerprint(clip, media, project, max_height=self.max_height)
            cpath = self.cache_path_for(fp)
            if self.is_rendering(clip.id):
                state = CACHE_STATE_RENDERING
            elif self.has_valid_cache(fp):
                state = CACHE_STATE_CACHED
            else:
                state = CACHE_STATE_NEEDS
            spans.append(SmartRenderSpan(
                clip_id=clip.id,
                clip_name=str(getattr(media, 'name', clip.id)),
                track=int(clip.track),
                start_frame=int(clip.start),
                end_frame=int(clip.end),
                state=state,
                fingerprint=fp,
                cache_path=cpath if state == CACHE_STATE_CACHED else None,
                reason=' + '.join(reasons),
            ))
        return spans

    def pre_render_clip(
        self,
        project: Any,
        clip_id: str,
        *,
        cancel=None,
        progress=None,
    ) -> Path:
        """Pre-render one timeline clip through the exact CutCat RenderEngine into the cache dir."""
        clip = next((c for c in getattr(project, 'clips', ()) if c.id == clip_id), None)
        if clip is None:
            raise ValueError(f'Clip not found: {clip_id}')
        media = next((m for m in getattr(project, 'media', ()) if m.id == clip.media_id), None)
        if media is None or not Path(media.path).is_file():
            raise FileNotFoundError(f'Media source unavailable for clip {clip_id}')

        fp = clip_cache_fingerprint(clip, media, project, max_height=self.max_height)
        target = self.cache_path_for(fp)
        if self.has_valid_cache(fp):
            if progress:
                progress(1.0)
            return target

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Scale down only above max_height while preserving exact aspect ratio & even H.264 dims
        pw = int(getattr(project, 'width', 1920))
        ph = int(getattr(project, 'height', 1080))
        if ph > self.max_height:
            ratio = self.max_height / float(ph)
            out_h = max(2, (int(round(ph * ratio)) // 2) * 2)
            out_w = max(2, (int(round(pw * ratio)) // 2) * 2)
        else:
            out_w = max(2, (pw // 2) * 2)
            out_h = max(2, (ph // 2) * 2)

        first_vtrack = project.video_tracks[0] if getattr(project, 'video_tracks', None) else 0
        isolated_clip = replace(
            clip,
            start=0,
            track=first_vtrack,
            muted=True,
            source_audio_enabled=False,
            audio_mix_anchor=None,
        )
        # Preserve overlapping FX adjustment layers shifted into [0, clip.duration).
        shifted_fx = []
        c_start = int(clip.start)
        c_dur = int(clip.duration)
        for ec in _overlapping_effect_clips(clip, project):
            rel_s = max(0, int(ec.start) - c_start)
            rel_e = min(c_dur, int(ec.end) - c_start)
            if rel_e > rel_s:
                shifted_fx.append(replace(ec, start=rel_s, duration=rel_e - rel_s))

        sub_project = replace(
            project,
            width=out_w,
            height=out_h,
            clips=[isolated_clip],
            captions=[],
            overlays=[],
            effect_clips=shifted_fx,
            video_transitions=[],
            audio_crossfades=[],
            av_links=[],
            clip_groups=[],
        )

        from .render import RenderEngine
        tmp_path = self.cache_dir / f'clip_{fp}.{threading.get_ident()}.part.mp4'
        cancel_ev = _cancel_event_for(cancel)
        self.mark_rendering(clip_id)
        engine = RenderEngine(timeout=180)
        try:
            engine.render(sub_project, tmp_path, progress=progress, cancel=cancel_ev, preview=True)
            if _is_cancelled(cancel):
                raise InterruptedError('Smart cache render cancelled')
            if not tmp_path.is_file() or tmp_path.stat().st_size < 512:
                raise RuntimeError('Smart cache render produced empty output')
            tmp_path.replace(target)
            self.enforce_quota(protected=frozenset({target.name}))
            return target
        finally:
            engine.close()
            self.unmark_rendering(clip_id)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def invalidate_clip(self, project: Any, clip_id: str) -> bool:
        """Delete any cached file currently matching ``clip_id``."""
        clip = next((c for c in getattr(project, 'clips', ()) if c.id == clip_id), None)
        if clip is None:
            return False
        media = next((m for m in getattr(project, 'media', ()) if m.id == clip.media_id), None)
        if media is None:
            return False
        fp = clip_cache_fingerprint(clip, media, project, max_height=self.max_height)
        p = self.cache_path_for(fp)
        if p.is_file():
            try:
                p.unlink()
                return True
            except OSError:
                return False
        return False

    def clear_cache(self) -> int:
        """Delete all pre-rendered smart cache MP4 segments and return count removed."""
        if not self.cache_dir.is_dir():
            return 0
        removed = 0
        for p in self.cache_dir.glob('clip_*.mp4'):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        return removed

    def cache_stats(self) -> dict[str, Any]:
        files = list(self.cache_dir.glob('clip_*.mp4')) if self.cache_dir.is_dir() else []
        total_bytes = sum((f.stat().st_size for f in files if f.is_file()), 0)
        return {
            'cache_dir': str(self.cache_dir),
            'file_count': len(files),
            'total_bytes': int(total_bytes),
            'total_mb': round(total_bytes / (1024.0 * 1024.0), 2),
        }


class _SmartCacheWorker(QThread):
    """Single-clip cancellable background worker for silent idle pre-rendering."""
    clip_started = Signal(str, str, int, int)
    clip_finished = Signal(str, str, str, bool, str, int, int)

    def __init__(
        self,
        manager: SmartRenderCacheManager,
        project_snapshot: Any,
        items: list[tuple[str, str, str]],
        parent=None,
    ):
        super().__init__(parent)
        self._manager = manager
        self._project = project_snapshot
        self._items = list(items)  # [(clip_id, clip_name, fingerprint), ...]
        self._cancel = threading.Event()

    def request_cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        total = len(self._items)
        for idx, (cid, cname, fp) in enumerate(self._items, start=1):
            if self._cancel.is_set():
                return
            self.clip_started.emit(cid, cname, idx, total)
            try:
                self._manager.pre_render_clip(
                    self._project,
                    cid,
                    cancel=self._cancel,
                )
                self.clip_finished.emit(cid, cname, fp, True, '', idx, total)
            except Exception as exc:
                if self._cancel.is_set():
                    return
                LOGGER.warning('Background smart pre-render failed for clip %s (%s): %s', cid, cname, exc)
                self.clip_finished.emit(cid, cname, fp, False, str(exc), idx, total)


class SmartRenderCacheController(QObject):
    """Coordinates idle-debounced (2.0s) background pre-rendering and Red/Amber/Blue bar updates."""
    spans_changed = Signal(list)
    status_message = Signal(str)

    def __init__(self, manager: SmartRenderCacheManager | None = None, *, idle_ms: int = 2000, parent=None):
        super().__init__(parent)
        self.manager = manager or SmartRenderCacheManager()
        register_active_cache_manager(self.manager)
        self._project = None
        self._worker: _SmartCacheWorker | None = None
        self._worker_signature: tuple[tuple[str, str], ...] = ()
        self._retiring_workers: list[_SmartCacheWorker] = []
        self._failed_fingerprints: dict[str, str] = {}
        self._spans: list[SmartRenderSpan] = []
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(max(250, int(idle_ms)))
        self._idle_timer.timeout.connect(self._on_idle_timeout)

    @property
    def spans(self) -> list[SmartRenderSpan]:
        return list(self._spans)

    @property
    def is_rendering_active(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def set_enabled(self, enabled: bool) -> None:
        self.manager.enabled = bool(enabled)
        if not self.manager.enabled:
            self.cancel_active()
        self.refresh_spans()

    def set_auto_idle(self, auto_idle: bool) -> None:
        self.manager.auto_idle_render = bool(auto_idle)
        if not self.manager.auto_idle_render:
            self._idle_timer.stop()

    def on_project_changed(self, project: Any, *, schedule_idle: bool = True) -> list[SmartRenderSpan]:
        """Recompute Red/Blue spans; keep an unaffected in-flight render alive or restart the 2s idle timer."""
        self._project = project
        spans = self.refresh_spans()
        pending_sig = tuple(
            (s.clip_id, s.fingerprint)
            for s in spans
            if s.state in (CACHE_STATE_NEEDS, CACHE_STATE_RENDERING)
            and s.fingerprint not in self._failed_fingerprints
        )
        # Keep the running worker alive when an unrelated edit (audio/caption/selection)
        # did not invalidate any pending video clip fingerprint!
        if self._worker is not None and self._worker.isRunning():
            if pending_sig and set(pending_sig) <= set(self._worker_signature):
                return spans
            self.cancel_active(wait=False)
            spans = self.refresh_spans()
        if schedule_idle and self.manager.enabled and self.manager.auto_idle_render:
            if any(s.state == CACHE_STATE_NEEDS and s.fingerprint not in self._failed_fingerprints for s in spans):
                self._idle_timer.start()
            else:
                self._idle_timer.stop()
        return spans

    def refresh_spans(self) -> list[SmartRenderSpan]:
        if not self.manager.enabled or self._project is None:
            self._spans = []
        else:
            self._spans = self.manager.classify_project(self._project)
        self.spans_changed.emit(list(self._spans))
        return list(self._spans)

    def start_prerender_now(self, *, retry_failed: bool = False) -> int:
        """Immediately kick off background caching for all currently Red clips."""
        self._idle_timer.stop()
        if not self.manager.enabled or self._project is None:
            return 0
        if retry_failed:
            self._failed_fingerprints.clear()
        self.cancel_active(wait=False)
        spans = self.refresh_spans()
        pending = [
            (s.clip_id, s.clip_name, s.fingerprint)
            for s in spans
            if s.state == CACHE_STATE_NEEDS and s.fingerprint not in self._failed_fingerprints
        ]
        if not pending:
            return 0
        import copy
        snap = copy.deepcopy(self._project)
        worker = _SmartCacheWorker(self.manager, snap, pending, self)
        worker.clip_started.connect(self._on_worker_clip_started)
        worker.clip_finished.connect(self._on_worker_clip_finished)
        worker.finished.connect(lambda w=worker: self._on_worker_done(w))
        self._worker = worker
        self._worker_signature = tuple((cid, fp) for cid, _name, fp in pending)
        worker.start()
        return len(pending)

    def _on_idle_timeout(self) -> None:
        if self.manager.enabled and self.manager.auto_idle_render:
            self.start_prerender_now(retry_failed=False)

    def _on_worker_clip_started(self, clip_id: str, clip_name: str, idx: int, total: int) -> None:
        self.refresh_spans()
        self.status_message.emit(
            tr('Background pre-rendering ({idx}/{total}): {name}…', idx=idx, total=total, name=clip_name)
        )

    def _on_worker_clip_finished(
        self, clip_id: str, clip_name: str, fingerprint: str, ok: bool, err: str, idx: int, total: int
    ) -> None:
        if not ok and fingerprint:
            self._failed_fingerprints[fingerprint] = err or 'render failed'
            self.status_message.emit(
                tr('Background pre-render skipped for {name}: {error}', name=clip_name, error=(err or 'error')[:120])
            )
        elif ok:
            self._failed_fingerprints.pop(fingerprint, None)
            if idx >= total:
                self.status_message.emit(
                    tr('Background pre-render complete ({total} clip(s) cached · Blue bar).', total=total)
                )
            else:
                self.status_message.emit(
                    tr('Pre-rendered {name} ({idx}/{total}) · Blue cache ready', name=clip_name, idx=idx, total=total)
                )
        self.refresh_spans()

    def _on_worker_done(self, worker: _SmartCacheWorker) -> None:
        if self._worker is worker:
            self._worker = None
            self._worker_signature = ()
        if worker in self._retiring_workers:
            self._retiring_workers.remove(worker)
        worker.deleteLater()
        self.refresh_spans()

    def cancel_active(self, *, wait: bool = False) -> None:
        self._idle_timer.stop()
        worker = self._worker
        self._worker = None
        self._worker_signature = ()
        if worker is not None:
            try:
                worker.clip_started.disconnect()
                worker.clip_finished.disconnect()
            except Exception:
                pass
            worker.request_cancel()
            if wait and worker.isRunning():
                worker.wait(3000)
                worker.deleteLater()
            elif worker.isRunning():
                self._retiring_workers.append(worker)
            else:
                worker.deleteLater()
        if wait:
            for retiring in list(self._retiring_workers):
                retiring.request_cancel()
                if retiring.isRunning():
                    retiring.wait(3000)
                if retiring in self._retiring_workers:
                    self._retiring_workers.remove(retiring)
                retiring.deleteLater()

    def shutdown(self) -> None:
        self.cancel_active(wait=True)
