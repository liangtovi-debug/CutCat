"""Preview-only portrait processing for a serial, off-UI video worker.

Input and output are straight RGBA8 on the fitted canvas, before geometry.
This is not the export / paused-still path. Complex face settings use the
original beauty evaluator at proxy size. On larger proxies ordinary skin and
makeup corrections use a 160-pixel long-edge difference image. Small details
in these corrections may differ from rendering at full size. Geometry remains
at proxy size. Matte anchors run the original 512-square MODNet. Between anchors
we propagate the soft matte only over short intervals with consistent motion.
Cuts, seeks and failed motion estimates need a synchronous inference. One
worker shared by all layers refreshes anchors in the background. A native
inference cannot be interrupted. Neither a fixed frame rate nor seamless motion
at occlusions is guaranteed. Missing models, invalid output and cancellation
raise instead of publishing a bypassed frame. Call close() on the owning worker.

The caller owns all non-portrait effects and the fallback to rendered ranges.
Use a detached project for one playback job, never share a stage among workers.
Windows may use onnxruntime-directml 1.24.4 for the bundled MODNet only.
CUTCAT_DISABLE_DML=1 forces OpenCV. No installation or network access here.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import hashlib
import os
from threading import Event, Lock

import numpy as np

from . import beauty, foreground_matting as matting
from .face_detect import FaceTrackSmoother

_TEXTURE_ONLY = {'smooth', 'denoise', 'hd_sharpen', 'clarity'}
_TONES = tuple(k for k in beauty._SKIN_AND_MAKEUP if k not in _TEXTURE_ONLY)
_ORIG_APPLY_BEAUTY = beauty.apply_beauty_rgb
DIRECTML_VERSION = '1.24.4'
_MODNET_SHA256 = '07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9'


def supports(clip):
    """Cheap planning check. No model load or file access in the UI thread."""
    return all(not effect.enabled or effect.amount == 0 or effect.kind == 'portrait_cutout'
               for effect in clip.effects)


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Portrait preview cancelled')


def _rgb8(styled, *, in_place=False):
    if styled.dtype != np.float32:
        raise ValueError('Invalid beauty output')
    lo, hi = float(styled.min()), float(styled.max())
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise ValueError('Invalid beauty output')
    if in_place and styled.flags.writeable:
        out = styled
        np.clip(out, np.float32(0.), np.float32(1.), out=out)
    else:
        out = np.clip(styled, np.float32(0.), np.float32(1.))
    out *= np.float32(255.)
    np.rint(out, out=out)
    return out.astype(np.uint8)


def _beautify(rgb, settings, tracker):
    import cv2
    h, w = rgb.shape[:2]
    if (max(w,h)>288 and min(w,h)>=96 and settings.needs_detail()
            and not settings.retouch_strokes and not settings.needs_body()
            and not (settings.use_feature_mask or settings.use_selfie_mask or settings.use_face_mesh)
            and not settings.teeth_guard and settings.target_face_index<0
            and isinstance(tracker,FaceTrackSmoother)
            and not any(getattr(settings,k) for k in (*beauty._RESHAPE_FIELDS,
                                                       'nose_bridge','nose_mountain'))
            and any(getattr(settings,k) for k in beauty._SKIN_AND_MAKEUP)):
        # Evaluate blemishes and pore detail on the original guide, then
        # use the existing fast, low-frequency tone/smooth pass. Detect once
        # directly on uint8 at 256px long-edge (exact 0.5x on 512px guides,
        # skipping float32->uint8 roundtrip and redundant buffer copies).
        beauty.validate_beauty_settings(settings)
        detected = beauty.detect_faces_rgb_u8(rgb, score_threshold=.42, max_side=256)
        scale = 160. / max(w,h)
        sw,sh = max(16,round(w*scale)), max(16,round(h*scale))
        if detected:
            local = replace(settings,**dict.fromkeys(beauty.BEAUTY_FIELDS,0.))
            f32 = rgb.astype(np.float32)
            f32 *= np.float32(1./255.)
            owned = {'_owned_f32': True} if beauty.apply_beauty_rgb is _ORIG_APPLY_BEAUTY else {}
            base = beauty.apply_beauty_rgb(
                f32, local, faces=detected, tracker=tracker,
                detail_analysis_limit=192, **owned)
            small = cv2.resize(base,(sw,sh),interpolation=cv2.INTER_AREA)
            scaled = tuple(f.scaled(sw/w,sh/h) for f in tracker.current_faces)
            tone = replace(settings,**dict.fromkeys(beauty.DETAIL_FIELDS,0.))
            styled = beauty.apply_beauty_rgb(small,tone,faces=scaled)
            delta = cv2.resize(styled-small,(w,h),interpolation=cv2.INTER_LINEAR)
            base += delta
            return _rgb8(base, in_place=True)
        from .beauty_detail import begin_detail_frame
        begin_detail_frame(tracker)
        tracker.update(())
        small = cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA).astype(np.float32)
        small *= np.float32(1./255.)
        tone = replace(settings,**dict.fromkeys(beauty.DETAIL_FIELDS,0.))
        styled = beauty.apply_beauty_rgb(small,tone,faces=())
        delta = cv2.resize(styled-small,(w,h),interpolation=cv2.INTER_LINEAR)
        return cv2.addWeighted(rgb, 1., delta, 255., 0., dtype=cv2.CV_8U)
    if (max(w, h) <= 288 or min(w, h) < 96 or settings.use_face_mesh
            or settings.use_feature_mask or settings.use_selfie_mask or settings.needs_body()
            or settings.needs_detail() or settings.teeth_guard
            or any(getattr(settings,k) for k in beauty.SIDE_FIELDS)
            or settings.target_face_index >= 0
            or not any(getattr(settings, name) for name in _TONES)):
        owned = {'_owned_f32': True} if beauty.apply_beauty_rgb is _ORIG_APPLY_BEAUTY else {}
        if max(w, h) > 288 and isinstance(tracker, FaceTrackSmoother) and not settings.needs_body():
            beauty.validate_beauty_settings(settings)
            detected = beauty.detect_faces_rgb_u8(rgb, score_threshold=.42, max_side=256)
            if not detected and not any(getattr(settings, k) for k in beauty._SKIN_AND_MAKEUP):
                from .beauty_detail import begin_detail_frame
                begin_detail_frame(tracker)
                tracker.update(())
                return rgb
            f32 = rgb.astype(np.float32)
            f32 *= np.float32(1./255.)
            return _rgb8(beauty.apply_beauty_rgb(
                f32, settings, faces=detected, tracker=tracker, **owned), in_place=True)
        f32 = rgb.astype(np.float32)
        f32 *= np.float32(1./255.)
        return _rgb8(beauty.apply_beauty_rgb(f32, settings, tracker=tracker, **owned),
                     in_place=True)

    scale = 160. / max(w, h)
    sw, sh = max(16, round(w * scale)), max(16, round(h * scale))
    base = rgb
    if any(getattr(settings, key) for key in beauty._RESHAPE_FIELDS):
        # Applying a low-resolution warp on top of unwarped sharp features
        # would double the eyes and jaw outline. Keep geometry at proxy size.
        beauty.validate_beauty_settings(settings)
        faces = tracker.update(beauty.detect_faces_rgb_u8(rgb, score_threshold=.42, max_side=256))
        scaled = tuple(face.scaled(sw / w, sh / h) for face in faces)
        base = rgb.astype(np.float32) / 255.
        if not faces:
            # Keep the skin-centroid fallback rules in the original evaluator.
            skin, coverage = beauty._skin_matte(cv2.resize(base, (sw, sh), interpolation=cv2.INTER_AREA))
            if coverage < .008 and not any(getattr(settings, key) for key in (
                    'smooth', 'whiten', 'even_tone', 'clarity', 'glow', 'denoise', 'hd_sharpen', 'relight')):
                return rgb
            faces = (beauty._fallback_face_from_skin(skin, coverage).scaled(w / sw, h / sh),)
        for face in faces:
            base = beauty._deform_face_roi(base, face, settings)
        settings = replace(settings, **dict.fromkeys(beauty._RESHAPE_FIELDS, 0.))
        base = _rgb8(base)
        tracker = None
        if not scaled and not any(getattr(settings, key) for key in (
                'smooth', 'whiten', 'even_tone', 'clarity', 'glow', 'denoise', 'hd_sharpen', 'relight')):
            scaled = None
    else:
        scaled = None
    small = cv2.resize(base, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    styled = beauty.apply_beauty_rgb(small, settings, faces=scaled, tracker=tracker)
    delta = cv2.resize(styled - small, (w, h), interpolation=cv2.INTER_LINEAR)
    if not np.isfinite(delta).all():
        raise ValueError('Invalid beauty output')
    return cv2.addWeighted(base, 1., delta, 255., 0., dtype=cv2.CV_8U)


@dataclass
class _Anchor:
    frame: int
    rgb: np.ndarray
    matte: np.ndarray
    guide: np.ndarray | None = None
    # Coarse original reference and last validated backward displacement.
    # Every lookup resamples the unmodified anchor just once.
    flow_hint: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class _History:
    identity: tuple
    tracker: FaceTrackSmoother
    last: int
    anchor: _Anchor | None = None


class _Cancel:
    def __init__(self, stop, cancel):
        self.stop = stop
        self.cancel = cancel

    def is_set(self):
        return self.stop.is_set() or (self.cancel is not None and self.cancel.is_set())


def _open_directml(edge=512):
    if type(edge) is not int or edge not in (256,384,512):
        raise ValueError('Invalid preview mask size')
    import onnxruntime as ort
    ort.disable_telemetry_events()
    if ort.__version__ != DIRECTML_VERSION or 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML provider unavailable')
    path = matting.model_path()
    if path is None or path.stat().st_size != 25888640:
        raise RuntimeError('MODNet model unavailable')
    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != _MODNET_SHA256:
        raise RuntimeError('Unrecognized MODNet model')
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    # Static shapes avoid a large first-inference compilation stall.
    for dimension, value in [('batch_size', 1), ('height', edge), ('width', edge)]:
        options.add_free_dimension_override_by_name(dimension, value)
    session = ort.InferenceSession(model, sess_options=options, providers=['DmlExecutionProvider'])
    session.disable_fallback()
    if session.get_providers()[0] != 'DmlExecutionProvider':
        raise RuntimeError('DirectML provider unavailable')
    return session


def _infer_directml(session, rgb, edge=512):
    import cv2
    resized = cv2.resize(rgb, (edge, edge), interpolation=cv2.INTER_AREA)
    tensor = resized.astype(np.float32) / 127.5 - 1.
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])
    result = session.run(None, {'input': tensor})[0]
    if (result.shape != (1, 1, edge, edge) or result.dtype != np.float32
            or not np.isfinite(result).all()):
        raise ValueError('Invalid MODNet output')
    h, w = rgb.shape[:2]
    return cv2.resize(np.clip(result[0, 0], 0., 1.), (w, h), interpolation=cv2.INTER_LINEAR)


def _segment(infer, frame, rgb, cancel, guide=None):
    _check(cancel)
    alpha = infer(rgb, cancel)
    _check(cancel)
    if (alpha.shape != rgb.shape[:2] or alpha.dtype != np.float32
            or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError('Invalid MODNet output')
    return _Anchor(frame, rgb, alpha, guide)


class PortraitStage:
    """One stage per playback stream. All frame numbers are timeline frames."""

    supports = staticmethod(supports)

    def __init__(self, project, width, height, *, session_pool=None):
        if (type(width) is not int or type(height) is not int or min(width, height) < 1
                or width * height > 16_777_216):
            raise ValueError('Invalid picture dimensions')
        self.project = project
        self.width, self.height = width, height
        self.scale = min(width / project.width, height / project.height)
        self._history = OrderedDict()
        self._tracks = self._coarse_grid = None
        self._flow = None
        self._grid = None
        self._executor = None
        self._tones = None
        self._pending = None
        self._stop = Event()
        # The monitor's serial worker can reuse one validated device session.
        # Never cache image data, history or brush settings between play intents.
        self._sessions = session_pool
        self.matte_edge = 512
        self._dml = None
        self._dml_lock = Lock()
        self._use_dml = os.name == 'nt' and os.environ.get('CUTCAT_DISABLE_DML') != '1'
        self.provider = 'OpenCV'
        # Do not extrapolate beyond a third of a second or ten frames.
        self._limit = min(10, int(project.fps / 3)) if min(width, height) >= 96 else 0
        self._refresh = max(2, self._limit // 2)
        self.continuous = False
        self.inferences = self.propagated = self.prefetched = self.reused = 0

    def close(self):
        self._stop.set()
        if self._tones is not None:
            self._tones.shutdown(wait=True, cancel_futures=True)
            self._tones = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._pending = self._grid = self._flow = None
        self._coarse_grid = self._dml = None
        self._history.clear()

    def prepare(self, cancel):
        """Load the optional device before the audio clock starts."""
        if self._use_dml and self._dml is None:
            _check(cancel)
            try:
                if self._sessions is not None:
                    if self._sessions.get('modnet_edge',512) != self.matte_edge:
                        # Keep only one network on an integrated GPU. Each
                        # compiled session has its own static tensor shape.
                        self._sessions.pop('modnet',None)
                        self._sessions.pop('modnet_edge',None)
                    self._dml = self._sessions.get('modnet')
                if self._dml is None:
                    self._dml = _open_directml() if self.matte_edge==512 else _open_directml(self.matte_edge)
                    if self._sessions is not None:
                        self._sessions['modnet'] = self._dml
                        if self.matte_edge!=512:
                            self._sessions['modnet_edge'] = self.matte_edge
            except Exception:
                self._use_dml = False
                self._dml = None
            _check(cancel)

    def _infer(self, rgb, cancel):
        if self._use_dml:
            # DirectML permits one Run at a time per session. The stage
            # owns its session and bounds memory to one even on many layers.
            with self._dml_lock:
                _check(cancel)
                if self._use_dml:
                    try:
                        self.prepare(cancel)
                        if not self._use_dml:
                            return matting.portrait_matte_rgb_u8(rgb, cancel=cancel)
                        _check(cancel)
                        alpha = _infer_directml(self._dml, rgb, self.matte_edge)
                        self.provider = 'DmlExecutionProvider'
                        return alpha
                    except Exception:
                        _check(cancel)
                        self._use_dml = False
                        if self._sessions is not None:
                            self._sessions.pop('modnet',None)
                            self._sessions.pop('modnet_edge',None)
                        self._dml = None
                        self.provider = 'OpenCV'
        return matting.portrait_matte_rgb_u8(rgb, cancel=cancel)

    def _motion(self, anchor, rgb):
        """Backward optical flow from current pixels to the unmodified anchor."""
        import cv2
        w, h = self.width, self.height
        if self._flow is None:
            ratio = min(1., (192. if self.continuous else 160.) / max(w, h))
            self._tracks = max(32, round(w * ratio)), max(32, round(h * ratio))
            self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            self._coarse_grid = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32)
                                                       for n in self._tracks]), -1)
            self._grid = np.stack(np.meshgrid(np.arange(w, dtype=np.float32),
                                               np.arange(h, dtype=np.float32)), -1)
        tw, th = self._tracks
        hint = anchor.flow_hint if self.continuous else None
        original = anchor.rgb if anchor.guide is None else anchor.guide
        prev = hint[0] if hint is not None else cv2.resize(original, (tw, th), interpolation=cv2.INTER_AREA)
        cur = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        if max(cv2.mean(cv2.absdiff(prev, cur))[:3]) > 22:
            return None
        # DIS writes its output into the optional initial estimate. Retain
        # the last verified seed if this attempt fails confidence checks.
        seed = None if hint is None else hint[1].copy()
        flow = self._flow.calc(cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY),
                               cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY), seed)
        if not np.isfinite(flow).all() or cv2.norm(flow, cv2.NORM_INF) > min(tw, th) * .17:
            return None
        # Reject local disocclusion too, even on a mostly static background.
        sample = self._coarse_grid + flow
        aligned = cv2.remap(prev, sample, None, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        residual = cv2.absdiff(aligned, cur)
        if (max(cv2.mean(residual)[:3]) > 7 or
                cv2.blur(residual, (9, 9)).max() > 52):
            return None
        if self.continuous:
            anchor.flow_hint = (prev, flow)
        scaled = flow * np.array([w/tw, h/th], dtype=np.float32)
        coords = cv2.resize(scaled, (w, h))
        coords += self._grid
        return cv2.remap(anchor.matte, coords, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _collect(self):
        if self._pending is not None and self._pending[1].done():
            owner, task = self._pending
            self._pending = None
            if self._history.get(owner.identity[0]) is owner:
                update = task.result()
                if owner.anchor is not None and owner.anchor.frame < update.frame:
                    owner.anchor = update

    def _propagate(self, anchor, rgb):
        import cv2
        try:
            return self._motion(anchor, rgb)
        except (AttributeError, cv2.error):
            return None

    def _matte(self, history, frame, rgb, cancel, *, guide=None, prediction=None):
        anchor = history.anchor
        while anchor is not None:
            age = frame - anchor.frame
            if np.array_equal(anchor.rgb, rgb):
                anchor.frame = frame
                anchor.guide = guide
                anchor.flow_hint = None
                self.reused += 1
                return anchor.matte
            if 0 < age <= self._limit:
                if prediction is not None and prediction[0] is anchor:
                    propagated = prediction[1]
                else:
                    propagated = self._propagate(anchor, rgb if guide is None else guide)
                if propagated is not None:
                    self.propagated += 1
                    if age >= self._refresh and self._pending is None:
                        if self._executor is None:
                            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-matte')
                        self._pending = history, self._executor.submit(
                            _segment, self._infer, frame, rgb, _Cancel(self._stop, cancel), guide)
                        self.inferences += 1
                        self.prefetched += 1
                    return propagated
            # When the old anchor expires or tracking is lost, try the newer
            # in-flight anchor before contending for the same non-reentrant net.
            if self._pending is None or self._pending[0] is not history:
                break
            _, task = self._pending
            while not task.done():
                _check(cancel)
                wait([task], timeout=.01)
            self._pending = None
            candidate = task.result()
            if candidate.frame <= anchor.frame:
                break
            history.anchor = anchor = candidate
        # No placeholder if tracking fails or a new shot begins.
        self.inferences += 1
        history.anchor = _segment(self._infer, frame, rgb, cancel, guide)
        return history.anchor.matte

    def apply(self, clip, frame, rgba, cancel):
        """Apply post-grade beauty, then straight matte and local despill."""
        if self._stop.is_set():
            raise RuntimeError('Portrait preview is closed')
        _check(cancel)
        if (type(frame) is not int or not clip.start <= frame < clip.end
                or not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8
                or rgba.shape != (self.height, self.width, 4)):
            raise ValueError('Invalid portrait preview frame')
        if not supports(clip):
            raise ValueError('Unsupported portrait preview effect')
        self._collect()
        local = frame - clip.start
        active = [s for s in matting.cutout_spans(self.project, clip) if s[0] <= local < s[1]]
        has_beauty = beauty.has_active_beauty(clip)
        if not active and not has_beauty:
            self._history.pop(clip.id, None)
            return np.ascontiguousarray(rgba)
        identity = (clip.id, clip.media_id, clip.start, clip.source_in, clip.speed, replace(clip.beauty))
        history = self._history.pop(clip.id, None)
        if not history or history.identity != identity or history.last + 1 != frame:
            # A scheduler drop is not a new shot. Keep only an unexpired
            # segmentation reference, never a stale face position. _matte
            # still rejects motion, residual errors and occlusion. A user
            # seek creates an entirely new PortraitStage.
            tracker = FaceTrackSmoother(alpha=.60, hold_frames=3)
            gap_limit = self._limit if self.continuous else min(4,self._limit)
            if (history and history.identity==identity and history.anchor is not None
                    and 1 < frame-history.last <= gap_limit
                    and 0 < frame-history.anchor.frame <= self._limit):
                # Keep ownership of any background segmentation refresh.
                # Replacing the history here would orphan that future.
                history.tracker = tracker
            else:
                history = _History(identity,tracker,frame)
        history.last = frame
        # Do not retain a slice into a decoder-owned/recyclable layer stack.
        import cv2
        rgb = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
        guide = prediction = None
        if has_beauty:
            # For tone-only adjustments, movement depends on the source
            # geometry. Estimate it on the unmodified guide while evaluating
            # beauty. Every network inference still sees the styled pixels.
            # Never reuse the guide for a face/body warp or across a seek.
            settings = clip.beauty
            if (self.continuous and active and self._limit and self.width * self.height <= 1024**2
                    and not settings.needs_body()
                    and not any(getattr(settings, k) for k in beauty._RESHAPE_FIELDS)):
                guide = rgb
            anchor = history.anchor
            if (guide is not None and anchor is not None and anchor.guide is not None
                    and 0 < frame-anchor.frame <= self._limit):
                if self._tones is None:
                    self._tones = ThreadPoolExecutor(max_workers=1, thread_name_prefix='cutcat-tones')
                task = self._tones.submit(_beautify, rgb, settings, history.tracker)
                try:
                    prediction = (anchor, self._propagate(anchor, guide))
                finally:
                    # Do not let a failed flow leave a task using the tracker.
                    rgb = task.result()
            else:
                rgb = _beautify(rgb, settings, history.tracker)
            _check(cancel)
        if active:
            strength = max(span[2] for span in active)
            if not 0 < strength <= 1:
                raise ValueError('Invalid portrait preview strength')
            matte = self._matte(history, frame, rgb, cancel, guide=guide, prediction=prediction)
            _check(cancel)
            corrections = next((s[3] for s in active if len(s) > 3 and s[3]), None)
            if corrections:
                from .matte_refine import refine_alpha, despill_rgb16
                edge = corrections['edge']
                scale = min(1., self.scale)
                if edge and scale != 1:
                    edge = (1 if edge > 0 else -1) * max(1, round(abs(edge) * scale))
                data = dict(corrections, edge=edge, softness=corrections['softness'] * scale)
                matte = refine_alpha(matte, data, local)
                if corrections['despill']:
                    encoded = rgb.astype(np.uint16) * 257
                    despill_rgb16(encoded, matte, corrections['despill'] * strength)
                    rgb = ((encoded.astype(np.uint32) + 128) // 257).astype(np.uint8)
            coverage = matte if strength == 1 else (1. - strength) + strength * matte
            alpha = cv2.multiply(cv2.extractChannel(rgba, 3), coverage, dtype=cv2.CV_8U)
        else:
            history.anchor = None
            alpha = cv2.extractChannel(rgba, 3)
        output = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
        cv2.insertChannel(alpha, output, 3)
        _check(cancel)
        self._history[clip.id] = history
        while len(self._history) > 8:
            self._history.popitem(last=False)
        return output
