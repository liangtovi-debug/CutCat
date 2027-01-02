"""Python bridge to the Resident Native C Media Graph DLL (D3D11VA + WGL_NV_DX_interop2 Zero-Copy).

Loads ``cutcat_native_graph.dll`` linked against Qt 6.8.3's bundled FFmpeg 7.1.1
DLLs (``avutil-59.dll``, ``avcodec-61.dll``, ``avformat-61.dll``), enabling:
  - In-process multi-stream LRU hardware decoding (zero subprocess spawn per seek)
  - True Zero-Copy D3D11VA VRAM -> OpenGL 3.3 texture binding (``WGL_NV_DX_interop2``)
  - Bounded RAM/VRAM byte budget with automatic LRU stream eviction
  - Thread-safe fallback to software plane extraction for CPU inspection & non-HW codecs
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

import cv2
import numpy as np

_DLL_NAME = 'cutcat_native_graph.dll'


class _GraphStats(ct.Structure):
    _fields_ = [
        ('open_streams', ct.c_int32),
        ('hw_enabled', ct.c_int32),
        ('interop_ready', ct.c_int32),
        ('evictions', ct.c_int32),
        ('frames_decoded', ct.c_int64),
        ('hw_frames_decoded', ct.c_int64),
        ('zerocopy_binds', ct.c_int64),
        ('cpu_fallbacks', ct.c_int64),
        ('active_bytes', ct.c_int64),
        ('peak_bytes', ct.c_int64),
        ('max_budget_bytes', ct.c_int64),
    ]


class _StreamInfo(ct.Structure):
    _fields_ = [
        ('stream_id', ct.c_int32),
        ('width', ct.c_int32),
        ('height', ct.c_int32),
        ('codec_id', ct.c_int32),
        ('hw_active', ct.c_int32),
        ('tb_num', ct.c_int32),
        ('tb_den', ct.c_int32),
        ('fps_num', ct.c_int32),
        ('fps_den', ct.c_int32),
        ('duration_ts', ct.c_int64),
        ('nb_frames', ct.c_int64),
    ]


class _DecodedFrame(ct.Structure):
    _fields_ = [
        ('owner', ct.c_void_p),
        ('planes', ct.c_void_p * 3),
        ('strides', ct.c_int32 * 3),
        ('width', ct.c_int32),
        ('height', ct.c_int32),
        ('pix_fmt', ct.c_int32),
        ('is_hardware', ct.c_int32),
        ('pts', ct.c_int64),
        ('best_ts', ct.c_int64),
    ]


def _dll_folder() -> Path | None:
    if sys.platform != 'win32' or ct.sizeof(ct.c_void_p) != 8:
        return None
    if os.environ.get('CUTCAT_DISABLE_NATIVE_GRAPH') == '1':
        return None
    if getattr(sys, 'frozen', False):
        cand = Path(sys._MEIPASS) / 'lumen' / 'native_graph'
        if (cand / _DLL_NAME).is_file():
            return cand
    dev = Path(__file__).resolve().parents[1] / 'build' / 'native_graph'
    if (dev / _DLL_NAME).is_file():
        return dev
    return None


@lru_cache(maxsize=1)
def _load_native_lib():
    folder = _dll_folder()
    if folder is None:
        return None
    dll_path = folder / _DLL_NAME
    receipt_path = folder / 'native_graph.json'
    if not dll_path.is_file() or not receipt_path.is_file():
        return None
    info = json.loads(receipt_path.read_text(encoding='ascii'))
    if info.get('abi') != 100:
        return None
    if hashlib.sha256(dll_path.read_bytes()).hexdigest() != info.get('dll'):
        return None

    import PySide6
    qt_root = Path(PySide6.__file__).resolve().parent
    deps = []
    with os.add_dll_directory(str(qt_root)):
        for dep in ('avutil-59.dll', 'avcodec-61.dll', 'avformat-61.dll'):
            deps.append(ct.CDLL(str(qt_root / dep)))
        lib = ct.CDLL(str(dll_path))
    lib._qt_deps = deps

    lib.cc_graph_abi_version.argtypes = []
    lib.cc_graph_abi_version.restype = ct.c_int32
    if lib.cc_graph_abi_version() != 100:
        return None

    lib.cc_graph_create.argtypes = [ct.c_int64, ct.c_int32]
    lib.cc_graph_create.restype = ct.c_void_p
    lib.cc_graph_destroy.argtypes = [ct.c_void_p]
    lib.cc_graph_destroy.restype = None
    lib.cc_graph_trim.argtypes = [ct.c_void_p, ct.c_int32]
    lib.cc_graph_trim.restype = None
    lib.cc_graph_stats.argtypes = [ct.c_void_p, ct.POINTER(_GraphStats)]
    lib.cc_graph_stats.restype = ct.c_int32
    lib.cc_graph_open_stream.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int32, ct.POINTER(_StreamInfo)]
    lib.cc_graph_open_stream.restype = ct.c_int32
    lib.cc_graph_close_stream.argtypes = [ct.c_void_p, ct.c_int32]
    lib.cc_graph_close_stream.restype = ct.c_int32
    lib.cc_graph_seek_seconds.argtypes = [ct.c_void_p, ct.c_int32, ct.c_double]
    lib.cc_graph_seek_seconds.restype = ct.c_int32
    lib.cc_graph_decode_next.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32, ct.POINTER(_DecodedFrame)]
    lib.cc_graph_decode_next.restype = ct.c_int32
    lib.cc_graph_release_frame.argtypes = [ct.c_void_p]
    lib.cc_graph_release_frame.restype = None
    lib.cc_graph_interop_init.argtypes = [ct.c_void_p]
    lib.cc_graph_interop_init.restype = ct.c_int32
    lib.cc_graph_bind_d3d11_to_gl.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32),
    ]
    lib.cc_graph_bind_d3d11_to_gl.restype = ct.c_int32
    lib.cc_graph_bind_d3d11_to_gl_slot.argtypes = [
        ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_int32),
    ]
    lib.cc_graph_bind_d3d11_to_gl_slot.restype = ct.c_int32
    lib.cc_graph_unbind_d3d11_gl.argtypes = [ct.c_void_p]
    lib.cc_graph_unbind_d3d11_gl.restype = None
    lib.cc_graph_unbind_d3d11_gl_slot.argtypes = [ct.c_void_p, ct.c_int32]
    lib.cc_graph_unbind_d3d11_gl_slot.restype = None
    return lib


def is_native_graph_available() -> bool:
    try:
        return _load_native_lib() is not None
    except Exception:
        return False


def _planes_to_rgb_u8(frame: _DecodedFrame) -> np.ndarray | None:
    w, h, pf = int(frame.width), int(frame.height), int(frame.pix_fmt)
    if w <= 0 or h <= 0 or not frame.planes[0]:
        return None
    if pf == 1:  # NV12
        y_stride = int(frame.strides[0])
        uv_stride = int(frame.strides[1])
        y_buf = (ct.c_uint8 * (y_stride * h)).from_address(frame.planes[0])
        uv_buf = (ct.c_uint8 * (uv_stride * (h // 2))).from_address(frame.planes[1])
        y = np.frombuffer(y_buf, dtype=np.uint8).reshape((h, y_stride))[:, :w]
        uv = np.frombuffer(uv_buf, dtype=np.uint8).reshape((h // 2, uv_stride))[:, :w]
        nv12 = np.vstack([y, uv])
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
    if pf == 0:  # YUV420P
        y_s, u_s, v_s = int(frame.strides[0]), int(frame.strides[1]), int(frame.strides[2])
        y = np.frombuffer((ct.c_uint8 * (y_s * h)).from_address(frame.planes[0]), dtype=np.uint8).reshape((h, y_s))[:, :w]
        u = np.frombuffer((ct.c_uint8 * (u_s * (h // 2))).from_address(frame.planes[1]), dtype=np.uint8).reshape((h // 2, u_s))[:, : w // 2]
        v = np.frombuffer((ct.c_uint8 * (v_s * (h // 2))).from_address(frame.planes[2]), dtype=np.uint8).reshape((h // 2, v_s))[:, : w // 2]
        i420 = np.vstack([y, np.hstack([u.reshape((h // 4, w)) if (h % 4 == 0 and w % 2 == 0) else np.zeros((0, w), np.uint8)])]) if False else None
        # Reliable universal conversion via resize U/V
        u_full = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
        v_full = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
        yuv = cv2.merge([y, u_full, v_full])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
    if pf == 2:  # P010LE (10-bit in high bits of uint16)
        y_s = int(frame.strides[0])
        uv_s = int(frame.strides[1])
        y16 = np.frombuffer((ct.c_uint8 * (y_s * h)).from_address(frame.planes[0]), dtype=np.uint8).reshape((h, y_s))[:, : w * 2].view(np.uint16)
        uv16 = np.frombuffer((ct.c_uint8 * (uv_s * (h // 2))).from_address(frame.planes[1]), dtype=np.uint8).reshape((h // 2, uv_s))[:, : w * 2].view(np.uint16)
        y8 = (y16 >> 8).astype(np.uint8)
        uv8 = (uv16 >> 8).astype(np.uint8)
        return cv2.cvtColor(np.vstack([y8, uv8]), cv2.COLOR_YUV2RGB_NV12)
    if pf in (3, 4):  # YUV420P10LE / YUV422P10LE
        y_s, u_s, v_s = int(frame.strides[0]), int(frame.strides[1]), int(frame.strides[2])
        ch_h = h if pf == 4 else h // 2
        ch_w = w // 2
        y16 = np.frombuffer((ct.c_uint8 * (y_s * h)).from_address(frame.planes[0]), dtype=np.uint8).reshape((h, y_s))[:, : w * 2].view(np.uint16)
        u16 = np.frombuffer((ct.c_uint8 * (u_s * ch_h)).from_address(frame.planes[1]), dtype=np.uint8).reshape((ch_h, u_s))[:, : ch_w * 2].view(np.uint16)
        v16 = np.frombuffer((ct.c_uint8 * (v_s * ch_h)).from_address(frame.planes[2]), dtype=np.uint8).reshape((ch_h, v_s))[:, : ch_w * 2].view(np.uint16)
        y8 = np.clip(y16 >> 2, 0, 255).astype(np.uint8)
        u8 = cv2.resize(np.clip(u16 >> 2, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        v8 = cv2.resize(np.clip(v16 >> 2, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(cv2.merge([y8, u8, v8]), cv2.COLOR_YUV2RGB)
    if pf in (7, 8):  # YUV422P / YUV444P 8-bit (broadcast MXF MPEG-2, ProRes 444, etc.)
        y_s, u_s, v_s = int(frame.strides[0]), int(frame.strides[1]), int(frame.strides[2])
        ch_w = w if pf == 8 else w // 2
        y = np.frombuffer((ct.c_uint8 * (y_s * h)).from_address(frame.planes[0]), dtype=np.uint8).reshape((h, y_s))[:, :w]
        u = np.frombuffer((ct.c_uint8 * (u_s * h)).from_address(frame.planes[1]), dtype=np.uint8).reshape((h, u_s))[:, :ch_w]
        v = np.frombuffer((ct.c_uint8 * (v_s * h)).from_address(frame.planes[2]), dtype=np.uint8).reshape((h, v_s))[:, :ch_w]
        if ch_w != w:
            u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR)
            v = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(cv2.merge([y, u, v]), cv2.COLOR_YUV2RGB)
    return None


@dataclass(frozen=True)
class NativeStreamHandle:
    stream_id: int
    width: int
    height: int
    hw_active: bool
    fps: float
    nb_frames: int


class ResidentNativeMediaGraph:
    """Thread-safe resident C media graph managing hardware decoders & zero-copy GL bindings."""

    def __init__(self, *, max_budget_mb: int = 256, enable_hw: bool = True):
        self._lock = threading.RLock()
        self._lib = _load_native_lib()
        self._pool = None
        if self._lib is not None:
            self._pool = self._lib.cc_graph_create(int(max_budget_mb) * 1024 * 1024, 1 if enable_hw else 0)

    @property
    def is_ready(self) -> bool:
        return self._lib is not None and self._pool is not None

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._pool is not None:
                self._lib.cc_graph_destroy(self._pool)
                self._pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def trim(self, *, keep_max_streams: int = 4) -> None:
        with self._lock:
            if self.is_ready:
                self._lib.cc_graph_trim(self._pool, int(keep_max_streams))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_ready:
                return {'available': False, 'hw_enabled': False, 'interop_ready': False}
            st = _GraphStats()
            self._lib.cc_graph_stats(self._pool, ct.byref(st))
            return {
                'available': True,
                'open_streams': int(st.open_streams),
                'hw_enabled': bool(st.hw_enabled),
                'interop_ready': bool(st.interop_ready),
                'evictions': int(st.evictions),
                'frames_decoded': int(st.frames_decoded),
                'hw_frames_decoded': int(st.hw_frames_decoded),
                'zerocopy_binds': int(st.zerocopy_binds),
                'cpu_fallbacks': int(st.cpu_fallbacks),
                'active_mb': round(st.active_bytes / (1024.0 * 1024.0), 2),
                'peak_mb': round(st.peak_bytes / (1024.0 * 1024.0), 2),
                'budget_mb': round(st.max_budget_bytes / (1024.0 * 1024.0), 2),
            }

    def open_stream(self, media_path: Path | str, *, prefer_hw: bool = True) -> NativeStreamHandle | None:
        with self._lock:
            if not self.is_ready:
                return None
            info = _StreamInfo()
            rc = self._lib.cc_graph_open_stream(
                self._pool, str(media_path).encode('utf-8'), 1 if prefer_hw else 0, ct.byref(info),
            )
            if rc != 0:
                return None
            fps = (float(info.fps_num) / float(info.fps_den)) if info.fps_den > 0 else 0.0
            return NativeStreamHandle(
                stream_id=int(info.stream_id),
                width=int(info.width),
                height=int(info.height),
                hw_active=bool(info.hw_active),
                fps=fps,
                nb_frames=int(info.nb_frames),
            )

    def seek_seconds(self, stream_id: int, seconds: float) -> bool:
        with self._lock:
            if not self.is_ready:
                return False
            return self._lib.cc_graph_seek_seconds(self._pool, int(stream_id), float(seconds)) == 0

    def decode_rgb_frame(self, stream_id: int) -> np.ndarray | None:
        """Decode next frame into an RGB uint8 array (bounded SW ring-buffer if HW decoded)."""
        with self._lock:
            if not self.is_ready:
                return None
            fr = _DecodedFrame()
            rc = self._lib.cc_graph_decode_next(self._pool, int(stream_id), 0, ct.byref(fr))
            if rc != 0 or not fr.owner:
                return None
            try:
                return _planes_to_rgb_u8(fr)
            finally:
                self._lib.cc_graph_release_frame(fr.owner)

    def decode_and_bind_gl_texture(
        self, stream_id: int, gl_tex_id: int, *, slot_idx: int = 0,
    ) -> tuple[bool, int, int, Any]:
        """Decode a D3D11VA hardware frame and bind it ZERO-COPY onto ``gl_tex_id`` in ``slot_idx`` (0..7).

        Caller must have an active OpenGL 3.3 context and MUST call
        ``release_gl_bound_frame(frame_owner_ptr, slot_idx=slot_idx)`` after GL shader draw!
        """
        with self._lock:
            if not self.is_ready:
                return False, 0, 0, None
            fr = _DecodedFrame()
            rc = self._lib.cc_graph_decode_next(self._pool, int(stream_id), 1, ct.byref(fr))
            if rc != 0 or not fr.owner:
                return False, 0, 0, None
            if not fr.is_hardware:
                self._lib.cc_graph_release_frame(fr.owner)
                return False, 0, 0, None
            ow, oh = ct.c_int32(0), ct.c_int32(0)
            brc = self._lib.cc_graph_bind_d3d11_to_gl_slot(
                self._pool, int(slot_idx), fr.owner, ct.c_uint32(int(gl_tex_id)), ct.byref(ow), ct.byref(oh),
            )
            if brc != 0:
                self._lib.cc_graph_release_frame(fr.owner)
                return False, 0, 0, None
            return True, int(ow.value), int(oh.value), fr.owner

    def release_gl_bound_frame(self, frame_owner_ptr, *, slot_idx: int = 0) -> None:
        with self._lock:
            if self.is_ready:
                self._lib.cc_graph_unbind_d3d11_gl_slot(self._pool, int(slot_idx))
                if frame_owner_ptr:
                    self._lib.cc_graph_release_frame(frame_owner_ptr)


_GLOBAL_GRAPH: ResidentNativeMediaGraph | None = None
_GLOBAL_GRAPH_LOCK = threading.Lock()


def get_global_native_graph() -> ResidentNativeMediaGraph:
    global _GLOBAL_GRAPH
    with _GLOBAL_GRAPH_LOCK:
        if _GLOBAL_GRAPH is None:
            _GLOBAL_GRAPH = ResidentNativeMediaGraph(max_budget_mb=256, enable_hw=True)
        return _GLOBAL_GRAPH


def trim_global_native_graph(*, aggressive: bool = False) -> None:
    with _GLOBAL_GRAPH_LOCK:
        if _GLOBAL_GRAPH is not None and _GLOBAL_GRAPH.is_ready:
            _GLOBAL_GRAPH.trim(keep_max_streams=0 if aggressive else 4)


def native_graph_status() -> dict[str, Any]:
    if not is_native_graph_available():
        return {'available': False, 'hw_enabled': False, 'interop_ready': False}
    return get_global_native_graph().stats()
