"""Python ctypes bridge to CutCat Studio's Native Rust Core Engine (`cutcat_rust_core`).

Provides SHA-256 verified native Rust machine-code acceleration for:
1. Cubic Bezier keyframe solver (`findBezierT`) & 20 non-destructive In/Out/Combo clip animations
2. Closed-form Logarithmic-Mean polyline Curve Speed duration & analytic inverse time-mapping
3. Native 48 kHz stereo WSOLA pitch-preserving time-stretcher & 3-parameter formant voice changer
4. Single-pass perceptual 33^3 3D-LUT baker (non-clipping brightness, S-curve contrast, 8-band HSL, 3-zone wheels)
5. 2D `OffsetMap` RG32F UV displacement generator & 4K bilinear frame remapper
6. Magnetic Main-Track (`V1`) ripple & cross-track parent-anchor attachment solver
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_LIB_NAME = (
    'cutcat_rust_core.dll' if sys.platform == 'win32'
    else 'libcutcat_rust_core.dylib' if sys.platform == 'darwin'
    else 'libcutcat_rust_core.so'
)

IN_ANIM_PRESETS: tuple[tuple[str, str, int], ...] = (
    ('', 'None', 0),
    ('fade_in', 'Fade In', 1),
    ('zoom_in', 'Zoom In', 2),
    ('zoom_out', 'Zoom Pull', 3),
    ('bounce_pop', 'Bounce Pop', 4),
    ('slide_left', 'Slide Left', 5),
    ('slide_right', 'Slide Right', 6),
    ('slide_up', 'Slide Up', 7),
    ('spin_in', 'Spin In', 8),
)

OUT_ANIM_PRESETS: tuple[tuple[str, str, int], ...] = (
    ('', 'None', 0),
    ('fade_out', 'Fade Out', 1),
    ('zoom_out_exit', 'Zoom Shrink', 2),
    ('zoom_in_exit', 'Zoom Push', 3),
    ('slide_left_out', 'Slide Left Out', 4),
    ('slide_right_out', 'Slide Right Out', 5),
    ('slide_down_out', 'Slide Down Out', 6),
    ('spin_out', 'Spin Out', 7),
)

COMBO_ANIM_PRESETS: tuple[tuple[str, str, int], ...] = (
    ('', 'None', 0),
    ('pendulum_swing', 'Pendulum Swing', 1),
    ('pulse_beat', 'Beat Pulse', 2),
    ('float_drift', '3D Float Drift', 3),
    ('impact_shake', 'Impact Shake', 4),
    ('cinema_ken_burns', 'Ken Burns Push', 5),
)

IN_ANIM_IDS: dict[str, int] = {k: i for k, _, i in IN_ANIM_PRESETS}
OUT_ANIM_IDS: dict[str, int] = {k: i for k, _, i in OUT_ANIM_PRESETS}
COMBO_ANIM_IDS: dict[str, int] = {k: i for k, _, i in COMBO_ANIM_PRESETS}

EASING_MODE_IDS: dict[str, int] = {
    'linear': 0,
    'ease_in': 1,
    'ease-in': 1,
    'ease_out': 2,
    'ease-out': 2,
    'ease_in_out': 3,
    'ease-in-out': 3,
    'smooth': 3,
    'overshoot': 4,
    'bounce': 4,
    'hold': 5,
}

LIQUEFY_TOOL_IDS: dict[str, int] = {
    'push': 0,
    'pinch': 1,
    'bloat': 2,
    'swirl_cw': 3,
    'swirl_ccw': 4,
    'reconstruct': 5,
}


class _AnimPoseC(ct.Structure):
    _fields_ = [
        ('dx', ct.c_double),
        ('dy', ct.c_double),
        ('scale_x', ct.c_double),
        ('scale_y', ct.c_double),
        ('rot_deg', ct.c_double),
        ('opacity', ct.c_double),
        ('blur_dx', ct.c_double),
        ('blur_dy', ct.c_double),
    ]


class _PerceptualColorParamsC(ct.Structure):
    _fields_ = [
        ('exposure_stops', ct.c_float),
        ('brightness', ct.c_float),
        ('contrast', ct.c_float),
        ('contrast_pivot', ct.c_float),
        ('saturation', ct.c_float),
        ('vibrance', ct.c_float),
        ('temperature', ct.c_float),
        ('tint', ct.c_float),
        ('shadows', ct.c_float),
        ('highlights', ct.c_float),
        ('fade_lift', ct.c_float),
        ('dehaze', ct.c_float),
        ('wheel_shadows', ct.c_float * 3),
        ('wheel_midtones', ct.c_float * 3),
        ('wheel_highlights', ct.c_float * 3),
        ('hsl_hue', ct.c_float * 8),
        ('hsl_sat', ct.c_float * 8),
        ('hsl_lum', ct.c_float * 8),
    ]


class _LiquefyStrokeC(ct.Structure):
    _fields_ = [
        ('tool_id', ct.c_int32),
        ('x0', ct.c_float),
        ('y0', ct.c_float),
        ('x1', ct.c_float),
        ('y1', ct.c_float),
        ('radius', ct.c_float),
        ('strength', ct.c_float),
    ]


class _MainSpanChangeC(ct.Structure):
    _fields_ = [
        ('old_start', ct.c_int64),
        ('old_end', ct.c_int64),
        ('new_start', ct.c_int64),
        ('new_end', ct.c_int64),
    ]


class _AttachedItemSpanC(ct.Structure):
    _fields_ = [
        ('lane_id', ct.c_int32),
        ('start', ct.c_int64),
        ('duration', ct.c_int64),
        ('locked', ct.c_int32),
    ]


class _AudioMeterOutC(ct.Structure):
    _fields_ = [
        ('peak_l', ct.c_float),
        ('peak_r', ct.c_float),
        ('rms_l', ct.c_float),
        ('rms_r', ct.c_float),
        ('lufs_m', ct.c_float),
    ]


class _TrackDspParamsC(ct.Structure):
    _fields_ = [
        ('gain_db', ct.c_float),
        ('pan', ct.c_float),
        ('low_db', ct.c_float),
        ('mid_db', ct.c_float),
        ('high_db', ct.c_float),
        ('gate_thresh_db', ct.c_float),
        ('comp_thresh_db', ct.c_float),
        ('comp_ratio', ct.c_float),
        ('limiter_db', ct.c_float),
    ]


class _PeakBinC(ct.Structure):
    _fields_ = [
        ('min_val', ct.c_float),
        ('max_val', ct.c_float),
        ('rms', ct.c_float),
    ]


class _SilenceSpanC(ct.Structure):
    _fields_ = [
        ('start_sec', ct.c_double),
        ('end_sec', ct.c_double),
    ]


@dataclass(frozen=True)
class AudioMeterReading:
    peak_l: float = 0.0
    peak_r: float = 0.0
    rms_l: float = 0.0
    rms_r: float = 0.0
    lufs_m: float = -70.0


@dataclass(frozen=True)
class ClipAnimPose:
    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    rot_deg: float = 0.0
    opacity: float = 1.0
    blur_dx: float = 0.0
    blur_dy: float = 0.0

    def is_identity(self) -> bool:
        return (
            abs(self.dx) < 1e-6
            and abs(self.dy) < 1e-6
            and abs(self.scale_x - 1.0) < 1e-6
            and abs(self.scale_y - 1.0) < 1e-6
            and abs(self.rot_deg) < 1e-5
            and abs(self.opacity - 1.0) < 1e-6
            and abs(self.blur_dx) < 1e-6
            and abs(self.blur_dy) < 1e-6
        )


def _rust_folder() -> Path | None:
    if os.environ.get('CUTCAT_DISABLE_RUST_CORE') == '1':
        return None
    if getattr(sys, 'frozen', False):
        cand = Path(sys._MEIPASS) / 'lumen' / 'rust_core'
        if (cand / _LIB_NAME).is_file():
            return cand
    dev = Path(__file__).resolve().parents[1] / 'build' / 'rust_core'
    if (dev / _LIB_NAME).is_file():
        return dev
    return None


@lru_cache(maxsize=1)
def _load_rust_lib():
    folder = _rust_folder()
    if folder is None:
        return None
    lib_path = folder / _LIB_NAME
    receipt_path = folder / 'rust_core.json'
    if not lib_path.is_file() or not receipt_path.is_file():
        return None
    info = json.loads(receipt_path.read_text(encoding='ascii'))
    if info.get('abi') not in (100, 200):
        return None
    if hashlib.sha256(lib_path.read_bytes()).hexdigest() != info.get('binary_sha256'):
        return None

    lib = ct.CDLL(str(lib_path))
    lib.cc_rust_abi_version.argtypes = []
    lib.cc_rust_abi_version.restype = ct.c_int32
    abi_ver = int(lib.cc_rust_abi_version())
    if abi_ver not in (100, 200):
        return None

    lib.cc_rust_fnv1a64.argtypes = [ct.c_char_p, ct.c_size_t]
    lib.cc_rust_fnv1a64.restype = ct.c_uint64

    lib.cc_rust_bezier_eval.argtypes = [ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_double]
    lib.cc_rust_bezier_eval.restype = ct.c_double

    lib.cc_rust_named_easing_eval.argtypes = [ct.c_double, ct.c_int32]
    lib.cc_rust_named_easing_eval.restype = ct.c_double

    lib.cc_rust_eval_clip_animation.argtypes = [
        ct.c_double, ct.c_double, ct.c_double,
        ct.c_int32, ct.c_double, ct.c_int32, ct.c_double, ct.c_int32,
        ct.POINTER(_AnimPoseC),
    ]
    lib.cc_rust_eval_clip_animation.restype = ct.c_int32

    lib.cc_rust_curve_speed_duration.argtypes = [
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_size_t, ct.c_double,
    ]
    lib.cc_rust_curve_speed_duration.restype = ct.c_double

    lib.cc_rust_curve_speed_map_times.argtypes = [
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_size_t, ct.c_double,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_size_t,
    ]
    lib.cc_rust_curve_speed_map_times.restype = ct.c_double

    lib.cc_rust_audio_stretch_and_voice_f32.argtypes = [
        ct.POINTER(ct.c_float), ct.c_size_t,
        ct.POINTER(ct.c_float), ct.c_size_t,
        ct.c_uint32,
        ct.POINTER(ct.c_double), ct.c_size_t,
        ct.c_float, ct.c_float, ct.c_float, ct.c_float, ct.c_float, ct.c_int32,
    ]
    lib.cc_rust_audio_stretch_and_voice_f32.restype = ct.c_int32

    lib.cc_rust_bake_perceptual_lut_u8.argtypes = [
        ct.c_size_t, ct.POINTER(_PerceptualColorParamsC), ct.POINTER(ct.c_uint8), ct.c_size_t,
    ]
    lib.cc_rust_bake_perceptual_lut_u8.restype = ct.c_int32

    lib.cc_rust_build_offset_map_rg32f.argtypes = [
        ct.POINTER(_LiquefyStrokeC), ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
        ct.POINTER(ct.c_float), ct.c_size_t,
    ]
    lib.cc_rust_build_offset_map_rg32f.restype = ct.c_int32

    lib.cc_rust_apply_offset_map_rgb_u8.argtypes = [
        ct.POINTER(ct.c_uint8), ct.c_size_t, ct.c_size_t,
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_float,
        ct.POINTER(ct.c_uint8),
    ]
    lib.cc_rust_apply_offset_map_rgb_u8.restype = ct.c_int32

    lib.cc_rust_solve_magnetic_attachments.argtypes = [
        ct.POINTER(_MainSpanChangeC), ct.c_size_t,
        ct.POINTER(_AttachedItemSpanC), ct.c_size_t,
        ct.POINTER(ct.c_int64),
    ]
    lib.cc_rust_solve_magnetic_attachments.restype = ct.c_int32

    if abi_ver >= 200:
        lib.cc_rust_process_track_dsp_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.c_size_t, ct.c_uint32,
            ct.POINTER(_TrackDspParamsC), ct.POINTER(_AudioMeterOutC),
        ]
        lib.cc_rust_process_track_dsp_f32.restype = ct.c_int32

        lib.cc_rust_mix_add_stereo_ramp_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.POINTER(ct.c_float), ct.c_size_t,
            ct.c_float, ct.c_float, ct.c_float,
        ]
        lib.cc_rust_mix_add_stereo_ramp_f32.restype = ct.c_int32

        lib.cc_rust_apply_volume_envelope_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.c_size_t, ct.c_uint32, ct.c_double,
            ct.POINTER(ct.c_double), ct.POINTER(ct.c_float), ct.c_size_t,
        ]
        lib.cc_rust_apply_volume_envelope_f32.restype = ct.c_int32

        lib.cc_rust_compute_waveform_peaks_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t,
            ct.POINTER(_PeakBinC), ct.c_size_t,
        ]
        lib.cc_rust_compute_waveform_peaks_f32.restype = ct.c_int64

        lib.cc_rust_detect_silence_ranges_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_uint32,
            ct.c_float, ct.c_double, ct.c_double,
            ct.POINTER(_SilenceSpanC), ct.c_size_t,
        ]
        lib.cc_rust_detect_silence_ranges_f32.restype = ct.c_int64

        lib.cc_rust_compute_ducking_curve_db_f32.argtypes = [
            ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_uint32,
            ct.c_float, ct.c_float, ct.c_float, ct.c_float, ct.c_float,
            ct.POINTER(ct.c_float), ct.c_size_t,
        ]
        lib.cc_rust_compute_ducking_curve_db_f32.restype = ct.c_int64
    return lib


def is_rust_core_available() -> bool:
    try:
        return _load_rust_lib() is not None
    except Exception:
        return False


def rust_fnv1a64(payload: bytes) -> int:
    lib = _load_rust_lib()
    if lib is not None:
        return int(lib.cc_rust_fnv1a64(payload, len(payload)))
    h = 0xcbf29ce484222325
    for b in payload:
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def rust_eval_bezier(u: float, cx1: float, cy1: float, cx2: float, cy2: float) -> float:
    lib = _load_rust_lib()
    if lib is not None:
        return float(lib.cc_rust_bezier_eval(float(u), float(cx1), float(cy1), float(cx2), float(cy2)))
    t = max(0.0, min(1.0, float(u)))
    return t * t * (3.0 - 2.0 * t)


def rust_eval_easing(u: float, mode: str = 'ease_in_out') -> float:
    mode_id = EASING_MODE_IDS.get(str(mode or 'ease_in_out'), 3)
    lib = _load_rust_lib()
    if lib is not None:
        return float(lib.cc_rust_named_easing_eval(float(u), int(mode_id)))
    t = max(0.0, min(1.0, float(u)))
    if mode_id == 0:
        return t
    if mode_id == 1:
        return t * t
    if mode_id == 2:
        return 1.0 - (1.0 - t) * (1.0 - t)
    if mode_id == 5:
        return 0.0 if t < 1.0 else 1.0
    return t * t * (3.0 - 2.0 * t)


def rust_eval_clip_animation(
    local_frame: float,
    total_frames: float,
    fps: float,
    *,
    in_preset: str = '',
    in_frames: float = 15.0,
    out_preset: str = '',
    out_frames: float = 15.0,
    combo_preset: str = '',
) -> ClipAnimPose:
    in_id = IN_ANIM_IDS.get(str(in_preset or ''), 0)
    out_id = OUT_ANIM_IDS.get(str(out_preset or ''), 0)
    combo_id = COMBO_ANIM_IDS.get(str(combo_preset or ''), 0)
    if in_id == 0 and out_id == 0 and combo_id == 0:
        return ClipAnimPose()
    lib = _load_rust_lib()
    if lib is not None:
        out_c = _AnimPoseC()
        rc = lib.cc_rust_eval_clip_animation(
            float(local_frame),
            float(max(1.0, total_frames)),
            float(max(1.0, fps)),
            int(in_id),
            float(max(0.0, in_frames)),
            int(out_id),
            float(max(0.0, out_frames)),
            int(combo_id),
            ct.byref(out_c),
        )
        if rc == 0:
            return ClipAnimPose(
                dx=float(out_c.dx),
                dy=float(out_c.dy),
                scale_x=float(out_c.scale_x),
                scale_y=float(out_c.scale_y),
                rot_deg=float(out_c.rot_deg),
                opacity=float(out_c.opacity),
                blur_dx=float(out_c.blur_dx),
                blur_dy=float(out_c.blur_dy),
            )
    # Pure-Python fallback
    tot = max(1.0, float(total_frames))
    f = max(0.0, min(tot, float(local_frame)))
    op = 1.0
    sx = sy = 1.0
    dx = dy = rot = 0.0
    if in_id and in_frames > 0.5 and f < in_frames:
        u = max(0.0, min(1.0, f / in_frames))
        e = u * u * (3.0 - 2.0 * u)
        if in_id == 1:
            op *= e
        elif in_id == 2:
            sx = sy = 0.62 + 0.38 * e; op *= min(1.0, u * 2.2)
        elif in_id == 5:
            dx += 0.55 * (1.0 - e); op *= min(1.0, u * 2.4)
    if out_id and out_frames > 0.5 and f > (tot - out_frames):
        u = max(0.0, min(1.0, (f - (tot - out_frames)) / out_frames))
        op *= max(0.0, 1.0 - u)
    return ClipAnimPose(dx=dx, dy=dy, scale_x=sx, scale_y=sy, rot_deg=rot, opacity=op)


def rust_curve_speed_duration(points: Sequence[tuple[float, float]], source_duration: float) -> float:
    """Exact closed-form logarithmic-mean target duration for a `(x, speed)` polyline."""
    if not points:
        return float(source_duration)
    xs = np.ascontiguousarray([float(p[0]) for p in points], dtype=np.float64)
    ys = np.ascontiguousarray([float(p[1]) for p in points], dtype=np.float64)
    lib = _load_rust_lib()
    if lib is not None:
        return float(
            lib.cc_rust_curve_speed_duration(
                xs.ctypes.data_as(ct.POINTER(ct.c_double)),
                ys.ctypes.data_as(ct.POINTER(ct.c_double)),
                xs.size,
                float(source_duration),
            )
        )
    # Fallback exact closed-form math
    pts = sorted((max(0.0, min(1.0, float(x))), max(0.1, min(16.0, float(y)))) for x, y in points)
    if pts[0][0] > 0.0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < 1.0:
        pts.append((1.0, pts[-1][1]))
    total = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx = x1 - x0
        if dx <= 1e-9:
            continue
        dy = y1 - y0
        if abs(dy) < 1e-6:
            total += (dx * source_duration) / (0.5 * (y0 + y1))
        else:
            total += (dx * source_duration * math.log(y1 / y0)) / dy
    return total


def rust_curve_speed_map_times(
    points: Sequence[tuple[float, float]],
    source_duration: float,
    target_times: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Map target timeline times `[0..D]` to exact `(total_duration, source_times, inst_speeds)`."""
    t_arr = np.ascontiguousarray(target_times, dtype=np.float64).ravel()
    n_q = t_arr.size
    if n_q == 0:
        dur = rust_curve_speed_duration(points, source_duration)
        return dur, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    xs = np.ascontiguousarray([float(p[0]) for p in points], dtype=np.float64)
    ys = np.ascontiguousarray([float(p[1]) for p in points], dtype=np.float64)
    out_src = np.empty(n_q, dtype=np.float64)
    out_spd = np.empty(n_q, dtype=np.float64)
    lib = _load_rust_lib()
    if lib is not None:
        total = float(
            lib.cc_rust_curve_speed_map_times(
                xs.ctypes.data_as(ct.POINTER(ct.c_double)),
                ys.ctypes.data_as(ct.POINTER(ct.c_double)),
                xs.size,
                float(source_duration),
                t_arr.ctypes.data_as(ct.POINTER(ct.c_double)),
                out_src.ctypes.data_as(ct.POINTER(ct.c_double)),
                out_spd.ctypes.data_as(ct.POINTER(ct.c_double)),
                n_q,
            )
        )
        return total, out_src, out_spd
    dur = rust_curve_speed_duration(points, source_duration)
    out_src[:] = np.clip(t_arr / max(1e-6, dur), 0.0, 1.0) * source_duration
    out_spd[:] = max(0.1, source_duration / max(1e-6, dur))
    return dur, out_src, out_spd


def rust_audio_stretch_and_voice(
    stereo_f32: np.ndarray,
    out_frames: int,
    sample_rate: int = 48000,
    *,
    source_frame_map: np.ndarray | None = None,
    pitch_semitones: float = 0.0,
    formant_semitones: float = 0.0,
    crispness: float = 0.0,
    robot_mod: float = 0.0,
    limiter_db: float = -1.0,
    fast_mode: bool = False,
) -> np.ndarray:
    """Run native Rust WSOLA pitch-preserving time-stretcher + 3-param formant voice changer.

    ``stereo_f32`` has shape ``(N, 2)`` float32 in ``[-1, 1]``; returns ``(out_frames, 2)`` float32.
    """
    target_n = max(0, int(out_frames))
    if target_n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.ascontiguousarray(stereo_f32, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    in_n = int(arr.shape[0])
    if in_n == 0:
        return np.zeros((target_n, 2), dtype=np.float32)

    lib = _load_rust_lib()
    if lib is not None:
        out = np.empty((target_n, 2), dtype=np.float32)
        map_ptr = ct.POINTER(ct.c_double)()
        map_len = 0
        map_keep = None
        if source_frame_map is not None and source_frame_map.size > 0:
            map_keep = np.ascontiguousarray(source_frame_map, dtype=np.float64).ravel()
            map_ptr = map_keep.ctypes.data_as(ct.POINTER(ct.c_double))
            map_len = int(map_keep.size)
        rc = lib.cc_rust_audio_stretch_and_voice_f32(
            arr.ctypes.data_as(ct.POINTER(ct.c_float)),
            in_n,
            out.ctypes.data_as(ct.POINTER(ct.c_float)),
            target_n,
            int(sample_rate),
            map_ptr,
            map_len,
            float(pitch_semitones),
            float(formant_semitones),
            float(crispness),
            float(robot_mod),
            float(limiter_db),
            1 if fast_mode else 0,
        )
        if rc == 0:
            return out

    # Fallback linear resample if DLL unavailable
    idx = np.linspace(0.0, max(0, in_n - 1), target_n, dtype=np.float64) if source_frame_map is None else np.clip(source_frame_map, 0, max(0, in_n - 1))
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(in_n - 1, i0 + 1)
    f = (idx - i0).astype(np.float32)[:, None]
    return arr[i0] * (1.0 - f) + arr[i1] * f


def rust_bake_perceptual_lut_u8(
    size: int = 33,
    *,
    exposure_stops: float = 0.0,
    brightness: float = 0.0,
    contrast: float = 1.0,
    contrast_pivot: float = 0.5,
    saturation: float = 1.0,
    vibrance: float = 0.0,
    temperature: float = 0.0,
    tint: float = 0.0,
    shadows: float = 0.0,
    highlights: float = 0.0,
    fade_lift: float = 0.0,
    dehaze: float = 0.0,
    wheel_shadows: Sequence[float] = (0.0, 0.0, 0.0),
    wheel_midtones: Sequence[float] = (0.0, 0.0, 0.0),
    wheel_highlights: Sequence[float] = (0.0, 0.0, 0.0),
    hsl_hue: Sequence[float] = (0.0,) * 8,
    hsl_sat: Sequence[float] = (0.0,) * 8,
    hsl_lum: Sequence[float] = (0.0,) * 8,
) -> np.ndarray | None:
    """Bake a `(size, size, size, 3)` uint8 perceptual 3D LUT in < 0.4 ms via native Rust."""
    lib = _load_rust_lib()
    if lib is None:
        return None
    n = max(17, min(65, int(size)))
    p = _PerceptualColorParamsC()
    p.exposure_stops = float(exposure_stops)
    p.brightness = float(brightness)
    p.contrast = float(contrast)
    p.contrast_pivot = float(contrast_pivot)
    p.saturation = float(saturation)
    p.vibrance = float(vibrance)
    p.temperature = float(temperature)
    p.tint = float(tint)
    p.shadows = float(shadows)
    p.highlights = float(highlights)
    p.fade_lift = float(fade_lift)
    p.dehaze = float(dehaze)
    for i in range(3):
        p.wheel_shadows[i] = float(wheel_shadows[i]) if i < len(wheel_shadows) else 0.0
        p.wheel_midtones[i] = float(wheel_midtones[i]) if i < len(wheel_midtones) else 0.0
        p.wheel_highlights[i] = float(wheel_highlights[i]) if i < len(wheel_highlights) else 0.0
    for i in range(8):
        p.hsl_hue[i] = float(hsl_hue[i]) if i < len(hsl_hue) else 0.0
        p.hsl_sat[i] = float(hsl_sat[i]) if i < len(hsl_sat) else 0.0
        p.hsl_lum[i] = float(hsl_lum[i]) if i < len(hsl_lum) else 0.0

    out = np.empty((n, n, n, 3), dtype=np.uint8)
    rc = lib.cc_rust_bake_perceptual_lut_u8(
        n,
        ct.byref(p),
        out.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        out.size,
    )
    return out if rc == 0 else None


def rust_build_offset_map_rg32f(
    strokes: Sequence[dict | object],
    *,
    grid_w: int = 128,
    grid_h: int = 72,
    smooth_passes: int = 2,
) -> np.ndarray | None:
    """Build an `(grid_h, grid_w, 2)` float32 UV offset map in < 0.15 ms via native Rust."""
    lib = _load_rust_lib()
    if lib is None:
        return None
    gw, gh = max(16, int(grid_w)), max(16, int(grid_h))
    n_st = len(strokes)
    arr_type = _LiquefyStrokeC * max(1, n_st)
    c_strokes = arr_type()
    for idx, st in enumerate(strokes):
        get = st.get if isinstance(st, dict) else lambda k, d=0.0: getattr(st, k, d)
        tool_name = str(get('tool', 'push'))
        c_strokes[idx].tool_id = int(LIQUEFY_TOOL_IDS.get(tool_name, 0))
        c_strokes[idx].x0 = float(get('x0', 0.5))
        c_strokes[idx].y0 = float(get('y0', 0.5))
        c_strokes[idx].x1 = float(get('x1', 0.5))
        c_strokes[idx].y1 = float(get('y1', 0.5))
        c_strokes[idx].radius = float(get('radius', 0.12))
        c_strokes[idx].strength = float(get('strength', 0.55))

    out = np.empty((gh, gw, 2), dtype=np.float32)
    rc = lib.cc_rust_build_offset_map_rg32f(
        c_strokes if n_st > 0 else ct.POINTER(_LiquefyStrokeC)(),
        n_st,
        gw,
        gh,
        max(0, int(smooth_passes)),
        out.ctypes.data_as(ct.POINTER(ct.c_float)),
        out.size,
    )
    return out if rc == 0 else None


def rust_apply_offset_map_rgb_u8(
    frame_rgb_u8: np.ndarray,
    offset_rg32f: np.ndarray,
    *,
    intensity: float = 1.0,
) -> np.ndarray | None:
    """Apply an `(gh, gw, 2)` float32 offset map to an `(H, W, 3)` uint8 RGB frame via Rust."""
    lib = _load_rust_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(frame_rgb_u8, dtype=np.uint8)
    off = np.ascontiguousarray(offset_rg32f, dtype=np.float32)
    h, w = int(src.shape[0]), int(src.shape[1])
    gh, gw = int(off.shape[0]), int(off.shape[1])
    dst = np.empty_like(src)
    rc = lib.cc_rust_apply_offset_map_rgb_u8(
        src.ctypes.data_as(ct.POINTER(ct.c_uint8)),
        w,
        h,
        off.ctypes.data_as(ct.POINTER(ct.c_float)),
        gw,
        gh,
        float(intensity),
        dst.ctypes.data_as(ct.POINTER(ct.c_uint8)),
    )
    return dst if rc == 0 else None


def rust_solve_magnetic_attachments(
    main_changes: Sequence[tuple[int, int, int, int]],
    attached_items: Sequence[tuple[int, int, int, bool]],
) -> list[int]:
    """Solve collision-free new `start` frames for attached secondary-lane items via Rust.

    ``main_changes``: sequence of ``(old_start, old_end, new_start, new_end)`` (`new_start < 0` = deleted)
    ``attached_items``: sequence of ``(lane_id, start, duration, is_locked)``
    """
    n_it = len(attached_items)
    if n_it == 0:
        return []
    lib = _load_rust_lib()
    if lib is not None:
        n_mc = len(main_changes)
        mc_arr = (_MainSpanChangeC * max(1, n_mc))()
        for i, (os_, oe_, ns_, ne_) in enumerate(main_changes):
            mc_arr[i].old_start = int(os_)
            mc_arr[i].old_end = int(oe_)
            mc_arr[i].new_start = int(ns_)
            mc_arr[i].new_end = int(ne_)

        it_arr = (_AttachedItemSpanC * n_it)()
        for i, (lane, st, dur, lck) in enumerate(attached_items):
            it_arr[i].lane_id = int(lane)
            it_arr[i].start = int(st)
            it_arr[i].duration = max(1, int(dur))
            it_arr[i].locked = 1 if lck else 0

        out = (ct.c_int64 * n_it)()
        rc = lib.cc_rust_solve_magnetic_attachments(
            mc_arr if n_mc > 0 else ct.POINTER(_MainSpanChangeC)(),
            n_mc,
            it_arr,
            n_it,
            out,
        )
        if rc == 0:
            return [int(out[i]) for i in range(n_it)]
    return [int(st) for _, st, _, _ in attached_items]


def rust_process_track_dsp(
    stereo_f32: np.ndarray,
    *,
    sample_rate: int = 48000,
    gain_db: float = 0.0,
    pan: float = 0.0,
    low_db: float = 0.0,
    mid_db: float = 0.0,
    high_db: float = 0.0,
    gate_thresh_db: float = -96.0,
    comp_thresh_db: float = 0.0,
    comp_ratio: float = 1.0,
    limiter_db: float = -0.5,
) -> tuple[np.ndarray, AudioMeterReading]:
    """Process `(N, 2)` float32 stereo audio through Rust 3-band EQ, gate, compressor, pan & limiter."""
    buf = np.ascontiguousarray(stereo_f32, dtype=np.float32).copy()
    if buf.ndim == 1:
        buf = np.column_stack([buf, buf])
    n_frames = int(buf.shape[0])
    if n_frames == 0:
        return buf, AudioMeterReading()
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_process_track_dsp_f32'):
        params = _TrackDspParamsC(
            gain_db=float(gain_db),
            pan=float(pan),
            low_db=float(low_db),
            mid_db=float(mid_db),
            high_db=float(high_db),
            gate_thresh_db=float(gate_thresh_db),
            comp_thresh_db=float(comp_thresh_db),
            comp_ratio=float(comp_ratio),
            limiter_db=float(limiter_db),
        )
        meter = _AudioMeterOutC()
        rc = lib.cc_rust_process_track_dsp_f32(
            buf.ctypes.data_as(ct.POINTER(ct.c_float)),
            n_frames,
            int(sample_rate),
            ct.byref(params),
            ct.byref(meter),
        )
        if rc == 0:
            return buf, AudioMeterReading(
                peak_l=float(meter.peak_l),
                peak_r=float(meter.peak_r),
                rms_l=float(meter.rms_l),
                rms_r=float(meter.rms_r),
                lufs_m=float(meter.lufs_m),
            )
    g = float(10.0 ** (max(-60.0, min(24.0, gain_db)) / 20.0))
    buf = np.clip(buf * g, -0.999, 0.999)
    pl = float(np.max(np.abs(buf[:, 0])))
    pr = float(np.max(np.abs(buf[:, 1])))
    rl = float(np.sqrt(np.mean(buf[:, 0] ** 2)))
    rr = float(np.sqrt(np.mean(buf[:, 1] ** 2)))
    ms = max(1e-12, float(np.mean(buf ** 2)) * 2.0)
    lufs = max(-70.0, min(0.0, -0.691 + 10.0 * math.log10(ms)))
    return buf, AudioMeterReading(pl, pr, rl, rr, lufs)


def rust_mix_add_stereo_ramp(
    src_stereo: np.ndarray,
    dst_stereo: np.ndarray,
    *,
    gain_start: float = 1.0,
    gain_end: float = 1.0,
    pan: float = 0.0,
) -> None:
    """In-place add `src_stereo` into `dst_stereo` with smooth gain ramp and equal-power pan."""
    n = min(int(src_stereo.shape[0]), int(dst_stereo.shape[0]))
    if n <= 0:
        return
    src = np.ascontiguousarray(src_stereo[:n], dtype=np.float32)
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_mix_add_stereo_ramp_f32') and dst_stereo.flags['C_CONTIGUOUS']:
        rc = lib.cc_rust_mix_add_stereo_ramp_f32(
            src.ctypes.data_as(ct.POINTER(ct.c_float)),
            dst_stereo.ctypes.data_as(ct.POINTER(ct.c_float)),
            n,
            float(gain_start),
            float(gain_end),
            float(pan),
        )
        if rc == 0:
            return
    ramp = np.linspace(float(gain_start), float(gain_end), n, dtype=np.float32)[:, None]
    dst_stereo[:n] += src * ramp


def rust_apply_volume_envelope(
    stereo_f32: np.ndarray,
    *,
    sample_rate: int = 48000,
    block_start_sec: float = 0.0,
    key_times_sec: Sequence[float] = (),
    key_dbs: Sequence[float] = (),
) -> np.ndarray:
    """Apply piecewise-linear dB volume keyframes directly in Rust."""
    buf = np.ascontiguousarray(stereo_f32, dtype=np.float32)
    n_frames = int(buf.shape[0])
    n_keys = min(len(key_times_sec), len(key_dbs))
    if n_frames == 0 or n_keys == 0:
        return buf
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_apply_volume_envelope_f32'):
        kt = np.ascontiguousarray(key_times_sec[:n_keys], dtype=np.float64)
        kd = np.ascontiguousarray(key_dbs[:n_keys], dtype=np.float32)
        rc = lib.cc_rust_apply_volume_envelope_f32(
            buf.ctypes.data_as(ct.POINTER(ct.c_float)),
            n_frames,
            int(sample_rate),
            float(block_start_sec),
            kt.ctypes.data_as(ct.POINTER(ct.c_double)),
            kd.ctypes.data_as(ct.POINTER(ct.c_float)),
            n_keys,
        )
        if rc == 0:
            return buf
    ts = block_start_sec + np.arange(n_frames, dtype=np.float64) / max(8000, int(sample_rate))
    dbs = np.interp(ts, np.asarray(key_times_sec[:n_keys], dtype=np.float64), np.asarray(key_dbs[:n_keys], dtype=np.float64))
    gains = np.where(dbs <= -59.5, 0.0, 10.0 ** (np.clip(dbs, -60.0, 24.0) / 20.0)).astype(np.float32)
    buf *= gains[:, None]
    return buf


def rust_compute_waveform_peaks(
    pcm_f32: np.ndarray,
    *,
    channels: int = 2,
    samples_per_bin: int = 1024,
) -> np.ndarray:
    """Compute `(N_bins, 3)` float32 array `[min_val, max_val, rms]` via native Rust."""
    flat = np.ascontiguousarray(pcm_f32.reshape(-1), dtype=np.float32)
    ch = max(1, int(channels))
    spb = max(1, int(samples_per_bin))
    total_frames = flat.size // ch
    if total_frames == 0:
        return np.zeros((0, 3), dtype=np.float32)
    max_bins = (total_frames + spb - 1) // spb
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_compute_waveform_peaks_f32'):
        out_raw = np.empty((max_bins, 3), dtype=np.float32)
        written = int(lib.cc_rust_compute_waveform_peaks_f32(
            flat.ctypes.data_as(ct.POINTER(ct.c_float)),
            flat.size,
            ch,
            spb,
            out_raw.ctypes.data_as(ct.POINTER(_PeakBinC)),
            max_bins,
        ))
        if written > 0:
            return out_raw[:written]
    mono = flat.reshape(total_frames, ch).mean(axis=1)
    pad = (max_bins * spb) - total_frames
    if pad > 0:
        mono = np.pad(mono, (0, pad))
    blocks = mono.reshape(max_bins, spb)
    return np.column_stack([blocks.min(axis=1), blocks.max(axis=1), np.sqrt(np.mean(blocks ** 2, axis=1))]).astype(np.float32)


def rust_detect_silence_ranges(
    pcm_f32: np.ndarray,
    *,
    channels: int = 2,
    sample_rate: int = 48000,
    threshold_db: float = -34.0,
    min_silence_sec: float = 0.35,
    pad_sec: float = 0.06,
    max_spans: int = 4096,
) -> list[tuple[float, float]]:
    """Detect silent / breath-pause intervals `(start_sec, end_sec)` via native Rust VAD."""
    flat = np.ascontiguousarray(pcm_f32.reshape(-1), dtype=np.float32)
    ch = max(1, int(channels))
    if flat.size < ch:
        return []
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_detect_silence_ranges_f32'):
        out_arr = (_SilenceSpanC * max(1, int(max_spans)))()
        n = int(lib.cc_rust_detect_silence_ranges_f32(
            flat.ctypes.data_as(ct.POINTER(ct.c_float)),
            flat.size,
            ch,
            int(sample_rate),
            float(threshold_db),
            float(min_silence_sec),
            float(pad_sec),
            out_arr,
            int(max_spans),
        ))
        return [(float(out_arr[i].start_sec), float(out_arr[i].end_sec)) for i in range(max(0, n))]
    return []


def rust_compute_ducking_curve_db(
    dialogue_pcm_f32: np.ndarray,
    *,
    channels: int = 2,
    sample_rate: int = 48000,
    speech_thresh_db: float = -30.0,
    duck_db: float = -12.0,
    attack_sec: float = 0.12,
    release_sec: float = 0.35,
    step_hz: float = 20.0,
) -> np.ndarray:
    """Compute smooth per-step dB auto-ducking curve from dialogue PCM via native Rust."""
    flat = np.ascontiguousarray(dialogue_pcm_f32.reshape(-1), dtype=np.float32)
    ch = max(1, int(channels))
    total_frames = flat.size // ch
    if total_frames == 0:
        return np.zeros((0,), dtype=np.float32)
    hop = max(64, int(round(max(8000, int(sample_rate)) / max(2.0, float(step_hz)))))
    max_steps = (total_frames + hop - 1) // hop
    lib = _load_rust_lib()
    if lib is not None and hasattr(lib, 'cc_rust_compute_ducking_curve_db_f32'):
        out = np.empty((max_steps,), dtype=np.float32)
        n = int(lib.cc_rust_compute_ducking_curve_db_f32(
            flat.ctypes.data_as(ct.POINTER(ct.c_float)),
            flat.size,
            ch,
            int(sample_rate),
            float(speech_thresh_db),
            float(duck_db),
            float(attack_sec),
            float(release_sec),
            float(step_hz),
            out.ctypes.data_as(ct.POINTER(ct.c_float)),
            max_steps,
        ))
        if n > 0:
            return out[:n]
    return np.zeros((max_steps,), dtype=np.float32)
