"""Explicit SDR delivery contracts. Higher bit depth never implies HDR.

High-bit profiles share bounded RGB16 graded caches and a 10-bit composite.
Unverified 8-bit graphics/effect branches fail closed for high-bit delivery.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from fractions import Fraction
import platform
from . import media_process as subprocess
import sys


@dataclass(frozen=True)
class SoftwareMP4:
    label: str
    encoder: str
    stream_codec: str
    sample_entry: str
    options: tuple[str, ...]
    auto_quality: tuple[str, ...]
    target_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExportProfile:
    key: str
    suffixes: tuple[str, ...]
    pixel_format: str
    high_bit: bool
    hardware: bool = False
    software_mp4: SoftwareMP4 | None = None


H264_8BIT = ExportProfile('h264_8bit', ('.mp4', '.mov'), 'yuv420p', False)
H264_HW_8BIT = ExportProfile('h264_hw_8bit', ('.mp4', '.mov'), 'yuv420p', False, hardware=True)
HEVC_HW_8BIT = ExportProfile('hevc_hw_8bit', ('.mp4', '.mov'), 'yuv420p', False, hardware=True)
PRORES_10BIT = ExportProfile('prores_422_hq_10bit', ('.mov',), 'yuv422p10le', True)
HEVC_8BIT = ExportProfile('hevc_8bit', ('.mp4',), 'yuv420p', False, software_mp4=SoftwareMP4(
    'H.265', 'libx265', 'hevc', 'hvc1',
    ('-preset', 'fast', '-profile:v', 'main',
     '-threads:v', '4', '-x265-params', 'pools=4:frame-threads=2:log-level=error'),
    ('-crf', '22'),
))
AV1_8BIT = ExportProfile('av1_8bit', ('.mp4',), 'yuv420p', False, software_mp4=SoftwareMP4(
    'AV1', 'libaom-av1', 'av1', 'av01',
    ('-cpu-used', '8', '-threads:v', '4',
     '-row-mt', '1'),
    ('-crf', '28', '-b:v', '0', '-lag-in-frames', '8'),
    # The default one-pass good-quality VBR substantially missed targets
    # on moving footage. Use the rate-controlled realtime mode for explicit targets.
    ('-usage', 'realtime', '-lag-in-frames', '0'),
))
HEVC_MAIN10 = ExportProfile('hevc_main10_vt', ('.mp4',), 'yuv420p10le', True, hardware=True)
HEVC_MAIN10_SW = ExportProfile('hevc_main10_sw', ('.mp4',), 'yuv420p10le', True)
MAIN10_PROFILES = (HEVC_MAIN10, HEVC_MAIN10_SW)
MAIN10_SIZE_ERROR = 'HEVC Main 10 requires even project and output dimensions from 32 pixels per side up to 4K UHD.'
MAIN10_RATE_ERROR = 'HEVC Main 10 supports frame rates up to 60 fps.'
MAIN10_UNAVAILABLE = 'HEVC Main 10 requires a verified VideoToolbox Main 10 encoder on macOS.'
MAIN10_CPU_UNAVAILABLE = 'HEVC Main 10 requires a verified 10-bit libx265 encoder on macOS.'
MAIN10_COMPOUND_ERROR = 'HEVC Main 10 cannot use the 8-bit compound clip cache. Expand compound clips first.'
EXPORT_PROFILES = {p.key: p for p in (H264_8BIT, H264_HW_8BIT, HEVC_HW_8BIT, PRORES_10BIT, HEVC_8BIT, AV1_8BIT, *MAIN10_PROFILES)}


# These are delivery sizes, not project canvas presets. Keep the output bound
# separate from any compositor limits on a project's native canvas.
UHD_LANDSCAPE = (3840, 2160)
UHD_PORTRAIT = (2160, 3840)
UHD8_LANDSCAPE = (7680, 4320)
UHD8_ERROR = '8K delivery requires software H.265 and a project canvas up to 4K UHD.'
UHD8_TIMING_ERROR = '8K delivery supports up to 30 fps, automatic quality and no optical flow.'
DELIVERY_SIZES = (UHD_LANDSCAPE, UHD_PORTRAIT)
BITRATE_ERROR = 'Enter a target video bitrate from 0.1 to 200 Mbps.'
BITRATE_PROFILES = frozenset((H264_8BIT.key, HEVC_8BIT.key, AV1_8BIT.key))
CUSTOM_SIZE_ERROR = 'Enter even widths and heights from 32 to 3840 with no more than 4K UHD pixels.'
PRORES_RANGE_ERROR = (
    'ProRes exports the whole timeline. Choose H.264 for the marked range, '
    'or clear the range option in H.264 before choosing ProRes.'
)


@dataclass(frozen=True)
class ExportSettings:
    profile: str
    output_size: tuple[int, int] | None = None
    output_rate: Fraction | None = None
    optical_flow: bool = False
    video_bitrate_kbps: int | None = None
    frame_window: tuple[int, int] | None = None


AV1_TARGET_BITRATE_DISABLED = (
    'Custom AV1 bitrate is temporarily unavailable on Apple silicon. '
    'Clear the bitrate to use automatic AV1, or choose H.265 to keep a custom bitrate.'
)


def av1_target_bitrate_blocked(profile):
    # The validated ARM64 Mac runtime can crash inside libaom's realtime
    # encoder. Do not route custom bitrate to an unverified encoder or
    # switch to automatic quality without the user's explicit choice.
    return (profile == AV1_8BIT.key and sys.platform == 'darwin'
            and platform.machine().lower() in ('arm64', 'aarch64'))


def validate_video_bitrate(profile, kbps, *, preview=False):
    if kbps is None:
        return
    if preview or profile not in BITRATE_PROFILES:
        raise ValueError('Target video bitrate is only available for software H.264, H.265 and AV1 export.')
    if type(kbps) is not int or not 100 <= kbps <= 200_000:
        raise ValueError(BITRATE_ERROR)
    if av1_target_bitrate_blocked(profile):
        raise ValueError(AV1_TARGET_BITRATE_DISABLED)


def validate_delivery_size(output_size, *, allow_8k=False):
    if output_size is None or (allow_8k and type(output_size) is tuple
                               and all(type(n) is int for n in output_size) and output_size == UHD8_LANDSCAPE):
        return
    if (type(output_size) is not tuple or len(output_size) != 2
            or any(type(n) is not int or n % 2 or not 32 <= n <= 3840 for n in output_size)
            or output_size[0] * output_size[1] > 3840 * 2160):
        raise ValueError(CUSTOM_SIZE_ERROR)


def validate_8k_timing(project, output_size, timing, bitrate):
    if output_size == UHD8_LANDSCAPE and (timing.rate(project) > 30 or timing.optical_flow or bitrate is not None):
        raise ValueError(UHD8_TIMING_ERROR)


def delivery_fit_filters(project, output_size, *, preview=False):
    """Fit the final composite to a bounded, square-pixel delivery canvas."""
    if output_size is None:
        return ''
    if preview:
        raise ValueError('Output resolution can only be selected for export.')
    validate_delivery_size(output_size, allow_8k=True)
    w, h = output_size
    src_w, src_h = project.width, project.height
    if type(src_w) is not int or type(src_h) is not int or min(src_w, src_h) <= 0:
        raise ValueError('Invalid project canvas dimensions.')
    if (src_w, src_h) == (w, h):
        return 'setsar=1,'
    if src_w * h > src_h * w:
        fit_w, fit_h = w, max(2, (src_h * w // src_w) & ~1)
    else:
        fit_w, fit_h = max(2, (src_w * h // src_h) & ~1), h
    # Keep pad offsets on the chroma grid; centering differs by at most
    # one pixel from the ideal position and never crops the source.
    left, top = ((w - fit_w) // 2) & ~1, ((h - fit_h) // 2) & ~1
    return (f'scale={fit_w}:{fit_h}:flags=lanczos:in_range=tv:out_range=tv,'
            f'pad={w}:{h}:{left}:{top}:color=black,setsar=1,')


@lru_cache(maxsize=8)
def detect_hardware_h264_encoder(ffmpeg_bin: str) -> str | None:
    """Probe real GPU H.264 encoders once per FFmpeg binary."""
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    for encoder in ('h264_nvenc', 'h264_amf', 'h264_qsv', 'h264_videotoolbox', 'h264_mf'):
        try:
            proc = subprocess.run(
                [ffmpeg_bin, '-v', 'error', '-nostdin', '-f', 'lavfi',
                 '-i', 'color=c=black:s=256x256:d=0.1:r=30', '-frames:v', '2',
                 '-c:v', encoder, '-f', 'null', '-'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=8, creationflags=creationflags,
            )
            if proc.returncode == 0:
                return encoder
        except (OSError, subprocess.SubprocessError):
            continue
    return None


@lru_cache(maxsize=8)
def detect_hardware_hevc_encoder(ffmpeg_bin: str) -> str | None:
    """Probe real GPU H.265 (HEVC) encoders once per FFmpeg binary."""
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    for encoder in ('hevc_nvenc', 'hevc_amf', 'hevc_qsv', 'hevc_videotoolbox', 'hevc_mf'):
        try:
            proc = subprocess.run(
                [ffmpeg_bin, '-v', 'error', '-nostdin', '-f', 'lavfi',
                 '-i', 'color=c=black:s=256x256:d=0.1:r=30', '-frames:v', '2',
                 '-c:v', encoder, '-f', 'null', '-'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=8, creationflags=creationflags,
            )
            if proc.returncode == 0:
                return encoder
        except (OSError, subprocess.SubprocessError):
            continue
    return None


@lru_cache(maxsize=8)
def detect_hardware_hevc_10bit_encoder(ffmpeg_bin: str) -> str | None:
    """Probe working 10-bit HEVC hardware encoders across Windows (NVENC/AMF/QSV) and macOS (VideoToolbox)."""
    creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    candidates = (
        ('hevc_videotoolbox',) if sys.platform == 'darwin'
        else ('hevc_nvenc', 'hevc_amf', 'hevc_qsv')
    )
    for encoder in candidates:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, '-v', 'error', '-nostdin', '-f', 'lavfi',
                 '-i', 'color=c=black:s=256x256:d=0.1:r=30', '-frames:v', '2',
                 '-pix_fmt', 'p010le', '-c:v', encoder, '-f', 'null', '-'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=8, creationflags=creationflags,
            )
            if proc.returncode == 0:
                return encoder
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def build_hardware_encoder_args(
    encoder: str,
    *,
    target_args: tuple[str, ...] | None = None,
    is_hevc: bool = False,
    ten_bit: bool = False,
) -> list[str]:
    """Build tuned, standards-compliant FFmpeg flags for NVENC / AMF / QSV / VideoToolbox / MF."""
    enc = str(encoder)
    pix_fmt = 'p010le' if ten_bit else 'yuv420p'
    args: list[str] = ['-c:v', enc]
    if enc.endswith('_nvenc'):
        args.extend(['-preset', 'p4', '-rc', 'vbr'])
        if target_args:
            args.extend(target_args)
        else:
            args.extend(['-cq', '19', '-b:v', '14M' if is_hevc else '12M'])
    elif enc.endswith('_amf'):
        args.extend(['-quality', 'balanced'])
        if target_args:
            args.extend(target_args)
        else:
            args.extend(['-rc', 'vbr_peak', '-b:v', '14M' if is_hevc else '12M'])
    elif enc.endswith('_qsv'):
        args.extend(['-preset', 'medium'])
        if target_args:
            args.extend(target_args)
        else:
            args.extend(['-global_quality', '20'])
    elif enc.endswith('_videotoolbox'):
        if target_args:
            args.extend(target_args)
        else:
            args.extend(['-q:v', '65'])
    else:
        if target_args:
            args.extend(target_args)
        else:
            args.extend(['-b:v', '14M' if is_hevc else '12M'])
    if is_hevc:
        args.extend(['-tag:v', 'hvc1'])
    args.extend(['-pix_fmt', pix_fmt])
    return args


def validate_main10_rate(rate):
    if not 0 < rate <= 60:
        raise ValueError(MAIN10_RATE_ERROR)


def detect_main10_encoder(ffmpeg_bin: str, *, software=False, check_cancel=None) -> str | None:
    if sys.platform != 'darwin':
        return None
    from .main10 import probe_encoder
    return probe_encoder(ffmpeg_bin, software=software, check_cancel=check_cancel)


def validate_export_profile(project, profile='h264_8bit', *, output_size=None):
    if not isinstance(profile, str) or profile not in EXPORT_PROFILES:
        raise ValueError('Unknown export profile.')
    validate_delivery_size(output_size, allow_8k=True)
    selected = EXPORT_PROFILES[profile]
    if output_size == UHD8_LANDSCAPE:
        w, h = project.width, project.height
        if (selected is not HEVC_8BIT or any(type(n) is not int for n in (w, h))
                or min(w, h) < 2 or max(w, h) > 3840 or w * h > 3840 * 2160):
            raise ValueError(UHD8_ERROR)
    elif selected.software_mp4 is not None:
        w, h = (project.width, project.height) if output_size is None else output_size
        if (type(w) is not int or type(h) is not int or not 2 <= min(w, h)
                or max(w, h) > 3840 or w * h > 3840 * 2160):
            name = selected.software_mp4.label
            raise ValueError(f'{name} export supports up to 4K UHD. Choose a 4K delivery size or a smaller canvas.')
    if selected in MAIN10_PROFILES:
        try:
            validate_delivery_size((project.width, project.height))
        except ValueError as exc:
            raise ValueError(MAIN10_SIZE_ERROR) from exc
        used = {c.media_id for c in project.clips}
        if any(m.id in used and getattr(m, 'compound_id', '') for m in project.media):
            raise ValueError(MAIN10_COMPOUND_ERROR)
    if selected.high_bit:
        family = 'HEVC Main 10' if selected in MAIN10_PROFILES else 'ProRes 10-bit'
        if any(o.enabled and Path(o.asset_path).suffix.lower() != '.png'
               for o in getattr(project, 'overlays', [])):
            from .highbit_stickers import STATIC_PNG_ERROR
            raise ValueError(STATIC_PNG_ERROR.replace('ProRes 10-bit', family))
        from .highbit_effects import RGB16_EFFECTS, UNSUPPORTED_EFFECT_ERROR, project_picture_effects
        if any(e.enabled and e.amount > 0 and e.kind not in RGB16_EFFECTS for e in project_picture_effects(project)):
            raise ValueError(UNSUPPORTED_EFFECT_ERROR.replace('ProRes 10-bit', family))
    return selected
