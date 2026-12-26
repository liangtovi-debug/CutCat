"""Bounded, process-only inventory for the user's configured local FFmpeg."""
from __future__ import annotations

from dataclasses import dataclass
import re
import shutil

from . import audio_analysis as aa
from .media import ffmpeg_binary, ffprobe_binary


@dataclass(frozen=True)
class RenderRuntime:
    version: str
    missing_tools: tuple[str, ...]
    missing_for_h264: tuple[str, ...]
    missing_for_prores: tuple[str, ...]
    missing_for_loudness: tuple[str, ...]
    ffmpeg_path: str = ''
    ffprobe_path: str = ''


# FFmpeg 9 removed the third flag from data rows while still showing
# three-column examples in its legend. Require the real pad signature.
_FILTER_ROW = re.compile(r'^\s*[T.][S.][C.]?\s+([A-Za-z][A-Za-z0-9_]*)\s+(?:[AVN]+|\|)->(?:[AVN]+|\|)(?:\s|$)')
_ENCODER_ROW = re.compile(r'^\s*[VAS.][F.][S.][X.][B.][D.]\s+([A-Za-z][A-Za-z0-9_]*)\s+')


def read_tool_inventory(ffmpeg, ffprobe, cancel=None):
    """Bound both tools and report listed components, independent of build flags."""
    budget = aa._Budget(aa.AnalysisLimits(timeout=12.0), cancel)
    def run(binary, option):
        output, _ = aa._run([binary, '-hide_banner', option], budget, 1024 * 1024, 1024 * 1024)
        return output.decode('utf-8', errors='replace')

    versions = run(ffmpeg, '-version').splitlines()
    probe_version = run(ffprobe, '-version')
    filters = {m[1] for line in run(ffmpeg, '-filters').splitlines() if (m := _FILTER_ROW.match(line))}
    codecs = {m[1] for line in run(ffmpeg, '-encoders').splitlines() if (m := _ENCODER_ROW.match(line))}
    if (not versions or not versions[0].lower().startswith('ffmpeg version ')
            or not probe_version.lower().startswith('ffprobe version ') or not filters or not codecs):
        raise ValueError('Could not read the local FFmpeg capability inventory.')
    return versions[0][:180], filters, codecs


def check_render_runtime(cancel=None):
    ffmpeg = shutil.which(ffmpeg_binary())
    ffprobe = shutil.which(ffprobe_binary())
    missing = tuple(name for name, path in (('FFmpeg', ffmpeg), ('ffprobe', ffprobe)) if not path)
    if missing:
        return RenderRuntime('', missing, (), (), (), ffmpeg or '', ffprobe or '')

    version, filters, codecs = read_tool_inventory(ffmpeg, ffprobe, cancel)
    common = tuple(name for name in ('zscale', 'scale', 'fps') if name not in filters)
    h264 = tuple(name for name in ('libx264', 'aac', 'ffv1') if name not in codecs)
    prores = tuple(name for name in ('prores_ks', 'aac', 'ffv1') if name not in codecs)
    loudness = () if 'ebur128' in filters else ('ebur128',)
    return RenderRuntime(version, (), common + h264, common + prores, loudness, ffmpeg, ffprobe)
