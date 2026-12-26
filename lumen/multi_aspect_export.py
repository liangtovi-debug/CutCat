"""Multi-Aspect Simultaneous Delivery Pack Exporter (16:9 + 9:16 + 1:1 + 4:5 + 3:4 in One Render Pass)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Iterable

from . import media_process as subprocess
from .media import ffmpeg_binary
from .render import RenderEngine


@dataclass(frozen=True)
class DeliveryAspectSpec:
    key: str
    width: int
    height: int
    label: str
    slug: str


DELIVERY_ASPECTS: tuple[DeliveryAspectSpec, ...] = (
    DeliveryAspectSpec('16:9', 1920, 1080, 'Landscape 16:9 Master (1920×1080)', '16x9_1080p'),
    DeliveryAspectSpec('9:16', 1080, 1920, 'Vertical 9:16 Short-Form (1080×1920)', '9x16_vertical'),
    DeliveryAspectSpec('1:1', 1080, 1080, 'Square 1:1 Social Feed (1080×1080)', '1x1_square'),
    DeliveryAspectSpec('4:5', 1080, 1350, 'Portrait 4:5 Feed (1080×1350)', '4x5_portrait'),
    DeliveryAspectSpec('3:4', 1080, 1440, 'Vertical 3:4 Card (1080×1440)', '3x4_card'),
)

_ASPECT_MAP = {a.key: a for a in DELIVERY_ASPECTS}


@dataclass(frozen=True)
class MultiAspectExportResult:
    ratio_key: str
    width: int
    height: int
    output_path: Path | None
    ok: bool
    error: str = ''


def export_multi_aspect_pack(
    project,
    output_dir: str | Path,
    base_name: str,
    ratio_keys: Iterable[str],
    *,
    framing_mode: str = 'fill',  # 'fill' (smart center crop) | 'blur_pad' (blurred backdrop fit)
    cancel=None,
    progress=None,
) -> list[MultiAspectExportResult]:
    """Render the active project master once and produce all selected aspect-ratio MP4 deliverables."""
    specs = [_ASPECT_MAP[k] for k in ratio_keys if k in _ASPECT_MAP]
    if not specs:
        raise ValueError('Select at least one target aspect ratio to export.')
    out_root = Path(output_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)
    clean_base = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in (base_name.strip() or 'cutcat_export'))

    results: list[MultiAspectExportResult] = []
    with tempfile.TemporaryDirectory(prefix='cutcat_multipack_') as td:
        master_mp4 = Path(td) / 'master.mp4'
        engine = RenderEngine()
        try:
            engine.render(
                project, master_mp4,
                progress=(lambda f: progress(f * 0.45)) if progress else None,
                cancel=cancel, preview=False, export_profile='h264_8bit',
            )
        finally:
            engine.close()

        for idx, spec in enumerate(specs):
            if cancel is not None and cancel():
                raise InterruptedError('Multi-aspect export cancelled.')
            dest = out_root / f'{clean_base}_{spec.slug}.mp4'
            if framing_mode == 'blur_pad':
                vf = (
                    f"[0:v]split=2[bg][fg];"
                    f"[bg]scale={spec.width}:{spec.height}:force_original_aspect_ratio=increase,"
                    f"crop={spec.width}:{spec.height},boxblur=24:4[bgb];"
                    f"[fg]scale={spec.width}:{spec.height}:force_original_aspect_ratio=decrease[fgs];"
                    f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,format=yuv420p[vout]"
                )
                cmd = [
                    ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
                    '-i', str(master_mp4), '-filter_complex', vf, '-map', '[vout]', '-map', '0:a?',
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-c:a', 'copy', '-movflags', '+faststart', str(dest),
                ]
            else:
                vf = (
                    f'scale={spec.width}:{spec.height}:force_original_aspect_ratio=increase,'
                    f'crop={spec.width}:{spec.height},format=yuv420p'
                )
                cmd = [
                    ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-nostdin',
                    '-i', str(master_mp4), '-vf', vf,
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-c:a', 'copy', '-movflags', '+faststart', str(dest),
                ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            if proc.returncode == 0 and dest.is_file():
                results.append(MultiAspectExportResult(spec.key, spec.width, spec.height, dest, True))
            else:
                results.append(MultiAspectExportResult(spec.key, spec.width, spec.height, None, False, (proc.stderr or 'Failed')[:220]))
            if progress:
                progress(0.45 + 0.55 * (idx + 1) / len(specs))
    return results
