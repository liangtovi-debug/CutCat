"""Review Delivery Burn-In Engine: Frame-Accurate Timecode, Reviewer Watermark & PNG Logo Overlay."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw, ImageFont

from . import media_process as subprocess
from .media import ffmpeg_binary
from .rich_text import _load_font


@dataclass(frozen=True)
class BurnInSettings:
    show_timecode: bool = True
    timecode_position: str = 'bottom_right'  # top_left | top_right | bottom_left | bottom_right | top_center
    watermark_text: str = ''
    watermark_opacity: float = 0.45          # 0.05 .. 1.0
    logo_png_path: str = ''
    logo_scale: float = 0.14                 # fraction of video width
    show_project_name: bool = True
    start_tc: str = '00:00:00:00'


def _render_static_overlay_png(width: int, height: int, project_name: str, settings: BurnInSettings, out_png: Path) -> Path:
    """Render semi-transparent watermark text + project badge + optional PNG logo onto a canvas PNG."""
    canvas = Image.new('RGBA', (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    margin = max(16, int(round(width * 0.025)))

    if settings.show_project_name and project_name:
        fnt = _load_font(max(14, int(round(height * 0.026))), bold=True)
        label = str(project_name)[:64]
        bb = draw.textbbox((0, 0), label, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.rounded_rectangle(
            [margin - 8, margin - 5, margin + tw + 10, margin + th + 9],
            radius=6, fill=(10, 12, 20, 165),
        )
        draw.text((margin, margin), label, font=fnt, fill=(240, 242, 255, 225))

    if settings.watermark_text.strip():
        wm = settings.watermark_text.strip()[:80]
        fnt_w = _load_font(max(20, int(round(height * 0.052))), bold=True)
        bb = draw.textbbox((0, 0), wm, font=fnt_w)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        alpha = max(15, min(255, int(round(float(settings.watermark_opacity) * 255))))
        cx = (width - tw) // 2
        cy = (height - th) // 2
        draw.text((cx + 2, cy + 2), wm, font=fnt_w, fill=(0, 0, 0, alpha // 2))
        draw.text((cx, cy), wm, font=fnt_w, fill=(255, 255, 255, alpha))

    if settings.logo_png_path and Path(settings.logo_png_path).is_file():
        logo = Image.open(settings.logo_png_path).convert('RGBA')
        target_w = max(24, int(round(width * max(0.04, min(0.45, float(settings.logo_scale))))))
        target_h = max(16, int(round(logo.height * target_w / max(1, logo.width))))
        logo = logo.resize((target_w, target_h), Image.Resampling.LANCZOS)
        if settings.watermark_opacity < 0.99:
            r, g, b, a = logo.split()
            a = a.point(lambda v: int(round(v * float(settings.watermark_opacity))))
            logo = Image.merge('RGBA', (r, g, b, a))
        canvas.alpha_composite(logo, (width - target_w - margin, margin))

    canvas.save(str(out_png), format='PNG')
    return out_png


def export_review_with_burnin(
    project,
    output_mp4: str | Path,
    settings: BurnInSettings,
    *,
    cancel=None,
    progress=None,
) -> Path:
    """Render timeline and burn in frame-accurate timecode, project label, watermark text & logo PNG."""
    from .render import RenderEngine
    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fps = float(project.fps)

    with tempfile.TemporaryDirectory(prefix='cutcat_burnin_') as td:
        tmp_base = Path(td) / 'base.mp4'
        overlay_png = Path(td) / 'overlay.png'
        engine = RenderEngine()
        engine.render(project, tmp_base, progress=(lambda p: progress(p * 0.65)) if progress else None, cancel=cancel)
        _render_static_overlay_png(project.width, project.height, project.name, settings, overlay_png)

        filters = ['[0:v][1:v]overlay=0:0:format=auto']
        if settings.show_timecode:
            fsize = max(18, int(round(project.height * 0.036)))
            margin = max(14, int(round(project.width * 0.025)))
            pos_map = {
                'top_left': (str(margin), str(margin)),
                'top_right': (f'w-tw-{margin}', str(margin)),
                'top_center': ('(w-tw)/2', str(margin)),
                'bottom_left': (str(margin), f'h-th-{margin}'),
                'bottom_right': (f'w-tw-{margin}', f'h-th-{margin}'),
            }
            tx, ty = pos_map.get(settings.timecode_position, pos_map['bottom_right'])
            tc_esc = str(settings.start_tc or '00:00:00:00').replace(':', r'\:')
            rate = f'{project.fps_num}/{project.fps_den}' if project.fps_den != 1 else str(project.fps_num)
            filters.append(
                f"drawtext=timecode='{tc_esc}':rate={rate}:fontsize={fsize}:"
                f"fontcolor=white:box=1:boxcolor=0x0b0d14@0.72:boxborderw=8:x={tx}:y={ty}"
            )
        vf = ','.join(filters) + '[vout]'
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-protocol_whitelist', 'file,pipe',
            '-i', str(tmp_base),
            '-protocol_whitelist', 'file,pipe',
            '-i', str(overlay_png),
            '-filter_complex', vf,
            '-map', '[vout]', '-map', '0:a?',
            '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p',
            '-c:a', 'copy',
            '-movflags', '+faststart',
            str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f'Burn-in export failed: {res.stderr[:240]}')
        if progress:
            progress(1.0)
    return out_path
