"""Kinetic Typography Animation Engine & Reusable Parametric JSON Title Templates."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import media_process as subprocess
from .media import ffmpeg_binary
from .rich_text import _hex_rgba, _load_font


KINETIC_PRESETS: tuple[tuple[str, str], ...] = (
    ('elastic_pop', 'Elastic Spring Word Pop-In'),
    ('typewriter_cursor', 'Typewriter Reveal + Blinking Cursor'),
    ('wave_bounce', 'Rhythmic Per-Character Wave Bounce'),
    ('glitch_slam', 'Impact Slam + RGB Chromatic Glitch'),
    ('slide_mask_reveal', 'Cinema Split-Line Masked Slide'),
    ('neon_pulse_stack', 'Stacked Neon Glow Highlight'),
)


@dataclass(frozen=True)
class KineticTemplateSpec:
    preset: str = 'elastic_pop'
    headline: str = 'CUTCAT STUDIO'
    subline: str = 'NEXT-GEN CREATOR ENGINE'
    primary_hex: str = '#FFFFFF'
    accent_hex: str = '#7C5CFF'
    bg_hex: str = '#0D1018'
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    duration_sec: float = 3.5

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> 'KineticTemplateSpec':
        data = json.loads(raw)
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


def _elastic_out(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    if x <= 0.0 or x >= 1.0:
        return x
    return (2.0 ** (-10.0 * x)) * math.sin((x * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0


def render_kinetic_frame_rgb(spec: KineticTemplateSpec, frame_idx: int) -> np.ndarray:
    """Render one frame of a kinetic typography animation preset."""
    w, h = int(spec.width), int(spec.height)
    sec = float(frame_idx) / max(1.0, float(spec.fps))
    prog = min(1.0, sec / max(0.3, float(spec.duration_sec) * 0.72))

    bg_r, bg_g, bg_b, _ = _hex_rgba(spec.bg_hex)
    fg_r, fg_g, fg_b, _ = _hex_rgba(spec.primary_hex)
    ac_r, ac_g, ac_b, _ = _hex_rgba(spec.accent_hex)

    base = Image.new('RGBA', (w, h), (bg_r, bg_g, bg_b, 255))
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    headline = (spec.headline or 'CUTCAT STUDIO').strip()
    subline = (spec.subline or '').strip()
    f_big_sz = max(28, int(h * 0.105))
    f_sub_sz = max(16, int(h * 0.042))
    f_big = _load_font(f_big_sz, bold=True)
    f_sub = _load_font(f_sub_sz, bold=False)

    cx, cy = w // 2, int(h * 0.46)

    if spec.preset == 'typewriter_cursor':
        n_chars = max(1, int(round(len(headline) * min(1.0, prog * 1.25))))
        shown = headline[:n_chars]
        blink = '|' if (int(sec * 3.0) % 2 == 0) else ' '
        text_cur = shown + blink
        bb = draw.textbbox((0, 0), headline + '|', font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((cx - tw // 2, cy - th // 2 - bb[1]), text_cur, font=f_big, fill=(fg_r, fg_g, fg_b, 255))
        if subline and prog > 0.55:
            a_sub = int(round(255 * min(1.0, (prog - 0.55) / 0.35)))
            sbb = draw.textbbox((0, 0), subline, font=f_sub)
            draw.text((cx - (sbb[2] - sbb[0]) // 2, cy + th // 2 + 24), subline, font=f_sub, fill=(ac_r, ac_g, ac_b, a_sub))

    elif spec.preset == 'wave_bounce':
        bb_full = draw.textbbox((0, 0), headline, font=f_big)
        total_w = max(1, bb_full[2] - bb_full[0])
        x_cur = cx - total_w // 2
        for idx, ch in enumerate(headline):
            cbb = draw.textbbox((0, 0), ch, font=f_big)
            cw = max(8, cbb[2] - cbb[0])
            ch_t = max(0.0, min(1.0, (sec - idx * 0.045) / 0.45))
            wave_y = math.sin(sec * 6.5 - idx * 0.55) * (h * 0.025) * ch_t
            drop_y = (1.0 - _elastic_out(ch_t)) * (h * 0.14)
            col = (ac_r, ac_g, ac_b, int(255 * ch_t)) if idx % 3 == 0 else (fg_r, fg_g, fg_b, int(255 * ch_t))
            draw.text((x_cur, int(cy - f_big_sz // 2 + wave_y + drop_y)), ch, font=f_big, fill=col)
            x_cur += cw + max(2, f_big_sz // 16)
        if subline:
            sbb = draw.textbbox((0, 0), subline, font=f_sub)
            draw.text((cx - (sbb[2] - sbb[0]) // 2, cy + f_big_sz // 2 + 30), subline, font=f_sub, fill=(fg_r, fg_g, fg_b, int(220 * prog)))

    elif spec.preset == 'slide_mask_reveal':
        bb = draw.textbbox((0, 0), headline, font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bar_w = int((tw + 80) * min(1.0, prog * 1.4))
        bar_y = cy + th // 2 + 12
        draw.rectangle((cx - bar_w // 2, bar_y, cx + bar_w // 2, bar_y + max(4, h // 150)), fill=(ac_r, ac_g, ac_b, 255))
        e = 1.0 - (1.0 - min(1.0, prog * 1.2)) ** 3
        y_off = int((1.0 - e) * (th + 20))
        # Mask headline above divider bar
        txt_layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt_layer)
        td.text((cx - tw // 2, cy - th // 2 + y_off - bb[1]), headline, font=f_big, fill=(fg_r, fg_g, fg_b, 255))
        mask_arr = np.asarray(txt_layer, dtype=np.uint8).copy()
        mask_arr[bar_y:, :, 3] = 0
        overlay = Image.alpha_composite(overlay, Image.fromarray(mask_arr, mode='RGBA'))
        if subline:
            sbb = draw.textbbox((0, 0), subline, font=f_sub)
            sy_off = int((1.0 - e) * 28)
            ImageDraw.Draw(overlay).text((cx - (sbb[2] - sbb[0]) // 2, bar_y + 18 + sy_off), subline, font=f_sub, fill=(ac_r, ac_g, ac_b, int(255 * e)))

    elif spec.preset == 'neon_pulse_stack':
        bb = draw.textbbox((0, 0), headline, font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        pulse = 0.65 + 0.35 * math.sin(sec * 7.0)
        # Glow shadow passes
        for rad in (6, 3):
            draw.text((cx - tw // 2 - rad, cy - th // 2 - bb[1]), headline, font=f_big, fill=(ac_r, ac_g, ac_b, int(110 * pulse)))
            draw.text((cx - tw // 2 + rad, cy - th // 2 - bb[1]), headline, font=f_big, fill=(ac_r, ac_g, ac_b, int(110 * pulse)))
        draw.text((cx - tw // 2, cy - th // 2 - bb[1]), headline, font=f_big, fill=(fg_r, fg_g, fg_b, 255))
        if subline:
            sbb = draw.textbbox((0, 0), subline, font=f_sub)
            stw, sth = sbb[2] - sbb[0], sbb[3] - sbb[1]
            px, py = cx - stw // 2 - 18, cy + th // 2 + 22
            draw.rounded_rectangle((px, py, px + stw + 36, py + sth + 16), radius=10, fill=(ac_r, ac_g, ac_b, int(210 * prog)))
            draw.text((px + 18, py + 8 - sbb[1]), subline, font=f_sub, fill=(255, 255, 255, 255))

    else:  # elastic_pop or glitch_slam
        e = _elastic_out(min(1.0, sec / 0.65))
        scale = max(0.15, (2.2 - 1.2 * min(1.0, sec / 0.25)) if spec.preset == 'glitch_slam' else e)
        f_dyn = _load_font(max(16, int(round(f_big_sz * min(1.6, scale)))), bold=True)
        bb = draw.textbbox((0, 0), headline, font=f_dyn)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((cx - tw // 2, cy - th // 2 - bb[1]), headline, font=f_dyn, fill=(fg_r, fg_g, fg_b, int(255 * min(1.0, sec / 0.15 + 0.1))))
        if subline and sec > 0.25:
            s_e = min(1.0, (sec - 0.25) / 0.35)
            sbb = draw.textbbox((0, 0), subline, font=f_sub)
            draw.text((cx - (sbb[2] - sbb[0]) // 2, cy + th // 2 + 24), subline, font=f_sub, fill=(ac_r, ac_g, ac_b, int(255 * s_e)))

    rgb = np.asarray(Image.alpha_composite(base, overlay).convert('RGB'), dtype=np.uint8)
    if spec.preset == 'glitch_slam' and sec < 0.65:
        shift = max(2, int(round((0.65 - sec) * 28.0)))
        out = rgb.copy()
        out[:, :, 0] = np.roll(rgb[:, :, 0], shift, axis=1)
        out[:, :, 2] = np.roll(rgb[:, :, 2], -shift, axis=1)
        return out
    return rgb


def render_kinetic_typography_mp4(spec: KineticTemplateSpec, output_mp4: str | Path) -> Path:
    """Render a KineticTemplateSpec animation into a crisp H.264 MP4."""
    w = max(320, int(spec.width) - (int(spec.width) % 2))
    h = max(180, int(spec.height) - (int(spec.height) % 2))
    fps = max(15.0, min(60.0, float(spec.fps)))
    dur = max(0.8, min(15.0, float(spec.duration_sec)))
    spec_n = KineticTemplateSpec(
        preset=spec.preset, headline=spec.headline, subline=spec.subline,
        primary_hex=spec.primary_hex, accent_hex=spec.accent_hex, bg_hex=spec.bg_hex,
        width=w, height=h, fps=fps, duration_sec=dur,
    )
    total = max(2, int(round(dur * fps)))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.4f}',
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for idx in range(total):
        proc.stdin.write(np.ascontiguousarray(render_kinetic_frame_rgb(spec_n, idx)).tobytes())
    proc.stdin.close()
    _, err = proc.communicate(timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f'Kinetic typography encode failed: {err.decode("utf-8", "replace")[:200]}')
    return out_path
