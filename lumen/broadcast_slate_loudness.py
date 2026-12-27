"""Broadcast SMPTE Color Bars / Digital Clapperboard Slate + 2-Pop Sync Leader & Batch Loudness QC Auditor."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as _dt
import json
import math
from pathlib import Path
import re
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw

from . import media_process as subprocess
from .media import ffmpeg_binary
from .rich_text import _load_font


SLATE_MODES: tuple[tuple[str, str], ...] = (
    ('clapper_2pop', 'Digital Film Clapperboard Slate + 2-Pop Beep'),
    ('smpte_bars', 'SMPTE HD Color Bars + -20 dBFS 1 kHz Tone'),
    ('countdown_leader', 'Cinema 5-Second Countdown Leader + 2-Pop'),
)

LOUDNESS_STANDARDS: tuple[tuple[str, str, float, float], ...] = (
    ('streaming', 'Streaming / Online (-14 LUFS / -1.0 dBTP)', -14.0, -1.0),
    ('podcast', 'Podcast & Mobile (-16 LUFS / -1.0 dBTP)', -16.0, -1.0),
    ('ebu_r128', 'EBU R128 Broadcast TV (-23 LUFS / -1.0 dBTP)', -23.0, -1.0),
    ('cinema', 'ATSC A/85 Cinema (-24 LUFS / -2.0 dBTP)', -24.0, -2.0),
)


@dataclass(frozen=True)
class BroadcastSlateConfig:
    mode: str = 'clapper_2pop'
    project_title: str = 'CUTCAT PRODUCTION'
    director: str = 'Director'
    scene_take: str = 'SCENE 01 · TAKE 01'
    notes: str = 'Rec.709 · 48 kHz 24-bit · Stereo'
    width: int = 1920
    height: int = 1080
    fps: float = 24.0
    duration_sec: float = 5.0


def render_smpte_bars_rgb(width: int, height: int) -> np.ndarray:
    """Synthesize standard 75% SMPTE HD color bars + PLUGE black reference strip."""
    w, h = int(width), int(height)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    top_h = int(h * 0.67)
    mid_h = int(h * 0.75)
    # 7 top bars (75% amplitude): White, Yellow, Cyan, Green, Magenta, Red, Blue
    top_cols = [(191, 191, 191), (191, 191, 0), (0, 191, 191), (0, 191, 0), (191, 0, 191), (191, 0, 0), (0, 0, 191)]
    mid_cols = [(0, 0, 191), (19, 19, 19), (191, 0, 191), (19, 19, 19), (0, 191, 191), (19, 19, 19), (191, 191, 191)]
    bw = w / 7.0
    for i in range(7):
        x0, x1 = int(round(i * bw)), int(round((i + 1) * bw))
        img[:top_h, x0:x1] = top_cols[i]
        img[top_h:mid_h, x0:x1] = mid_cols[i]
    # Bottom broadcast PLUGE strip
    bot_cols = [(0, 33, 76), (255, 255, 255), (50, 0, 106), (19, 19, 19), (9, 9, 9), (19, 19, 19), (29, 29, 29), (19, 19, 19)]
    bw8 = w / 8.0
    for i, col in enumerate(bot_cols):
        x0, x1 = int(round(i * bw8)), int(round((i + 1) * bw8))
        img[mid_h:, x0:x1] = col
    return img


def render_clapperboard_frame_rgb(cfg: BroadcastSlateConfig, *, frame_idx: int = 0) -> np.ndarray:
    """Render a crisp studio clapperboard slate or countdown leader frame."""
    w, h = int(cfg.width), int(cfg.height)
    if cfg.mode == 'smpte_bars':
        img = Image.fromarray(render_smpte_bars_rgb(w, h), mode='RGB')
        draw = ImageDraw.Draw(img)
        f_sm = _load_font(max(16, int(h * 0.028)), bold=True)
        banner = f' {cfg.project_title}  |  {w}x{h} @ {cfg.fps:.2f} fps  |  1 kHz -20 dBFS '
        bb = draw.textbbox((0, 0), banner, font=f_sm)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bx = (w - tw) // 2 - 14
        by = int(h * 0.56)
        draw.rounded_rectangle((bx, by, bx + tw + 28, by + th + 16), radius=8, fill=(10, 12, 18))
        draw.text((bx + 14, by + 8 - bb[1]), banner, font=f_sm, fill=(245, 248, 255))
        return np.asarray(img, dtype=np.uint8)

    img = Image.new('RGB', (w, h), (14, 16, 22))
    draw = ImageDraw.Draw(img)
    sec = float(frame_idx) / max(1.0, float(cfg.fps))
    rem_sec = max(0.0, cfg.duration_sec - sec)

    if cfg.mode == 'countdown_leader':
        cx, cy = w // 2, h // 2
        r_out = int(min(w, h) * 0.36)
        draw.line((0, cy, w, cy), fill=(52, 60, 78), width=2)
        draw.line((cx, 0, cx, h), fill=(52, 60, 78), width=2)
        draw.ellipse((cx - r_out, cy - r_out, cx + r_out, cy + r_out), outline=(140, 152, 185), width=max(3, h // 220))
        r_in = int(r_out * 0.78)
        draw.ellipse((cx - r_in, cy - r_in, cx + r_in, cy + r_in), outline=(88, 98, 126), width=2)
        # Sweep radar arm
        frac = sec - math.floor(sec)
        ang = -math.pi / 2.0 + frac * 2.0 * math.pi
        draw.line((cx, cy, int(cx + r_out * math.cos(ang)), int(cy + r_out * math.sin(ang))), fill=(124, 92, 255), width=max(4, h // 180))
        num = str(max(1, int(math.ceil(rem_sec))))
        f_big = _load_font(max(48, int(h * 0.24)), bold=True)
        bb = draw.textbbox((0, 0), num, font=f_big)
        draw.text((cx - (bb[2] - bb[0]) // 2, cy - (bb[3] - bb[1]) // 2 - bb[1]), num, font=f_big, fill=(248, 250, 255))
        f_sub = _load_font(max(16, int(h * 0.028)), bold=False)
        draw.text((int(w * 0.05), int(h * 0.90)), f'{cfg.project_title} · {cfg.scene_take} · 2-POP @ -2.0s', font=f_sub, fill=(170, 178, 200))
        return np.asarray(img, dtype=np.uint8)

    # Digital Film Clapperboard Slate
    margin = int(min(w, h) * 0.08)
    x0, y0, x1, y1 = margin, margin, w - margin, h - margin
    draw.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=(20, 23, 33), outline=(92, 102, 132), width=3)
    # Classic diagonal black/white clapper stripes across the top bar
    bar_h = int((y1 - y0) * 0.14)
    stripe_w = max(24, int((x1 - x0) / 14))
    for i in range(0, (x1 - x0) // stripe_w + 2):
        sx = x0 + i * stripe_w
        if i % 2 == 0:
            poly = [(sx, y0 + bar_h), (sx + stripe_w * 0.65, y0 + bar_h), (sx + stripe_w * 0.95, y0), (sx + stripe_w * 0.30, y0)]
            clamped = [(max(x0, min(x1, px)), max(y0, min(y0 + bar_h, py))) for px, py in poly]
            draw.polygon(clamped, fill=(238, 242, 250))
    draw.line((x0, y0 + bar_h, x1, y0 + bar_h), fill=(124, 92, 255), width=4)

    f_title = _load_font(max(15, int(h * 0.050)), bold=True)
    f_med = _load_font(max(11, int(h * 0.031)), bold=True)
    f_sm = _load_font(max(9, int(h * 0.022)), bold=False)
    px = x0 + max(16, int(w * 0.028))
    draw.text((px, y0 + bar_h + int(h * 0.035)), cfg.project_title, font=f_title, fill=(248, 250, 255))
    draw.text((px, y0 + bar_h + int(h * 0.115)), cfg.scene_take, font=f_med, fill=(138, 180, 255))
    draw.line((px, y0 + bar_h + int(h * 0.185), x1 - max(16, int(w * 0.028)), y0 + bar_h + int(h * 0.185)), fill=(52, 58, 76), width=2)

    today = _dt.date.today().isoformat()
    ff = int(round((sec - int(sec)) * cfg.fps))
    tc = f'00:00:{int(sec):02d}:{ff:02d}'
    rows = [
        ('DIRECTOR / EDITOR', cfg.director),
        ('SPECIFICATIONS', f'{w}×{h}  ·  {cfg.fps:.2f} fps  ·  {cfg.notes}'),
        ('DATE & SLATE TC', f'{today}  |  TC {tc}  |  2-POP SYNC'),
    ]
    cy = y0 + bar_h + int(h * 0.225)
    for k, v in rows:
        draw.text((px, cy), k, font=f_sm, fill=(142, 152, 178))
        draw.text((px, cy + int(h * 0.038)), v, font=f_med, fill=(238, 242, 252))
        cy += int(h * 0.145)
    return np.asarray(img, dtype=np.uint8)


def _write_slate_audio_wav(wav_path: Path, cfg: BroadcastSlateConfig, sr: int = 48000) -> Path:
    """Generate stereo 48 kHz audio: -20 dBFS 1 kHz tone for SMPTE bars, or exact 1-frame 2-Pop sync beep."""
    n = max(1, int(round(cfg.duration_sec * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    amp_20db = 10.0 ** (-20.0 / 20.0)  # 0.10 (-20 dBFS broadcast ref)
    if cfg.mode == 'smpte_bars':
        sig = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32) * amp_20db
    else:
        sig = np.zeros(n, dtype=np.float32)
        # Exact 1-frame 1 kHz 2-Pop beep at (duration - 2.0s), or midpoint if short
        pop_sec = max(0.5, cfg.duration_sec - 2.0)
        pop_start = int(round(pop_sec * sr))
        pop_len = max(int(round(sr / max(12.0, float(cfg.fps)))), int(round(sr * 0.035)))
        pop_end = min(n, pop_start + pop_len)
        if pop_end > pop_start:
            tp = np.arange(pop_end - pop_start, dtype=np.float32) / float(sr)
            sig[pop_start:pop_end] = np.sin(2.0 * np.pi * 1000.0 * tp).astype(np.float32) * amp_20db

    pcm = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=-1)
    with wave.open(str(wav_path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return wav_path


def render_broadcast_slate_mp4(cfg: BroadcastSlateConfig, output_mp4: str | Path) -> Path:
    """Render SMPTE Bars / Film Clapperboard Slate / Countdown Leader with reference audio/2-Pop."""
    w = max(320, int(cfg.width) - (int(cfg.width) % 2))
    h = max(180, int(cfg.height) - (int(cfg.height) % 2))
    fps = max(12.0, min(60.0, float(cfg.fps)))
    dur = max(1.0, min(15.0, float(cfg.duration_sec)))
    cfg_n = BroadcastSlateConfig(
        mode=cfg.mode, project_title=cfg.project_title, director=cfg.director,
        scene_take=cfg.scene_take, notes=cfg.notes, width=w, height=h, fps=fps, duration_sec=dur,
    )
    total_frames = max(1, int(round(dur * fps)))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='cutcat_slate_') as td:
        wav_path = _write_slate_audio_wav(Path(td) / 'ref.wav', cfg_n)
        raw_v = Path(td) / 'slate.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.4f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        static_bars = render_clapperboard_frame_rgb(cfg_n, frame_idx=0) if cfg_n.mode == 'smpte_bars' else None
        for idx in range(total_frames):
            frame = static_bars if static_bars is not None else render_clapperboard_frame_rgb(cfg_n, frame_idx=idx)
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        _, err = proc.communicate(timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f'Slate encode failed: {err.decode("utf-8", "replace")[:200]}')

        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(wav_path), '-map', '0:v:0', '-map', '1:a:0',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Slate audio mux failed: {mux.stderr[:200]}')
    return out_path


@dataclass(frozen=True)
class LoudnessAuditRow:
    path: Path
    integrated_lufs: float
    true_peak_dbtp: float
    lra_lu: float
    target_lufs: float
    max_tp_dbtp: float
    compliant: bool
    status_note: str


_JSON_BLOCK_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.S)


def measure_media_loudness(media_path: str | Path, *, target_lufs: float = -14.0, max_tp_dbtp: float = -1.0) -> LoudnessAuditRow:
    """Measure Integrated LUFS, True Peak (dBTP), and Loudness Range (LRA) via FFmpeg loudnorm."""
    p = Path(media_path)
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-nostdin', '-i', str(p),
        '-af', f'loudnorm=I={target_lufs:.1f}:TP={max_tp_dbtp:.1f}:LRA=11:print_format=json',
        '-f', 'null', '-',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    m = _JSON_BLOCK_RE.search(proc.stderr or '')
    if not m:
        return LoudnessAuditRow(p, -99.0, -99.0, 0.0, target_lufs, max_tp_dbtp, False, 'No audio stream or unreadable')
    data = json.loads(m.group(0))
    i_lufs = float(data.get('input_i', -99.0)) if str(data.get('input_i', '')).replace('-', '').replace('.', '').isdigit() else -99.0
    tp = float(data.get('input_tp', -99.0)) if str(data.get('input_tp', '')).replace('-', '').replace('.', '').isdigit() else -99.0
    lra = float(data.get('input_lra', 0.0)) if str(data.get('input_lra', '')).replace('-', '').replace('.', '').isdigit() else 0.0

    lufs_ok = abs(i_lufs - target_lufs) <= 1.5
    tp_ok = tp <= max_tp_dbtp + 0.1
    compliant = lufs_ok and tp_ok and i_lufs > -70.0
    notes = []
    if i_lufs <= -70.0:
        notes.append('Silent')
    elif not lufs_ok:
        notes.append(f'LUFS delta {i_lufs - target_lufs:+.1f}')
    if not tp_ok:
        notes.append(f'True Peak {tp:+.1f} dBTP > {max_tp_dbtp:.1f}')
    return LoudnessAuditRow(p, round(i_lufs, 2), round(tp, 2), round(lra, 2), target_lufs, max_tp_dbtp, compliant, 'PASS' if compliant else '; '.join(notes))


def conform_media_loudness(
    source_path: str | Path,
    output_path: str | Path,
    *,
    target_lufs: float = -14.0,
    max_tp_dbtp: float = -1.0,
) -> Path:
    """Conform audio or video file cleanly to target LUFS & True Peak limit (copies video stream losslessly)."""
    src = Path(source_path)
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    af = f'loudnorm=I={target_lufs:.1f}:TP={max_tp_dbtp:.1f}:LRA=11'
    if out.suffix.lower() in {'.wav', '.flac'}:
        cmd = [ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src), '-vn', '-af', af, '-ar', '48000', str(out)]
    else:
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-c:v', 'copy', '-af', af, '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', str(out),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f'Loudness conform failed: {proc.stderr[:220]}')
    return out
