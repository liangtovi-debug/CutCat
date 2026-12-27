"""Animated Data Charts (Bar / Line / Ranking Race) & Travel Map Flight Route Motion Graphics."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import media_process as subprocess
from .media import ffmpeg_binary
from .rich_text import _hex_rgba, _load_font


CHART_MODES: tuple[tuple[str, str], ...] = (
    ('bar_race', 'Animated Horizontal Bar Ranking Chart'),
    ('line_growth', 'Glowing Growth Line Chart'),
    ('travel_map', 'Travel Map Geodesic Flight Route'),
)

PALETTE_HEX = ('#7C5CFF', '#38BDF8', '#34D399', '#F472B6', '#FBBF24', '#FB7185', '#60A5FA', '#A78BFA')

TRAVEL_PRESETS: tuple[tuple[str, str, tuple[tuple[str, float, float], ...]], ...] = (
    ('east_asia', 'East Asia Tour (Beijing -> Seoul -> Tokyo -> Shanghai)', (('Beijing', 116.4, 39.9), ('Seoul', 127.0, 37.6), ('Tokyo', 139.7, 35.7), ('Shanghai', 121.5, 31.2))),
    ('europe_trip', 'Europe Classic (London -> Paris -> Zurich -> Rome)', (('London', -0.1, 51.5), ('Paris', 2.3, 48.9), ('Zurich', 8.5, 47.4), ('Rome', 12.5, 41.9))),
    ('global_arc', 'Trans-Pacific (Shanghai -> Tokyo -> Los Angeles -> New York)', (('Shanghai', 121.5, 31.2), ('Tokyo', 139.7, 35.7), ('Los Angeles', -118.2, 34.0), ('New York', -74.0, 40.7))),
)


def parse_chart_rows(raw_text: str) -> list[tuple[str, float]]:
    """Parse 'Label: Value' or 'Label, Value' lines into numeric chart items."""
    rows: list[tuple[str, float]] = []
    for ln in (raw_text or '').splitlines():
        s = ln.strip()
        if not s:
            continue
        sep = ':' if ':' in s else (',' if ',' in s else None)
        if sep is None:
            continue
        lbl, val_s = s.split(sep, 1)
        try:
            v = float(val_s.strip().replace('%', '').replace(',', ''))
        except ValueError:
            continue
        rows.append((lbl.strip() or 'Item', v))
    if not rows:
        rows = [('Q1 Video', 42.0), ('Q2 Shorts', 68.0), ('Q3 Podcast', 85.0), ('Q4 Studio', 124.0)]
    return rows


def _ease_out_cubic(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - x) ** 3


def render_animated_chart_frame_rgb(
    mode: str,
    title: str,
    rows: Sequence[tuple[str, float]],
    progress_t: float,
    *,
    width: int = 1280,
    height: int = 720,
    unit_suffix: str = '',
    travel_preset: str = 'east_asia',
    accent_hex: str = '#7C5CFF',
) -> np.ndarray:
    """Render one crisp frame (progress_t in [0..1]) of an animated Bar Chart, Line Chart, or Travel Map."""
    w, h = int(width), int(height)
    img = Image.new('RGB', (w, h), (13, 16, 24))
    draw = ImageDraw.Draw(img)
    ac_r, ac_g, ac_b, _ = _hex_rgba(accent_hex)
    t = _ease_out_cubic(progress_t)

    f_title = _load_font(max(20, int(h * 0.048)), bold=True)
    f_lbl = _load_font(max(14, int(h * 0.028)), bold=True)
    f_sm = _load_font(max(12, int(h * 0.022)), bold=False)

    # Subtle background grid
    step = max(36, int(min(w, h) * 0.08))
    for gx in range(0, w, step):
        draw.line((gx, 0, gx, h), fill=(22, 27, 40), width=1)
    for gy in range(0, h, step):
        draw.line((0, gy, w, gy), fill=(22, 27, 40), width=1)

    pad = int(min(w, h) * 0.07)
    draw.text((pad, int(h * 0.055)), title or 'Data Analytics Overview', font=f_title, fill=(246, 248, 255))
    draw.line((pad, int(h * 0.135), w - pad, int(h * 0.135)), fill=(48, 56, 78), width=2)

    if mode == 'travel_map':
        stops = next((s for k, _l, s in TRAVEL_PRESETS if k == travel_preset), TRAVEL_PRESETS[0][2])
        lons = [s[1] for s in stops]
        lats = [s[2] for s in stops]
        min_lo, max_lo = min(lons), max(lons)
        min_la, max_la = min(lats), max(lats)
        span_lo = max(12.0, (max_lo - min_lo) * 1.45)
        span_la = max(8.0, (max_la - min_la) * 1.55)
        mid_lo, mid_la = (min_lo + max_lo) * 0.5, (min_la + max_la) * 0.5

        map_x0, map_y0 = pad, int(h * 0.18)
        map_x1, map_y1 = w - pad, h - pad
        draw.rounded_rectangle((map_x0, map_y0, map_x1, map_y1), radius=14, fill=(16, 22, 34), outline=(52, 64, 92), width=2)

        # Stylized coordinate graticule inside map viewport
        for i in range(1, 6):
            gx = map_x0 + int((map_x1 - map_x0) * i / 6.0)
            gy = map_y0 + int((map_y1 - map_y0) * i / 6.0)
            draw.line((gx, map_y0, gx, map_y1), fill=(28, 38, 56), width=1)
            draw.line((map_x0, gy, map_x1, gy), fill=(28, 38, 56), width=1)

        def _proj(lo: float, la: float) -> tuple[float, float]:
            nx = 0.5 + (lo - mid_lo) / span_lo
            ny = 0.5 - (la - mid_la) / span_la
            return (map_x0 + nx * (map_x1 - map_x0), map_y0 + ny * (map_y1 - map_y0))

        pts = [_proj(lo, la) for _n, lo, la in stops]
        # Build smooth curved arc segments across stops
        n_segs = max(1, len(pts) - 1)
        curve_pts: list[tuple[float, float]] = []
        sub_steps = 28
        for si in range(n_segs):
            x0, y0 = pts[si]
            x1, y1 = pts[si + 1]
            mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5 - math.hypot(x1 - x0, y1 - y0) * 0.18
            for k in range(sub_steps + (1 if si == n_segs - 1 else 0)):
                u = k / float(sub_steps)
                cx = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * mx + u ** 2 * x1
                cy = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * my + u ** 2 * y1
                curve_pts.append((cx, cy))

        draw_n = max(2, int(round(len(curve_pts) * max(0.02, progress_t))))
        active_curve = curve_pts[:draw_n]
        # Faint planned full path + bright glowing animated path
        for i in range(len(curve_pts) - 1):
            if i % 2 == 0:
                draw.line((curve_pts[i], curve_pts[i + 1]), fill=(62, 74, 102), width=2)
        for i in range(len(active_curve) - 1):
            draw.line((active_curve[i], active_curve[i + 1]), fill=(ac_r, ac_g, ac_b), width=max(4, h // 160))

        # City pins & labels
        for idx, ((name, _lo, _la), (px, py)) in enumerate(zip(stops, pts)):
            reached = progress_t >= (idx / float(max(1, len(stops) - 1))) - 0.02
            col = (56, 189, 248) if reached else (92, 104, 128)
            r = max(7, h // 90)
            if reached:
                draw.ellipse((px - r * 2, py - r * 2, px + r * 2, py + r * 2), outline=(56, 189, 248), width=2)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=col, outline=(255, 255, 255), width=2)
            draw.text((px + r + 8, py - r - 4), name, font=f_lbl, fill=(244, 248, 255) if reached else (140, 150, 175))

        # Moving traveler beacon at active tip
        hx, hy = active_curve[-1]
        hr = max(9, h // 72)
        draw.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(250, 204, 21), outline=(255, 255, 255), width=3)
        return np.asarray(img, dtype=np.uint8)

    items = list(rows)[:8]
    max_val = max(1e-3, max(abs(v) for _, v in items))

    if mode == 'line_growth':
        x0, y0 = pad + 50, int(h * 0.20)
        x1, y1 = w - pad, h - pad - 42
        draw.line((x0, y1, x1, y1), fill=(96, 108, 138), width=2)
        draw.line((x0, y0, x0, y1), fill=(96, 108, 138), width=2)
        for i in range(1, 5):
            gy = y1 - int((y1 - y0) * i / 4.0)
            draw.line((x0, gy, x1, gy), fill=(32, 38, 54), width=1)
            val_tick = max_val * i / 4.0
            draw.text((pad, gy - 8), f'{val_tick:.0f}', font=f_sm, fill=(138, 150, 178))

        n = max(2, len(items))
        pts = []
        for idx, (lbl, val) in enumerate(items):
            px = x0 + (x1 - x0) * (idx / float(max(1, n - 1)))
            py = y1 - (y1 - y0) * (max(0.0, val) / max_val) * 0.90
            pts.append((px, py, lbl, val))

        # Partial polyline up to animated progress_t
        total_segs = len(pts) - 1
        prog_seg = t * total_segs
        drawn_pts: list[tuple[float, float]] = [(pts[0][0], pts[0][1])]
        for i in range(total_segs):
            if prog_seg >= i + 1:
                drawn_pts.append((pts[i + 1][0], pts[i + 1][1]))
            elif prog_seg > i:
                u = prog_seg - i
                ix = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u
                iy = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u
                drawn_pts.append((ix, iy))
                break

        if len(drawn_pts) >= 2:
            draw.line(drawn_pts, fill=(ac_r, ac_g, ac_b), width=max(4, h // 140))
        for idx, (px, py, lbl, val) in enumerate(pts):
            draw.text((px - 24, y1 + 12), lbl[:10], font=f_sm, fill=(182, 192, 216))
            if prog_seg >= idx - 0.02:
                r = max(6, h // 100)
                draw.ellipse((px - r, py - r, px + r, py + r), fill=(56, 189, 248), outline=(255, 255, 255), width=2)
                draw.text((px - 18, py - r - 24), f'{val:g}{unit_suffix}', font=f_lbl, fill=(248, 250, 255))
        return np.asarray(img, dtype=np.uint8)

    # Default: Animated Horizontal Bar Ranking Chart
    sorted_items = sorted(items, key=lambda kv: kv[1], reverse=True)
    top_y = int(h * 0.19)
    avail_h = h - top_y - pad
    row_h = max(36, avail_h // max(1, len(sorted_items)))
    bar_h = max(18, int(row_h * 0.56))
    label_w = int(w * 0.22)
    bar_x0 = pad + label_w
    bar_max_w = max(80, w - bar_x0 - pad - int(w * 0.14))

    for idx, (lbl, val) in enumerate(sorted_items):
        # Slight staggered animation per bar
        local_t = _ease_out_cubic(min(1.0, max(0.0, (progress_t - idx * 0.06) / 0.65)))
        cur_val = val * local_t
        bw = max(6, int(round(bar_max_w * (max(0.0, cur_val) / max_val))))
        y = top_y + idx * row_h
        col_r, col_g, col_b, _ = _hex_rgba(PALETTE_HEX[idx % len(PALETTE_HEX)])
        draw.text((pad, y + (bar_h - int(h * 0.028)) // 2), lbl[:16], font=f_lbl, fill=(230, 236, 248))
        draw.rounded_rectangle((bar_x0, y, bar_x0 + bar_max_w, y + bar_h), radius=bar_h // 3, fill=(24, 29, 42))
        draw.rounded_rectangle((bar_x0, y, bar_x0 + bw, y + bar_h), radius=bar_h // 3, fill=(col_r, col_g, col_b))
        draw.text((bar_x0 + bw + 14, y + (bar_h - int(h * 0.028)) // 2), f'{cur_val:.1f}{unit_suffix}', font=f_lbl, fill=(248, 250, 255))
    return np.asarray(img, dtype=np.uint8)


def render_animated_chart_mp4(
    mode: str,
    title: str,
    rows: Sequence[tuple[str, float]],
    output_mp4: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration_sec: float = 4.0,
    unit_suffix: str = '',
    travel_preset: str = 'east_asia',
    accent_hex: str = '#7C5CFF',
) -> Path:
    """Render an animated Bar Chart, Line Chart, or Travel Map Flight Route into an H.264 MP4."""
    w = max(320, int(width) - (int(width) % 2))
    h = max(180, int(height) - (int(height) % 2))
    fps_f = max(15.0, min(60.0, float(fps)))
    dur = max(1.0, min(20.0, float(duration_sec)))
    total = max(2, int(round(dur * fps_f)))
    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps_f:.4f}',
        '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for idx in range(total):
        # Animate over first 80% of duration, hold cleanly on final 20%
        p = min(1.0, float(idx) / max(1.0, total * 0.80))
        frame = render_animated_chart_frame_rgb(
            mode, title, rows, p,
            width=w, height=h, unit_suffix=unit_suffix,
            travel_preset=travel_preset, accent_hex=accent_hex,
        )
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    _, err = proc.communicate(timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f'Animated chart/map encode failed: {err.decode("utf-8", "replace")[:200]}')
    return out_path
