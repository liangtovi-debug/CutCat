"""4-Point Perspective Screen Replacement / Phone & Monitor Mockup Compositor."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


def composite_screen_replace_rgb(
    bg_rgb_u8: np.ndarray,
    insert_rgb_u8: np.ndarray,
    quad_norm: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    feather_px: float = 2.0,
    glass_glare: float = 0.14,
) -> np.ndarray:
    """Perspective-warp ``insert_rgb_u8`` into a 4-point screen quad ``(TL, TR, BR, BL)`` with subtle glass sheen."""
    bg = np.asarray(bg_rgb_u8, dtype=np.uint8)
    ins = np.asarray(insert_rgb_u8, dtype=np.uint8)
    bh, bw = bg.shape[:2]
    ih, iw = ins.shape[:2]

    src_pts = np.array([[0, 0], [iw - 1, 0], [iw - 1, ih - 1], [0, ih - 1]], dtype=np.float32)
    dst_pts = np.array([(x * bw, y * bh) for x, y in quad_norm], dtype=np.float32)
    homog = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(ins, homog, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = np.zeros((bh, bw), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.round(dst_pts).astype(np.int32), 1.0, cv2.LINE_AA)
    if feather_px > 0.2:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=float(feather_px))

    if glass_glare > 0.01:
        yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
        diag = np.clip(1.0 - np.abs(((xx / max(1, bw)) * 0.8 + (yy / max(1, bh)) * 0.6) - 0.65) * 4.0, 0.0, 1.0)
        sheen = (diag * float(glass_glare) * 255.0)[:, :, None]
        warped = np.clip(warped.astype(np.float32) + sheen, 0, 255).astype(np.uint8)

    m3 = np.clip(mask, 0.0, 1.0)[:, :, None]
    out = bg.astype(np.float32) * (1.0 - m3) + warped.astype(np.float32) * m3
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def render_screen_replace_video(
    bg_video: str | Path,
    insert_media: str | Path,
    output_mp4: str | Path,
    quad_norm: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]],
    *,
    feather_px: float = 2.0,
    glass_glare: float = 0.14,
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Composite an insert video or still image into a 4-corner perspective screen across ``bg_video``."""
    bg_src = Path(bg_video).expanduser()
    ins_src = Path(insert_media).expanduser()
    cap_bg = cv2.VideoCapture(str(bg_src))
    if not cap_bg.isOpened():
        raise ValueError('Could not open background video for screen replacement.')
    fps = float(cap_bg.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap_bg.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap_bg.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap_bg.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    still_insert = None
    cap_ins = None
    if ins_src.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
        bgr_i = cv2.imread(str(ins_src))
        if bgr_i is None:
            cap_bg.release()
            raise ValueError('Could not read insert screen image.')
        still_insert = cv2.cvtColor(bgr_i, cv2.COLOR_BGR2RGB)
    else:
        cap_ins = cv2.VideoCapture(str(ins_src))
        if not cap_ins.isOpened():
            cap_bg.release()
            raise ValueError('Could not open insert screen video.')

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cutcat_scr_') as td:
        raw_v = Path(td) / 'screen.mp4'
        proc = subprocess.Popen([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', f'{fps:.6f}',
            '-i', 'pipe:0', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', str(raw_v),
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        idx = 0
        try:
            assert proc.stdin is not None
            while idx < total:
                if cancel is not None and cancel():
                    proc.kill()
                    raise InterruptedError('Screen replacement cancelled.')
                ok_b, bgr_b = cap_bg.read()
                if not ok_b or bgr_b is None:
                    break
                if still_insert is not None:
                    ins_rgb = still_insert
                else:
                    assert cap_ins is not None
                    ok_i, bgr_i = cap_ins.read()
                    if not ok_i or bgr_i is None:
                        cap_ins.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok_i, bgr_i = cap_ins.read()
                    ins_rgb = cv2.cvtColor(bgr_i, cv2.COLOR_BGR2RGB) if ok_i and bgr_i is not None else cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)

                comp = composite_screen_replace_rgb(
                    cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB), ins_rgb, quad_norm,
                    feather_px=feather_px, glass_glare=glass_glare,
                )
                proc.stdin.write(comp.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Screen replacement encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap_bg.release()
            if cap_ins is not None:
                cap_ins.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(bg_src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Screen replacement audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
