"""Smart Action Motion-Freeze Ghost Clone Trail VFX (Sports / Dance / Music Video Multi-Exposure)."""
from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_binary


def render_ghost_clone_trail_video(
    source_video: str | Path,
    output_mp4: str | Path,
    *,
    clone_interval: int = 8,
    max_clones: int = 5,
    clone_opacity: float = 0.55,
    motion_threshold: float = 18.0,
    max_frames: int = 450,
    cancel=None,
    progress=None,
) -> Path:
    """Stamp translucent frozen silhouettes of moving subjects at intervals across ``source_video``."""
    src = Path(source_video).expanduser()
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError('Could not open video for ghost clone trail.')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames), int(max_frames))

    interval = max(2, min(45, int(clone_interval)))
    keep_n = max(1, min(12, int(max_clones)))
    opac = max(0.15, min(0.95, float(clone_opacity)))
    thr = max(5.0, min(60.0, float(motion_threshold)))

    out_path = Path(output_mp4).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clones: list[tuple[np.ndarray, np.ndarray]] = []  # (rgb_f32, mask_f32)
    bg_ema: np.ndarray | None = None

    with tempfile.TemporaryDirectory(prefix='cutcat_clone_') as td:
        raw_v = Path(td) / 'clone.mp4'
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
                    raise InterruptedError('Ghost clone render cancelled.')
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                if bg_ema is None:
                    bg_ema = rgb.copy()
                else:
                    bg_ema = bg_ema * 0.92 + rgb * 0.08

                diff = np.mean(np.abs(rgb - bg_ema), axis=2)
                fg_mask = np.clip((diff - thr) / max(8.0, thr * 0.8), 0.0, 1.0)
                fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=2.2)[:, :, None]

                if idx > 0 and idx % interval == 0 and float(np.mean(fg_mask)) > 0.005:
                    clones.append((rgb.copy(), fg_mask.copy()))
                    if len(clones) > keep_n:
                        clones.pop(0)

                comp = rgb.copy()
                n_cl = len(clones)
                for c_i, (c_rgb, c_mask) in enumerate(clones):
                    # Older clones fade smoothly while newest stays bolder
                    age_w = ((c_i + 1) / max(1, n_cl)) * opac
                    a = c_mask * age_w * (1.0 - fg_mask * 0.75)
                    comp = comp * (1.0 - a) + c_rgb * a

                out_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)
                proc.stdin.write(out_u8.tobytes())
                idx += 1
                if progress and total > 0:
                    progress(0.85 * idx / total)
            proc.stdin.close()
            _, err = proc.communicate(timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f'Ghost clone encode failed: {err.decode("utf-8", "replace")[:200]}')
        finally:
            cap.release()
        mux = subprocess.run([
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(raw_v), '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(out_path),
        ], capture_output=True, text=True, timeout=60)
        if mux.returncode != 0:
            raise RuntimeError(f'Ghost clone audio mux failed: {mux.stderr[:200]}')
        if progress:
            progress(1.0)
    return out_path
