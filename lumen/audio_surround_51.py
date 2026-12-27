"""5.1 Cinema Surround Sound Panner & Multi-Channel ITU 5.1 Mastering Bus (FL, FR, FC, LFE, BL, BR)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from . import media_process as subprocess
from .media import ffmpeg_binary


SURROUND_PRESETS: tuple[tuple[str, str, float, float, float, float], ...] = (
    ('cinema_dialogue', 'Cinema Front Dialogue (Center + Subtle Room)', 0.0, 0.85, 0.72, 0.25),
    ('wide_music', 'Wide Concert Hall Surround Bed', 0.0, 0.40, 0.15, 0.45),
    ('rear_ambience', 'Immersive Rear Ambience Wrap', 0.0, -0.55, 0.05, 0.30),
    ('flyby_left_front', 'Front-Left Action Focus + Heavy Sub LFE', -0.75, 0.75, 0.15, 0.85),
    ('flyby_right_rear', 'Rear-Right Surround Cue', 0.75, -0.65, 0.05, 0.35),
)


@dataclass(frozen=True)
class Surround51Config:
    pan_x: float = 0.0            # -1.0 (Left) .. +1.0 (Right)
    pan_y: float = 0.65           # -1.0 (Rear) .. +1.0 (Front)
    center_focus: float = 0.50    # 0.0 .. 1.0 discrete center anchor (dialogue)
    lfe_send: float = 0.35        # 0.0 .. 1.0 subwoofer send (120 Hz LPF)
    lfe_cutoff_hz: float = 120.0  # 60 .. 160 Hz crossover
    target_lufs: float = -24.0    # -24 LUFS cinema / -16 streaming


def compute_51_channel_gains(cfg: Surround51Config) -> dict[str, float]:
    """Compute equal-power 6-channel ITU 5.1 gains (FL, FR, FC, LFE, BL, BR) from 2D room coordinates."""
    px = max(-1.0, min(1.0, float(cfg.pan_x)))
    py = max(-1.0, min(1.0, float(cfg.pan_y)))
    cf = max(0.0, min(1.0, float(cfg.center_focus)))
    lfe = max(0.0, min(1.0, float(cfg.lfe_send)))

    # Equal-power left/right and front/rear weights
    ang_lr = (px + 1.0) * 0.25 * math.pi
    w_l, w_r = math.cos(ang_lr), math.sin(ang_lr)
    ang_fr = (py + 1.0) * 0.25 * math.pi
    w_rear, w_front = math.cos(ang_fr), math.sin(ang_fr)

    # Center channel pulls energy from front L/R proportionally to center_focus
    fc = w_front * cf * (1.0 - abs(px) * 0.65)
    front_lr_scale = max(0.15, 1.0 - cf * 0.55)
    fl = w_front * w_l * front_lr_scale
    fr = w_front * w_r * front_lr_scale
    bl = w_rear * w_l
    br = w_rear * w_r

    return {
        'FL': round(fl, 4),
        'FR': round(fr, 4),
        'FC': round(fc, 4),
        'LFE': round(lfe, 4),
        'BL': round(bl, 4),
        'BR': round(br, 4),
    }


def render_surround_51_master(
    source_media: str | Path,
    output_path: str | Path,
    cfg: Surround51Config,
) -> Path:
    """Up-mix & pan any stereo/mono clip into genuine 6-channel ITU 5.1 WAV or AC3/MP4 master."""
    src = Path(source_media)
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    g = compute_51_channel_gains(cfg)
    cutoff = max(60.0, min(180.0, float(cfg.lfe_cutoff_hz)))

    # Build true 6-channel FFmpeg filter graph with dedicated 120 Hz LPF on LFE channel
    fc = (
        f"[0:a]aformat=channel_layouts=stereo,asplit=2[main][sub_in];"
        f"[sub_in]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f={cutoff:.1f}:poles=2,volume={g['LFE']:.4f}[lfe];"
        f"[main]pan=5.0|"
        f"FL={g['FL']:.4f}*c0+{g['FL']*0.15:.4f}*c1|"
        f"FR={g['FR']*0.15:.4f}*c0+{g['FR']:.4f}*c1|"
        f"FC={g['FC']*0.5:.4f}*c0+{g['FC']*0.5:.4f}*c1|"
        f"BL={g['BL']:.4f}*c0|"
        f"BR={g['BR']:.4f}*c1[five];"
        f"[five][lfe]join=inputs=2:channel_layout=5.1:map=0.0-FL|0.1-FR|0.2-FC|1.0-LFE|0.3-BL|0.4-BR,"
        f"loudnorm=I={float(cfg.target_lufs):.1f}:TP=-1.5:LRA=11[aout]"
    )

    ext = out.suffix.lower()
    if ext == '.wav':
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-filter_complex', fc, '-map', '[aout]',
            '-ac', '6', '-ar', '48000', '-c:a', 'pcm_s16le', str(out),
        ]
    elif ext == '.ac3':
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-filter_complex', fc, '-map', '[aout]',
            '-ac', '6', '-ar', '48000', '-c:a', 'ac3', '-b:a', '448k', str(out),
        ]
    else:
        cmd = [
            ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src), '-filter_complex', fc, '-map', '0:v?', '-map', '[aout]',
            '-c:v', 'copy', '-ac', '6', '-ar', '48000', '-c:a', 'aac', '-b:a', '384k',
            '-movflags', '+faststart', str(out),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f'5.1 surround render failed: {proc.stderr[:240]}')
    return out
