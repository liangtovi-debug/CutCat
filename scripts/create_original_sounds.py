"""Regenerate CutCat's original procedural starter sounds, without downloads.

All waveforms are synthesized from sine oscillators and seeded PCG64 noise.
There are no recordings, samples, model weights, or third-party sound assets.
Run with the project's pinned NumPy environment for byte-identical output:
    python scripts/create_original_sounds.py
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 48_000
LICENSE = 'CutCat original / CC0-1.0'


@dataclass(frozen=True)
class SoundSpec:
    id: str
    name_en: str
    name_zh: str
    category: str
    tags: tuple[str, ...]
    duration: float
    peak: float = 0.4


SOUNDS = (
    SoundSpec('ui_soft_click', 'Soft click', '轻柔点击', 'ui', ('click', 'button', '点击', '按钮'), 0.10, 0.28),
    SoundSpec('ui_pop', 'Bubble pop', '气泡弹出', 'ui', ('pop', 'bubble', '气泡', '弹出'), 0.19, 0.35),
    SoundSpec('ui_toggle', 'Toggle switch', '切换开关', 'ui', ('toggle', 'switch', '切换', '开关'), 0.16, 0.30),
    SoundSpec('ui_confirm', 'Confirm tap', '确认轻音', 'ui', ('confirm', 'tap', '确认', '轻触'), 0.22, 0.32),
    SoundSpec('ui_type_tick', 'Typing tick', '键盘轻敲', 'ui', ('typing', 'keyboard', '打字', '键盘'), 0.09, 0.26),
    SoundSpec('ui_camera_snap', 'Camera shutter', '相机咔嚓', 'ui', ('camera', 'shutter', 'photo', '相机', '咔嚓'), 0.24, 0.38),
    SoundSpec('ui_coin_ding', 'Coin sparkle', '金币叮当', 'ui', ('coin', 'reward', 'variety', '金币', '叮当', '综艺'), 0.58, 0.36),
    SoundSpec('transition_air_swipe', 'Air swipe', '空气掠过', 'transitions', ('whoosh', 'swipe', '转场', '掠过'), 0.65),
    SoundSpec('transition_riser', 'Rising tension', '渐强上升', 'transitions', ('riser', 'build', '上升', '渐强'), 1.80, 0.42),
    SoundSpec('transition_reverse', 'Reverse swell', '倒吸渐起', 'transitions', ('reverse', 'swell', '倒吸', '转场'), 1.40),
    SoundSpec('transition_sparkle', 'Sparkle trail', '闪光轨迹', 'transitions', ('sparkle', 'magic', '闪光', '魔法'), 1.20, 0.38),
    SoundSpec('transition_swoosh_down', 'Falling swoosh', '下落呼啸', 'transitions', ('down', 'swoosh', '下落', '呼啸'), 0.80),
    SoundSpec('transition_whip_pan', 'Whip pan whoosh', '极速甩屏呼啸', 'transitions', ('whip', 'pan', 'amv', '甩屏', '呼啸', '转场'), 0.48, 0.44),
    SoundSpec('transition_laser_sweep', 'Laser sweep', '激光扫屏', 'transitions', ('laser', 'scifi', 'sweep', '激光', '科幻', '扫屏'), 0.72, 0.38),
    SoundSpec('transition_shutter_flash', 'Flash shutter', '闪白快门转场', 'transitions', ('flash', 'shutter', 'cut', '闪白', '快门', '转场'), 0.42, 0.40),
    SoundSpec('transition_glitch_zip', 'Glitch zip', '故障拉链转场', 'transitions', ('glitch', 'cyber', 'zip', '故障', '赛博', '转场'), 0.52, 0.40),
    SoundSpec('impact_soft_thud', 'Soft thud', '柔和闷击', 'impacts', ('thud', 'soft', '闷击', '柔和'), 0.65, 0.42),
    SoundSpec('impact_cinematic', 'Cinematic hit', '电影重击', 'impacts', ('cinematic', 'bass', '重击', '低音'), 1.60, 0.48),
    SoundSpec('impact_wood_knock', 'Wooden knock', '木质敲击', 'impacts', ('wood', 'knock', '木质', '敲击'), 0.32, 0.40),
    SoundSpec('impact_digital', 'Digital hit', '电子冲击', 'impacts', ('digital', 'glitch', '电子', '冲击'), 0.55, 0.42),
    SoundSpec('impact_rubber_bounce', 'Rubber bounce', '橡皮弹跳', 'impacts', ('bounce', 'rubber', '弹跳', '橡皮'), 0.90, 0.38),
    SoundSpec('impact_sub_drop', 'Sub bass drop', '重低音砸击', 'impacts', ('sub', 'drop', 'boom', '重低音', '卡点', '砸击'), 1.85, 0.47),
    SoundSpec('impact_sword_slash', 'Blade slash', '漫剪剑光斩', 'impacts', ('sword', 'slash', 'anime', '剑光', '漫剪', '斩击'), 0.62, 0.42),
    SoundSpec('impact_energy_burst', 'Energy burst', '能量蓄力爆发', 'impacts', ('energy', 'burst', 'boom', '能量', '爆发', '高燃'), 1.35, 0.45),
    SoundSpec('impact_heartbeat', 'Tense heartbeat', '紧张心跳', 'impacts', ('heartbeat', 'pulse', 'tense', '心跳', '紧张', '节奏'), 1.45, 0.42),
    SoundSpec('notification_chime', 'Gentle chime', '轻柔提示', 'notifications', ('chime', 'gentle', '提示', '轻柔'), 0.80, 0.34),
    SoundSpec('notification_success', 'Success melody', '成功旋律', 'notifications', ('success', 'complete', '成功', '完成'), 1.40, 0.38),
    SoundSpec('notification_warning', 'Soft warning', '温和提醒', 'notifications', ('warning', 'alert', '提醒', '警示'), 0.75, 0.34),
    SoundSpec('notification_message', 'New message', '消息到达', 'notifications', ('message', 'ping', '消息', '提示音'), 0.70, 0.32),
    SoundSpec('notification_bell', 'Glass bell', '玻璃铃声', 'notifications', ('bell', 'glass', '铃声', '玻璃'), 2.20, 0.38),
    SoundSpec('notification_buzzer', 'Variety wrong buzzer', '综艺报错嘟嘟', 'notifications', ('buzzer', 'wrong', 'comedy', '综艺', '报错', '搞笑'), 0.65, 0.36),
    SoundSpec('notification_magic_wand', 'Magic wand chime', '魔法星芒', 'notifications', ('magic', 'wand', 'fairy', '魔法', '星芒', '治愈'), 1.35, 0.36),
    SoundSpec('foley_clock_tick', 'Countdown clock tick', '时钟倒计滴答', 'foley', ('clock', 'tick', 'countdown', '时钟', '滴答', '倒计时'), 1.60, 0.34),
    SoundSpec('foley_vinyl_crackle', 'Vintage vinyl crackle', '复古黑胶底噪', 'foley', ('vinyl', 'retro', 'crackle', '黑胶', '复古', '唱片'), 4.50, 0.26),
    SoundSpec('atmosphere_breeze', 'Synthetic breeze', '合成微风', 'atmosphere', ('wind', 'breeze', '风声', '氛围'), 6.00, 0.24),
    SoundSpec('atmosphere_rain', 'Synthetic light rain', '合成细雨', 'atmosphere', ('rain', 'water', '雨声', '水滴'), 6.00, 0.24),
    SoundSpec('atmosphere_space', 'Space drone', '太空氛围', 'atmosphere', ('space', 'drone', '太空', '氛围'), 8.00, 0.27),
    SoundSpec('atmosphere_room', 'Quiet room texture', '静室底噪', 'atmosphere', ('room', 'texture', '房间', '底噪'), 6.00, 0.16),
    SoundSpec('atmosphere_ocean_waves', 'Gentle ocean waves', '海浪轻拍', 'atmosphere', ('ocean', 'waves', 'sea', '海浪', '大海', '治愈'), 6.00, 0.25),
    SoundSpec('atmosphere_cyber_hum', 'Cyber neon hum', '赛博霓虹电流', 'atmosphere', ('cyber', 'neon', 'hum', '赛博', '霓虹', '电流'), 5.00, 0.24),

)


EXTENDED_SOUNDS = (
    SoundSpec('ui_error_buzz', 'Soft error buzz', '轻柔错误提示', 'ui', ('error', 'buzz', 'ui', '错误', '提示'), 0.42, 0.30),
    SoundSpec('ui_message_pop', 'Message pop', '消息弹出', 'ui', ('message', 'pop', '消息', '弹出'), 0.28, 0.32),
    SoundSpec('ui_swipe', 'Interface swipe', '界面滑动', 'ui', ('swipe', 'interface', '界面', '滑动'), 0.30, 0.28),
    SoundSpec('transition_camera_zoom', 'Camera zoom whoosh', '镜头推拉呼啸', 'transitions', ('zoom', 'camera', 'whoosh', '推拉', '镜头'), 0.74, 0.42),
    SoundSpec('transition_light_sweep', 'Light sweep', '光扫转场', 'transitions', ('light', 'sweep', '光扫', '转场'), 0.90, 0.38),
    SoundSpec('transition_bass_whoosh', 'Bass whoosh', '低频呼啸', 'transitions', ('bass', 'whoosh', '低频', '呼啸'), 0.88, 0.46),
    SoundSpec('impact_drum_hit', 'Cinematic drum hit', '电影鼓点重击', 'impacts', ('drum', 'cinematic', '鼓点', '重击'), 1.05, 0.46),
    SoundSpec('impact_clap', 'Hand clap impact', '掌声冲击', 'impacts', ('clap', 'impact', '掌声', '冲击'), 0.62, 0.40),
    SoundSpec('impact_camera_flash', 'Camera flash impact', '闪光灯冲击', 'impacts', ('camera', 'flash', '闪光灯', '冲击'), 0.48, 0.38),
    SoundSpec('notification_level_up', 'Level up sparkle', '升级闪光', 'notifications', ('level', 'up', 'game', '升级', '游戏'), 1.10, 0.38),
    SoundSpec('notification_soft_drop', 'Soft drop', '柔和落点', 'notifications', ('drop', 'soft', '落点', '柔和'), 0.55, 0.32),
    SoundSpec('foley_paper_rustle', 'Paper rustle', '纸张翻动', 'foley', ('paper', 'rustle', '纸张', '翻动'), 1.80, 0.24),
    SoundSpec('foley_footstep_soft', 'Soft footstep', '轻脚步', 'foley', ('footstep', 'walk', '脚步', '行走'), 0.65, 0.30),
    SoundSpec('atmosphere_forest', 'Forest texture', '森林氛围', 'atmosphere', ('forest', 'birds', '森林', '自然'), 8.00, 0.22),
    SoundSpec('atmosphere_city', 'Night city texture', '夜城氛围', 'atmosphere', ('city', 'night', 'urban', '夜城', '城市'), 8.00, 0.22),
    SoundSpec('atmosphere_fire', 'Warm fire texture', '温暖篝火', 'atmosphere', ('fire', 'warm', '篝火', '温暖'), 7.00, 0.24),
)


def _smooth(values: np.ndarray, width: int) -> np.ndarray:
    """Symmetric boxcar low-pass, without a platform-dependent FFT."""
    return np.convolve(values, np.ones(width, dtype=np.float64) / width, mode='same')


def _noise(rng: np.random.Generator, count: int, width: int = 1) -> np.ndarray:
    values = rng.uniform(-1.0, 1.0, count)
    if width > 1:
        values = _smooth(_smooth(values, width), width)
    return values / max(float(np.max(np.abs(values))), 1e-12)


def _sine(t: np.ndarray, frequency: float, phase: float = 0.0) -> np.ndarray:
    return np.sin(2.0 * np.pi * frequency * t + phase)


def _chirp(t: np.ndarray, start: float, end: float, duration: float) -> np.ndarray:
    return np.sin(2.0 * np.pi * (start * t + (end - start) * t * t / (2.0 * duration)))


def _voice(t: np.ndarray, start: float, frequency: float, length: float,
           decay: float = 0.15, brightness: float = 0.18) -> np.ndarray:
    """A gently attacked, decaying harmonic note with a tapered release."""
    u = np.maximum(t - start, 0.0)
    envelope = (1.0 - np.exp(-u / 0.003)) * np.exp(-u / decay)
    envelope *= np.clip((length - u) / min(0.03, length / 3.0), 0.0, 1.0)
    envelope *= (t >= start) & (t < start + length)
    partials = _sine(u, frequency) + brightness * _sine(u, frequency * 2.0)
    return partials * envelope


def _echo(values: np.ndarray, delay: float, gain: float) -> np.ndarray:
    offset = round(delay * SAMPLE_RATE)
    result = values.copy()
    if 0 < offset < len(values):
        result[offset:] += values[:-offset] * gain
    return result


def synthesize(spec: SoundSpec) -> np.ndarray:
    """Return finite float64 mono samples before final headroom and edge shaping.

    Each ID seeds an independent stream. Adding or reordering another asset does
    not change existing sound bytes. Frequencies remain below the Nyquist limit.
    """
    seed = int.from_bytes(hashlib.sha256(spec.id.encode('ascii')).digest()[:8], 'little')
    rng = np.random.Generator(np.random.PCG64(seed))
    t = np.arange(round(spec.duration * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
    n = len(t)
    d = spec.duration
    # New catalog entries use bounded procedural families so the library can
    # grow without adding opaque third-party samples.
    if spec.id == 'ui_error_buzz':
        return (_sine(t, 220) + .35 * _sine(t, 176)) * np.exp(-t / .12) * (1 + .15 * _noise(rng, n, 4))
    if spec.id == 'ui_message_pop':
        return _voice(t, 0, 920, .16, .05) + .55 * _voice(t, .06, 1380, .16, .07)
    if spec.id == 'ui_swipe':
        return _noise(rng, n, 5) * np.sin(np.pi * t / d) ** 1.8
    if spec.id in {item.id for item in EXTENDED_SOUNDS if item.category == 'transitions'}:
        return (_chirp(t, 1600, 90, d) * .55 + _noise(rng, n, 9) * .45) * np.sin(np.pi * t / d) ** 1.25
    if spec.id in {item.id for item in EXTENDED_SOUNDS if item.category == 'impacts'}:
        return (_chirp(t, 180, 42, d) + .45 * _noise(rng, n, 5)) * np.exp(-t / max(.08, d * .25))
    if spec.id in {item.id for item in EXTENDED_SOUNDS if item.category == 'notifications'}:
        return _voice(t, 0, 660, d, .12, .08) + .6 * _voice(t, min(.12, d / 3), 990, d * .7, .16, .06)
    if spec.id == 'foley_paper_rustle':
        return (_noise(rng, n, 2) - .7 * _noise(rng, n, 14)) * (.35 + .25 * _sine(t, 1.7))
    if spec.id == 'foley_footstep_soft':
        return _noise(rng, n, 8) * np.exp(-t / .09) + .18 * _sine(t, 100) * np.exp(-t / .18)
    if spec.id == 'atmosphere_forest':
        return _noise(rng, n, 55) * .42 + _noise(rng, n, 8) * .15 + .08 * _sine(t, 2.1)
    if spec.id == 'atmosphere_city':
        return _noise(rng, n, 25) * .38 + _sine(t, 58) * .12 + _noise(rng, n, 3) * .06
    if spec.id == 'atmosphere_fire':
        return _noise(rng, n, 16) * (.35 + .18 * _sine(t, .8)) + _noise(rng, n, 2) * .06
    match spec.id:
        case 'ui_soft_click':
            return (0.7 * _sine(t, 1150) + 0.3 * _noise(rng, n, 3)) * np.exp(-t / 0.012)
        case 'ui_pop':
            return _chirp(t, 720, 120, d) * np.exp(-t / 0.040)
        case 'ui_toggle':
            return _voice(t, 0, 480, 0.07, 0.018) + 0.8 * _voice(t, 0.065, 790, 0.09, 0.025)
        case 'ui_confirm':
            return _voice(t, 0, 1046.5, d, 0.045) + 0.35 * _voice(t, 0.035, 1568, d - 0.035, 0.045)
        case 'ui_type_tick':
            return (_noise(rng, n, 2) * 0.65 + _sine(t, 1950) * 0.35) * np.exp(-t / 0.006)
        case 'ui_camera_snap':
            click1 = (_noise(rng, n, 2) * 0.75 + _sine(t, 2600) * 0.25) * np.exp(-t / 0.008)
            u2 = np.maximum(t - 0.055, 0.0)
            click2 = (_noise(rng, n, 3) * 0.6 + _sine(u2, 1850) * 0.4) * np.exp(-u2 / 0.014) * (t >= 0.055)
            return click1 + 0.85 * click2
        case 'ui_coin_ding':
            return _voice(t, 0.0, 987.77, 0.16, 0.05, 0.12) + _voice(t, 0.095, 1318.51, d - 0.095, 0.17, 0.15)
        case 'transition_air_swipe':
            air = _noise(rng, n, 7) - 0.7 * _noise(rng, n, 55)
            return air * np.sin(np.pi * t / d) ** 2 * (0.7 + 0.3 * t / d)
        case 'transition_riser':
            body = 0.45 * _chirp(t, 90, 1200, d) + 0.55 * _noise(rng, n, 9)
            return body * (t / d) ** 1.4 * (0.85 + 0.15 * _sine(t, 9))
        case 'transition_reverse':
            body = _sine(t, 294) + 0.42 * _sine(t, 440) + 0.2 * _noise(rng, n, 35)
            return body * np.exp((t - d) / 0.25)
        case 'transition_sparkle':
            result = np.zeros(n)
            for index, frequency in enumerate((1046.5, 1318.5, 1568, 2093, 2637, 3136)):
                result += _voice(t, index * 0.105, frequency, 0.55, 0.13, 0.06) * (1 - index * 0.07)
            return _echo(result, 0.14, 0.22)
        case 'transition_swoosh_down':
            return (_chirp(t, 950, 65, d) * 0.5 + _noise(rng, n, 13) * 0.5) * np.sin(np.pi * t / d) ** 1.5
        case 'transition_whip_pan':
            air = _noise(rng, n, 4) - 0.65 * _noise(rng, n, 32)
            env = np.sin(np.pi * t / d) ** 1.8 * np.exp(-((t - d * 0.45) / (d * 0.24)) ** 2)
            return (0.68 * air + 0.32 * _chirp(t, 1250, 110, d)) * env
        case 'transition_laser_sweep':
            beam = _chirp(t, 2600, 140, d) * 0.65 + _chirp(t, 1300, 70, d) * 0.35
            return beam * np.sin(np.pi * t / d) ** 1.2 * (0.75 + 0.25 * _sine(t, 24))
        case 'transition_shutter_flash':
            snap = (_noise(rng, n, 2) * 0.8 + _sine(t, 2400) * 0.2) * np.exp(-t / 0.015)
            shimmer = (_sine(t, 1760) + 0.5 * _sine(t, 2640)) * np.exp(-t / 0.11)
            return snap + 0.45 * shimmer
        case 'transition_glitch_zip':
            carrier = _chirp(t, 180, 1950, d) * (0.5 + 0.5 * np.sign(_sine(t, 38)))
            grit = _noise(rng, n, 3) * (0.5 + 0.5 * _sine(t, 52))
            return (0.55 * carrier + 0.45 * grit) * np.sin(np.pi * t / d) ** 1.4
        case 'impact_soft_thud':
            return (_chirp(t, 130, 45, d) + 0.2 * _noise(rng, n, 40)) * np.exp(-t / 0.10)
        case 'impact_cinematic':
            bass = _sine(t, 48) + 0.6 * _sine(t, 73) + 0.2 * _sine(t, 110)
            return bass * np.exp(-t / 0.30) + _noise(rng, n, 8) * np.exp(-t / 0.05) * 0.5
        case 'impact_wood_knock':
            return (0.6 * _sine(t, 580) + 0.25 * _sine(t, 973) + 0.15 * _noise(rng, n, 3)) * np.exp(-t / 0.028)
        case 'impact_digital':
            body = _sine(t, 145) * _sine(t, 580) + 0.2 * _chirp(t, 1600, 190, d)
            return body * np.exp(-t / 0.10) * (0.6 + 0.4 * _sine(t, 27) ** 2)
        case 'impact_rubber_bounce':
            result = np.zeros(n)
            for start, frequency, gain in ((0.0, 180, 1.0), (0.30, 225, 0.65), (0.52, 285, 0.40), (0.69, 360, 0.23)):
                u = np.maximum(t - start, 0.0)
                result += gain * _chirp(u, frequency * 1.5, frequency * 0.4, 0.22) * np.exp(-u / 0.04) * (t >= start) * (1 - np.exp(-u / 0.003))
            return result
        case 'impact_sub_drop':
            sub = _chirp(t, 96, 32, d) * np.exp(-t / 0.65)
            punch = _chirp(t, 240, 58, 0.14) * np.exp(-t / 0.045)
            return 0.72 * sub + 0.28 * punch + 0.18 * _noise(rng, n, 6) * np.exp(-t / 0.035)
        case 'impact_sword_slash':
            edge = (_noise(rng, n, 2) - 0.8 * _noise(rng, n, 18)) * np.exp(-((t - 0.10) / 0.08) ** 2)
            ring = (_sine(t, 2340) + 0.65 * _sine(t, 3680) + 0.35 * _sine(t, 5120)) * np.exp(-t / 0.16)
            return 0.55 * edge + 0.45 * ring
        case 'impact_energy_burst':
            riser = (_chirp(t, 140, 1100, 0.42) + 0.35 * _noise(rng, n, 7)) * (t < 0.42) * np.clip(t / 0.42, 0.0, 1.0) ** 1.6
            u = np.maximum(t - 0.42, 0.0)
            boom = (_chirp(u, 150, 38, d - 0.42) + 0.4 * _noise(rng, n, 9) * np.exp(-u / 0.12)) * np.exp(-u / 0.30) * (t >= 0.42)
            return 0.55 * riser + 0.90 * boom
        case 'impact_heartbeat':
            result = np.zeros(n)
            for beat in (0.04, 0.24, 0.76, 0.96):
                u = np.maximum(t - beat, 0.0)
                amp = 1.0 if beat in (0.04, 0.76) else 0.72
                result += amp * (_chirp(u, 88, 38, 0.18) + 0.25 * _sine(u, 52)) * np.exp(-u / 0.055) * (t >= beat) * (1 - np.exp(-u / 0.006))
            return result
        case 'notification_chime':
            return _voice(t, 0, 880, d, 0.16, 0.05) + 0.50 * _voice(t, 0.10, 1320, d - 0.10, 0.20, 0.05)
        case 'notification_success':
            result = np.zeros(n)
            for start, frequency in ((0.0, 523.25), (0.16, 659.25), (0.32, 783.99), (0.52, 1046.5)):
                result += _voice(t, start, frequency, min(0.8, d - start), 0.20, 0.12)
            return _echo(result, 0.11, 0.13)
        case 'notification_warning':
            return _voice(t, 0, 440, 0.28, 0.09, 0.05) + _voice(t, 0.32, 392, 0.36, 0.12, 0.05)
        case 'notification_message':
            return _voice(t, 0, 1174.66, 0.35, 0.08, 0.05) + 0.8 * _voice(t, 0.13, 1567.98, 0.56, 0.13, 0.04)
        case 'notification_bell':
            result = np.zeros(n)
            for ratio, gain, decay in ((1.0, 1.0, 0.55), (2.756, 0.35, 0.25), (5.404, 0.12, 0.12)):
                result += gain * _voice(t, 0, 660 * ratio, d, decay, 0.0)
            return result
        case 'notification_buzzer':
            b1 = (_sine(t, 165) + 0.55 * _sine(t, 330) + 0.35 * _sine(t, 495)) * ((t >= 0.02) & (t < 0.26))
            b2 = (_sine(t, 138) + 0.55 * _sine(t, 276) + 0.35 * _sine(t, 414)) * ((t >= 0.32) & (t < 0.62))
            return _smooth(b1 + b2, 24)
        case 'notification_magic_wand':
            result = np.zeros(n)
            for idx, freq in enumerate((1318.5, 1568.0, 1975.5, 2349.3, 2637.0, 3136.0, 3520.0)):
                result += _voice(t, idx * 0.075, freq, min(0.75, d - idx * 0.075), 0.18, 0.08) * (1.0 - idx * 0.06)
            return _echo(result, 0.12, 0.24)
        case 'foley_clock_tick':
            result = np.zeros(n)
            for idx, start in enumerate((0.05, 0.45, 0.85, 1.25)):
                freq = 1620.0 if idx % 2 == 0 else 1280.0
                u = np.maximum(t - start, 0.0)
                tick = (0.65 * _sine(u, freq) + 0.35 * _noise(rng, n, 2)) * np.exp(-u / 0.008) * (t >= start)
                result += tick
            return result
        case 'foley_vinyl_crackle':
            hiss = _noise(rng, n, 12) * 0.16 + _noise(rng, n, 120) * 0.22
            result = hiss.copy()
            for start, gain in zip(rng.uniform(0.05, d - 0.05, 65), rng.uniform(0.2, 0.9, 65)):
                idx = min(n - 1, round(float(start) * SAMPLE_RATE))
                span = min(48, n - idx)
                result[idx:idx + span] += gain * _noise(rng, span, 2) * np.exp(-np.arange(span) / 8.0)
            return result
        case 'atmosphere_breeze':
            air = _noise(rng, n, 85) + 0.18 * _noise(rng, n, 13)
            return air * (0.58 + 0.22 * _sine(t, 0.23) + 0.12 * _sine(t, 0.61, 1.2))
        case 'atmosphere_rain':
            noise = _noise(rng, n)
            result = (noise - _smooth(noise, 35)) * 0.13
            for start, frequency, gain in zip(rng.uniform(0.05, d - 0.15, 52), rng.uniform(1800, 4800, 52), rng.uniform(0.08, 0.3, 52)):
                result += gain * _voice(t, float(start), float(frequency), 0.11, 0.009, 0.0)
            return result * (0.8 + 0.2 * _sine(t, 0.17))
        case 'atmosphere_space':
            drone = _sine(t, 110) + 0.45 * _sine(t, 164.81) + 0.25 * _sine(t, 220.7)
            shimmer = _sine(t, 440.5) * (0.5 + 0.5 * _sine(t, 0.19))
            return drone * (0.65 + 0.12 * _sine(t, 0.13)) + 0.12 * shimmer + 0.12 * _noise(rng, n, 150)
        case 'atmosphere_room':
            return _noise(rng, n, 27) * 0.45 + _noise(rng, n, 200) * 0.35 + 0.08 * _sine(t, 120) + 0.025 * _sine(t, 240)
        case 'atmosphere_ocean_waves':
            surf = _noise(rng, n, 38) * 0.7 + _noise(rng, n, 140) * 0.3
            swell = 0.45 + 0.40 * (0.5 + 0.5 * _sine(t, 0.22, -0.8)) ** 1.8 + 0.15 * _sine(t, 0.47, 0.4)
            return surf * swell
        case 'atmosphere_cyber_hum':
            hum = _sine(t, 60) * 0.5 + _sine(t, 120) * 0.32 + _sine(t, 180.4) * 0.18 + _sine(t, 360.8) * 0.09
            buzz = (_noise(rng, n, 6) - _noise(rng, n, 40)) * 0.16 * (0.7 + 0.3 * _sine(t, 1.8))
            return hum * (0.85 + 0.15 * _sine(t, 0.35)) + buzz
        case _:
            raise ValueError(f'Unknown sound recipe: {spec.id}')


def pcm16(spec: SoundSpec) -> np.ndarray:
    """Remove DC, taper both ends, reserve headroom, quantize little-endian PCM."""
    values = synthesize(spec)
    if values.ndim != 1 or len(values) != round(spec.duration * SAMPLE_RATE) or not np.isfinite(values).all():
        raise ValueError(f'Invalid synthesized samples: {spec.id}')
    values = values - np.mean(values)
    fade_seconds = 0.25 if spec.category == 'atmosphere' else 0.008
    count = min(round(SAMPLE_RATE * fade_seconds), len(values) // 2)
    fade = np.sin(np.linspace(0.0, np.pi / 2.0, count)) ** 2
    values[:count] *= fade
    values[-count:] *= fade[::-1]
    maximum = float(np.max(np.abs(values)))
    if not maximum > 0.0 or not 0.0 < spec.peak <= 0.5:
        raise ValueError(f'Invalid peak: {spec.id}')
    values *= spec.peak / maximum
    # Signed 16-bit full scale is 32768; never approach clipping or hard-limit.
    return np.rint(values * 32768.0).astype('<i2')


def generate(destination: Path) -> tuple[Path, ...]:
    """Write 24 WAVs and the v1 catalogue; leave unrelated files untouched."""
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    paths = []
    for spec in SOUNDS:
        samples = pcm16(spec)
        path = destination / f'{spec.id}.wav'
        with wave.open(str(path), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            output.writeframes(samples.tobytes())
        peak = float(np.max(np.abs(samples.astype(np.float64)))) / 32768.0
        entries.append({
            'id': spec.id, 'name_en': spec.name_en, 'name_zh': spec.name_zh,
            'category': spec.category, 'tags': list(spec.tags), 'file': path.name,
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'sample_rate': SAMPLE_RATE, 'sample_count': len(samples),
            'peak_dbfs': round(20.0 * math.log10(peak), 6),
            'license': LICENSE, 'origin': 'procedural',
        })
        paths.append(path)
    catalog = destination / 'catalog.json'
    catalog.write_text(json.dumps({'version': 1, 'sounds': entries}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    return (*paths, catalog)


def generate_extended(destination: Path) -> tuple[Path, ...]:
    """Write the optional extended procedural pack without touching the base catalog."""
    destination.mkdir(parents=True, exist_ok=True)
    entries = []
    paths = []
    for spec in EXTENDED_SOUNDS:
        samples = pcm16(spec)
        path = destination / f'{spec.id}.wav'
        with wave.open(str(path), 'wb') as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(SAMPLE_RATE)
            output.writeframes(samples.tobytes())
        raw = path.read_bytes()
        peak = float(np.max(np.abs(samples.astype(np.float64) / 32768.0)))
        entries.append({
            'id': spec.id, 'name_en': spec.name_en, 'name_zh': spec.name_zh,
            'category': spec.category, 'tags': list(spec.tags), 'file': path.name,
            'sha256': hashlib.sha256(raw).hexdigest(), 'sample_rate': SAMPLE_RATE,
            'sample_count': len(samples), 'peak_dbfs': 20 * math.log10(max(peak, 1 / 32768)),
            'license': LICENSE, 'origin': 'procedural',
        })
        paths.append(path)
    catalog = destination / 'extended_catalog.json'
    catalog.write_text(json.dumps({'version': 1, 'sounds': entries}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    return (*paths, catalog)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'lumen' / 'assets' / 'sounds')
    args = parser.parse_args()
    for path in generate(args.output):
        print(path)


if __name__ == '__main__':
    main()
