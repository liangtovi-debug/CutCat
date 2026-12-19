"""Deterministic FFmpeg audio and voice presets for timeline clips."""
from __future__ import annotations

AUDIO_PRESETS = {
    'clean_voice': ('Clean voice', '人声清晰', ('highpass=f=70', 'lowpass=f=16000', 'afftdn=nr=10:nf=-35', 'acompressor=threshold=-18dB:ratio=2.2:attack=8:release=80')),
    'podcast_voice': ('Podcast voice', '播客人声', ('highpass=f=80', 'lowpass=f=14500', 'acompressor=threshold=-20dB:ratio=3:attack=5:release=90', 'equalizer=f=3200:t=q:w=1:g=2')),
    'telephone': ('Telephone', '电话音', ('highpass=f=300', 'lowpass=f=3400', 'acompressor=threshold=-18dB:ratio=3')),
    'radio': ('Radio', '收音机', ('highpass=f=160', 'lowpass=f=5200', 'acompressor=threshold=-16dB:ratio=4', 'acrusher=bits=8:mix=0.18')),
    'deep_voice': ('Deep voice', '低沉男声', ('asetrate=48000*0.78', 'aresample=48000', 'atempo=1.28205128', 'bass=g=3:f=120')),
    'chipmunk': ('Chipmunk', '松鼠变声', ('asetrate=48000*1.45', 'aresample=48000', 'atempo=0.68965517', 'treble=g=2:f=4200')),
    'robot': ('Robot', '机器人', ('acrusher=bits=8:mix=0.22', 'aecho=0.8:0.88:55:0.22', 'highpass=f=120')),
    'echo': ('Echo', '回声', ('aecho=0.8:0.75:420|840:0.22|0.12',)),
    'room_reverb': ('Room reverb', '房间混响', ('aecho=0.8:0.72:90|180|270:0.16|0.10|0.06',)),
    'bass_boost': ('Bass boost', '低音增强', ('equalizer=f=110:t=q:w=1.2:g=5',)),
    'vocal_air': ('Vocal air', '人声空气感', ('equalizer=f=7000:t=q:w=1:g=4', 'highpass=f=70')),
    'mute': ('Mute', '静音', ('volume=0',)),
}

AUDIO_PRESET_ORDER = tuple(AUDIO_PRESETS)


def audio_preset_filters(name: str) -> tuple[str, ...]:
    if not isinstance(name, str) or name not in AUDIO_PRESETS:
        raise ValueError(f'Unknown audio preset: {name}')
    return AUDIO_PRESETS[name][2]
