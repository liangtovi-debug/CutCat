"""Track inserts and stereo submixes for preview, analysis and export."""
from __future__ import annotations

from dataclasses import dataclass
import math


BUSES = ('dialogue', 'music', 'effects')
MASTER = 'master'
TARGETS = (MASTER, *BUSES)


def track_key(track: int) -> str:
    return f'track:{track}'


@dataclass(frozen=True, kw_only=True)
class AudioStrip:
    output: str = MASTER
    gain_db: float = 0.
    pan: float = 0.
    bass_db: float = 0.
    mid_db: float = 0.
    treble_db: float = 0.
    denoise_db: float = 0.
    threshold_db: float = -18.
    ratio: float = 1.
    limiter: bool = False
    ceiling_db: float = -1.

    def __post_init__(self):
        if self.output not in TARGETS or type(self.limiter) is not bool:
            raise ValueError('Invalid audio routing or limiter state.')
        for value, lo, hi in (
            (self.gain_db, -96, 24), (self.pan, -1, 1), (self.bass_db, -18, 18),
            (self.mid_db, -18, 18), (self.treble_db, -18, 18), (self.denoise_db, 0, 30),
            (self.threshold_db, -48, 0), (self.ratio, 1, 20), (self.ceiling_db, -24, 0),
        ):
            if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
                raise ValueError('Audio strip setting is out of range.')

    def filters(self) -> list[str]:
        filters = []
        if self.denoise_db > 0:
            filters.append('highpass=f=80')
            filters.append(f'afftdn=nr={self.denoise_db:.12g}:nf=-32')
        if self.gain_db:
            filters.append(f'volume={self.gain_db:.12g}dB:precision=float')
        for freq, amount in ((100, self.bass_db), (1000, self.mid_db), (8000, self.treble_db)):
            if amount:
                filters.append(f'equalizer=f={freq}:t=q:w=1:g={amount:.12g}')
        if self.ratio > 1:
            filters.append(f'acompressor=threshold={self.threshold_db:.12g}dB:ratio={self.ratio:.12g}'
                           ':attack=8:release=120:link=maximum:detection=peak')
        if self.pan:
            # Stereo balance: leave center intact and attenuate the other side.
            left, right = 1 - max(0., self.pan), 1 + min(0., self.pan)
            filters.append(f'pan=stereo|c0={left:.12g}*c0|c1={right:.12g}*c1')
        if self.limiter:
            # Disable automatic makeup and compensate lookahead.
            limit = 10 ** (self.ceiling_db / 20.)
            filters.append(f'alimiter=limit={limit:.12g}:level=0:attack=5:release=80:latency=1')
        return filters


DEFAULT_STRIP = AudioStrip()


def validate_strips(strips, tracks):
    if not isinstance(strips, dict):
        raise ValueError('Invalid audio mixer settings.')
    valid = {*TARGETS, *(track_key(track) for track in tracks)}
    for key, strip in strips.items():
        if key not in valid or not isinstance(strip, AudioStrip):
            raise ValueError('Unknown audio track or bus.')
        if key in TARGETS and strip.output != MASTER:
            raise ValueError('Submix buses can only route to the master.')


def parse_strips(payload):
    if not isinstance(payload, dict) or any(not isinstance(v, dict) for v in payload.values()):
        raise ValueError('Invalid audio mixer settings.')
    return {key: AudioStrip(**value) for key, value in payload.items()}


def compile_strips(strips, clips, ordered_labels, master_gain_db, sample_count, *, prefix=0):
    """Sum each track first, then process each shared bus once after summation."""
    tracks = {f'a{i}': c.track for i, c in enumerate(clips)}
    members = {}
    for label in ordered_labels:
        members.setdefault(track_key(tracks[label]), []).append(label)
    outputs = {target: [] for target in TARGETS}
    graph = []

    def stage(labels, strip, label):
        chain = ([f'amix=inputs={len(labels)}:normalize=0:duration=longest']
                 if len(labels) > 1 else ['anull'])
        chain += strip.filters()
        graph.append(''.join(f'[{name}]' for name in labels) + ','.join(chain) + f'[{label}]')
        return label

    for i, (key, labels) in enumerate(members.items()):
        strip = strips.get(key, DEFAULT_STRIP)
        outputs[strip.output].append(stage(labels, strip, f'trackMix{i}'))
    for bus in BUSES:
        if outputs[bus]:
            outputs[MASTER].append(stage(outputs[bus], strips.get(bus, DEFAULT_STRIP), f'bus_{bus}'))
    names = ['silence', *outputs[MASTER]]
    chain = [f'amix=inputs={len(names)}:normalize=0:duration=first']
    if master_gain_db:
        chain.append(f'volume={master_gain_db:.12g}dB:precision=float')
    chain += strips.get(MASTER, DEFAULT_STRIP).filters()
    chain += [f'atrim=start_sample={prefix}:end_sample={prefix + sample_count}', 'asetpts=PTS-STARTPTS']
    graph.append(''.join(f'[{name}]' for name in names) + ','.join(chain) + '[aout]')
    return ';'.join(graph)
