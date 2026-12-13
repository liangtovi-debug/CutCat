
import wave
from fractions import Fraction

import numpy as np
import pytest

from lumen.audio_beat import SAMPLE_RATE
from lumen.model import Media
from lumen.movie_music import MusicPulse, assess_music, fit_music, NO_FIT


def pulse_samples():
    samples=np.zeros(6*SAMPLE_RATE,dtype=np.float32)
    t=np.arange(960)/SAMPLE_RATE
    for i,at in enumerate(np.arange(.25,6,.5)):
        j=round(at*SAMPLE_RATE)
        samples[j:j+len(t)] = (.88 if i%2==0 else .40)*np.sin(2*np.pi*82*t)*np.exp(-t*35)
    return samples


def pulse_file(path):
    with wave.open(str(path),'wb') as handle:
        handle.setparams((1,2,SAMPLE_RATE,0,'NONE','not compressed'))
        handle.writeframes((pulse_samples()*32767).astype('<i2').tobytes())


def test_pulse_profile_observed_accent_and_silence_rejection():
    bpm,confidence,beats=assess_music(pulse_samples(),Fraction(30))
    assert 116<=bpm<=124 and confidence>.8
    assert len(beats)==12
    for index,(frame, strength) in enumerate(beats):
        assert abs(frame-(7.5+15*index))<=1
        assert (strength>.75) == (index%2==0)
    assert assess_music(np.zeros(50000,dtype=np.float32),30)==(0.,0.,())
    irregular=np.zeros(6*SAMPLE_RATE,dtype=np.float32)
    for start in [.17,.61,1.82,2.08,4.11,5.51]:
        off=round(start*SAMPLE_RATE)
        irregular[off:off+500]=.8*np.sin(2*np.pi*82*np.arange(500)/SAMPLE_RATE)
    assert assess_music(irregular,30)==(0.,0.,())


def test_fit_uses_accent_and_measured_frames_not_fake_grid():
    media=Media('music','absent','Music',6,has_video=False,has_audio=True)
    pulse=MusicPulse(120,.94,((43,.22),(47,1.0)),180,media,())
    got,durations=fit_music([pulse],[60,60],90,30)
    assert got is pulse and durations==(47,43)
    with pytest.raises(ValueError,match='cannot fit'):
        fit_music([pulse],[10,80],90,30)
    # No exact-length cut with 60/60 caps, but real music can fit a small trim.
    near=MusicPulse(120,.9,((57,1.0),),180,media,())
    assert fit_music([near],[60,60],120,30)[1]==(57,60)


def test_music_shot_limits_use_one_track_and_exclude_boundaries_and_duplicates():
    from lumen.movie_music import music_shot_limits
    a = MusicPulse(80, .95, ((0, .9), (15, .6), (15, .8), (30, .6),
                             (60, .6), (61, .6)), 60, None, ())
    b = MusicPulse(80, .95, ((16, .8), (34, .7), (65, .4)), 70, None, ())
    # For exact fractional fps, one second is 29 frames and two seconds is 59.
    # Different tracks and duplicate beats cannot be pooled to raise capacity.
    fps = Fraction(30000, 1001)
    assert music_shot_limits((a, b), fps, 36) == [[1, 2], [2, 3], [3, 4]]
    assert music_shot_limits((a, b), fps, 2) == [[1, 2]]
    assert music_shot_limits((a,), Fraction(30), 36) == [[1, 2], [2, 3]]


def test_fit_ignores_louder_hit_after_the_requested_end():
    fps = 60
    end = 16 * fps
    length = 24 * fps
    frames = tuple(range(16, length, 30))
    t = np.arange(SAMPLE_RATE // 25) / SAMPLE_RATE
    kick = np.sin(2 * np.pi * 82 * t) * np.exp(-35 * t)
    pcm = np.zeros(24 * SAMPLE_RATE, dtype=np.float32)
    for i, frame in enumerate(frames):
        start = round(frame * SAMPLE_RATE / fps)
        pcm[start:start + len(kick)] = (.44 if i % 4 == 0 else .32) * kick
    louder_tail = pcm.copy()
    start = round(frames[40] * SAMPLE_RATE / fps)
    louder_tail[start:start + len(kick)] = .99 * kick
    assert start > 16 * SAMPLE_RATE

    music = Media('music', 'unused', 'Fixture', 24, has_video=False, has_audio=True)
    lengths = []
    for signal in (pcm, louder_tail):
        bpm, regularity, beats = assess_music(signal, fps)
        assert bpm == pytest.approx(120) and regularity > .9
        assert tuple(frame for frame, _ in beats) == frames
        profile = MusicPulse(bpm, regularity, beats, length, music, ())
        selected, durations = fit_music([profile], [600, 600], end, fps)
        assert selected is profile
        lengths.append(durations)
    assert lengths == [(496, 464), (496, 464)]
