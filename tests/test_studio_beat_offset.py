"""Manual timeline beats follow the audio stream as actually rendered."""
from fractions import Fraction
import subprocess
import wave

import numpy as np
import pytest

from lumen.audio_beat import detect_clip_beats
from lumen.audio_export import export_project_audio
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from test_movie_music import pulse_file


def staggered_source(tmp_path, offset):
    wav = tmp_path / 'pulses.wav'
    pulse_file(wav)
    path = tmp_path / 'staggered.mkv'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin',
                    '-itsoffset', str(max(0, -offset)), '-f', 'lavfi',
                    '-i', 'color=c=black:s=160x90:r=24:d=6',
                    '-itsoffset', str(max(0, offset)), '-i', str(wav),
                    '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'ffv1',
                    '-threads:v', '1', '-c:a', 'copy', str(path)],
                   check=True, timeout=20)
    source = probe(path)
    assert source.audio_offset == pytest.approx(offset, abs=.001)
    return source


def rendered_onsets(project, path):
    out = export_project_audio(project, path)
    with wave.open(str(out), 'rb') as handle:
        assert (handle.getframerate(), handle.getnchannels(), handle.getsampwidth()) == (48000, 2, 2)
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype='<i2').reshape(-1, 2)
    samples = np.flatnonzero(abs(pcm[:, 0].astype(np.int32)) > 1500)
    starts = samples[np.r_[True, np.diff(samples) > 12000]]
    return [float(Fraction(int(i), 48000) * project.fps) for i in starts]


@pytest.mark.parametrize('offset,rate,source_in,duration', [
    (0., (24, 1), 0, 104),
    (.5, (24, 1), 0, 104),
    (.5, (30000, 1001), 19, 104),
    (-.5, (24, 1), 10, 99),
])
def test_detected_beats_follow_audible_onsets(tmp_path, offset, rate, source_in, duration):
    source = staggered_source(tmp_path, offset)
    project = Project(fps_num=rate[0], fps_den=rate[1], width=160, height=90, media=[source])
    clip = Clip('audio', source.id, project.audio_tracks[0], 17, source_in, duration)
    project.clips.append(clip)
    project.validate()
    expected = rendered_onsets(project, tmp_path / 'mix.wav')
    actual = detect_clip_beats(project, clip).beat_frames
    # FFT onset estimates are not sample-exact. Require a tight per-pulse
    # match for audible interior beats; a clip cut may expose a partial pulse.
    interior = [at for at in expected if clip.start + 4 < at < clip.end - 4]
    assert len(interior) >= 6
    for at in interior:
        assert any(abs(frame-at) <= 2 for frame in actual), (offset, expected, actual)
    assert all(any(abs(frame-at) <= 2 for at in expected) for frame in actual), (offset, expected, actual)


def test_offset_retime_maps_once_to_output_clock(tmp_path):
    from lumen.timing import ClipTimeMap
    ff = subprocess.check_output([ffmpeg_binary(), '-hide_banner', '-filters'], text=True, timeout=5)
    if ' rubberband ' not in ff:
        pytest.skip('FFmpeg lacks Rubber Band')
    source = staggered_source(tmp_path, .5)
    project = Project(fps_num=24, fps_den=1, width=160, height=90, media=[source])
    clip = Clip('retimed', source.id, project.audio_tracks[0], 17, 0, 88,
                time_map=ClipTimeMap(Fraction(0), Fraction(132), Fraction(3, 2)))
    project.clips.append(clip)
    project.validate()
    expected = rendered_onsets(project, tmp_path / 'retimed.wav')
    beats = detect_clip_beats(project, clip)
    assert len(beats.beat_frames) == len(beats.beat_seconds) >= 8
    assert all(clip.start + round(sec * 24) == frame for frame, sec in
               zip(beats.beat_frames, beats.beat_seconds))
    assert max(min(abs(frame-at) for frame in beats.beat_frames) for at in expected) <= 2
    assert max(min(abs(frame-at) for at in expected) for frame in beats.beat_frames) <= 2


def test_clip_ending_before_delayed_audio_has_no_beats(tmp_path):
    source = staggered_source(tmp_path, .5)
    project = Project(fps_num=24, fps_den=1, width=160, height=90, media=[source])
    clip = Clip('audio', source.id, project.audio_tracks[0], 9, 0, 11)
    project.clips.append(clip)
    project.validate()
    assert detect_clip_beats(project, clip).beat_frames == ()
