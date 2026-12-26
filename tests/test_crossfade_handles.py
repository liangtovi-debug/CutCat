"""Exact audio handles, even when a long picture or padded decoder hides a short stream."""
from contextlib import closing
from copy import deepcopy
from fractions import Fraction
import json
from threading import Event

import numpy as np
import pytest

from lumen.audio_crossfade import AudioCrossfade, verify_overlap_sources
from lumen.audio_export import export_project_audio
from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.range_preview import capture_range_preview, verify_range_preview
from lumen.render import RenderEngine, RenderCancelled, RenderError
from test_audio_mix import _pcm
from test_range_delivery_media import markers, run


def project(folder, samples=78000, *, codec='pcm_s16le', rate=48000, gap=False):
    p, _, _ = markers(folder)
    path = folder / 'picture.mov'
    chain = f'atrim=end_sample={samples},aresample={rate}'
    if gap:
        chain += ",asetpts=PTS+gte(N\\,4096)*1024"
    run(ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(folder/'levels.mp4'),
        '-i', str(folder/'cue.wav'), '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'copy', '-af', chain, '-c:a', codec, '-movie_timescale', '48000', str(path))
    media = probe(path)
    assert media.duration == 3 and media.has_audio
    p.media = [media]
    p.clips = [Clip('left', media.id, 0, 0, 12, 24), Clip('right', media.id, 0, 24, 8, 24)]
    p.validate()
    return p


def verify(p):
    verify_overlap_sources(p, {m.id: m for m in p.media}, check_cancel=lambda: None)


def pcm(p):
    mix = compile_audio_mix(p, {m.id: m for m in p.media})
    return np.frombuffer(_pcm(mix.inputs, mix.graph), '<f4').reshape(-1, 2)


def apply(p):
    editor = Editor(p)
    editor.add_audio_crossfade('left', 'right', 6)
    return editor.project


@pytest.mark.parametrize('codec,gap', [('pcm_s16le', False), ('aac', False), ('alac', True)])
def test_missing_one_real_sample_or_discontinuous_source(tmp_path, record_property, codec, gap):
    p = apply(project(tmp_path, 84000 if gap else 77999, codec=codec, gap=gap))
    before = deepcopy(p)
    source = str(tmp_path/'picture.mov')
    meta = json.loads(run(ffprobe_binary(), '-v', 'error', '-select_streams', 'a:0',
                          '-show_entries', 'stream=duration_ts,time_base', '-of', 'json', source))
    actual = run(ffmpeg_binary(), '-v', 'error', '-i', source, '-map', '0:a',
                 '-ac', '1', '-f', 'f32le', 'pipe:1')
    record_property('audio', json.dumps(dict(metadata=meta, samples=len(actual)//4, required=78000)))
    stream, = meta['streams']
    length = stream['duration_ts'] * Fraction(stream['time_base']) * 48000
    if gap:
        # ALAC retains this discontinuity. The MOV PCM muxer flattens it.
        assert length > 84000 and len(actual)//4 >= 84000
    else:
        assert length == 77999
        if codec == 'aac':
            assert len(actual)//4 >= 78000  # AAC fill cannot become a handle.
    with pytest.raises(ValueError, match='continuous audio'):
        verify(p)
    with pytest.raises(ValueError, match='continuous audio'):
        export_project_audio(p, tmp_path/'target.wav')
    with closing(RenderEngine(timeout=30)) as engine:
        with pytest.raises(RenderError, match='continuous audio'):
            engine.render(p, tmp_path/'target.mp4')
    assert not list(tmp_path.glob('target.*')) and p == before


@pytest.mark.parametrize('rate', [48000, 44100])
def test_exact_handles_with_picture_and_audio_only_neighbour(tmp_path, record_property, rate):
    p = project(tmp_path, 78000 if rate == 48000 else 78720, rate=rate)
    reference = pcm(p)
    p = apply(p)
    verify(p)
    before = deepcopy(p)
    path = tmp_path / 'edit.lumen'
    p.save(path)
    p = Project.load(path)
    assert p == before
    mixed = pcm(p)
    assert len(mixed) == len(reference) == 96000
    np.testing.assert_array_equal(mixed[:42000], reference[:42000])
    np.testing.assert_array_equal(mixed[54000:], reference[54000:])
    for first, last in ((22, 24), (24, 26)):
        with closing(capture_range_preview(p, first, last)) as preview:
            assert verify_range_preview(preview, p)
            streams = json.loads(run(ffprobe_binary(), '-v', 'error', '-show_entries',
                                     'stream=codec_type,duration_ts,time_base,nb_frames',
                                     '-of', 'json', str(preview.path)))['streams']
            v, a = streams
            assert int(v['nb_frames']) == 2
            assert a['duration_ts'] * Fraction(a['time_base']) * 48000 == 4000
            audio = run(ffmpeg_binary(), '-v', 'error', '-i', str(preview.path), '-map', '0:a',
                        '-ac', '2', '-f', 'f32le', 'pipe:1')
            actual = np.frombuffer(audio, '<f4').reshape(-1, 2)[:4000, 0]
            expected = mixed[2000*first:2000*last, 0]
            corr = np.corrcoef(actual, expected)[0, 1]
            record_property('decoded', json.dumps(dict(start=first, streams=streams, correlation=corr)))
            assert corr > .97 and np.corrcoef(actual, reference[2000*first:2000*last, 0])[0, 1] < corr
    assert p == before


def test_legacy_is_serial_before_explicit_conversion(tmp_path):
    p = project(tmp_path)
    p.audio_crossfades = [AudioCrossfade('serial', 0, 'left', 'right', 5)]
    raw = p.to_dict()
    assert raw['version'] < 48 and 'mode' not in raw['audio_crossfades'][0]
    path = tmp_path/'old.lumen'
    p.save(path)
    loaded = Project.load(path)
    assert loaded.to_dict() == raw and loaded.audio_crossfades[0].mode == 'legacy'
    serial = pcm(loaded)
    assert np.all(serial[48000] == 0)
    editor = Editor(loaded)
    editor.add_audio_crossfade('left', 'right', 5)
    after = deepcopy(editor.project)
    assert after.to_dict()['version'] == 48 and np.all(pcm(after)[48000] != 0)
    assert editor.undo() and editor.project == p and not editor.can_undo
    np.testing.assert_array_equal(serial, pcm(editor.project))
    assert editor.redo() and editor.project == after


def test_cancellation_and_occupied_path_preserve_existing_files(tmp_path):
    p = apply(project(tmp_path))
    before = deepcopy(p)
    with closing(RenderEngine(timeout=30)) as engine:
        dest = tmp_path/'keep.mp4'
        dest.write_bytes(b'keep')
        with pytest.raises(RenderError, match='already exists'):
            engine.render(p, dest)
        cancel = Event()
        cancel.set()
        with pytest.raises(RenderCancelled):
            engine.render(p, tmp_path/'cancel.mp4', cancel=cancel)
    assert dest.read_bytes() == b'keep' and not (tmp_path/'cancel.mp4').exists() and p == before


def test_retime_never_silently_removes_a_mix(tmp_path):
    p = apply(project(tmp_path))
    for key in ('left', 'right'):
        before = deepcopy(p)
        editor = Editor(deepcopy(p))
        with pytest.raises(ValueError, match='normal-speed|crossfade'):
            editor.set_clip_speed(key, Fraction(3, 2))
        assert editor.project == before and not editor.can_undo


def test_explicit_mode_rejects_ambiguous_fields(tmp_path):
    raw = apply(project(tmp_path)).to_dict()
    for name, value in [('track', False), ('duration_frames', 5.25), ('mode', None)]:
        damaged = deepcopy(raw)
        damaged['audio_crossfades'][0][name] = value
        with pytest.raises(ValueError):
            Project.from_dict(damaged)
    for name in ('mode', 'curve'):
        damaged = deepcopy(raw)
        del damaged['audio_crossfades'][0][name]
        with pytest.raises(ValueError):
            Project.from_dict(damaged)
    raw['version'] = 47
    with pytest.raises(ValueError):
        Project.from_dict(raw)


def test_locked_track_guard_applies_to_generic_transactions(tmp_path):
    editor = Editor(apply(project(tmp_path)))
    editor.set_track_edit_lock(0, True)
    before = deepcopy(editor.project)
    with pytest.raises(ValueError, match='Unlock the track'):
        editor._commit(lambda: editor.project.audio_crossfades.clear())
    assert editor.project == before


def test_gain_key_limit_checked_before_edit(tmp_path):
    from lumen.audio_gain import AudioGainKeyframe, MAX_AUDIO_GAIN_SAMPLE

    p = project(tmp_path)
    p.clips[1].audio_gain_keyframes = [AudioGainKeyframe(MAX_AUDIO_GAIN_SAMPLE)]
    p.validate()
    editor = Editor(p)
    before = deepcopy(p)
    with pytest.raises(ValueError, match='gain key sample'):
        editor.add_audio_crossfade('left', 'right', 6)
    assert editor.project == before and not editor.can_undo


def test_ui_preflight_rejects_stream_type_change(tmp_path):
    from lumen.ui_audio_crossfade import _verify_pair

    p = apply(project(tmp_path))
    (tmp_path/'cue.wav').replace(tmp_path/'picture.mov')
    with pytest.raises(ValueError, match='source changed'):
        _verify_pair(p, p.clips, Event())


@pytest.mark.parametrize('video', [True, False])
def test_changed_source_cannot_publish(tmp_path, monkeypatch, video):
    import lumen.audio_crossfade as crossfade

    p = apply(project(tmp_path))
    src = tmp_path/'picture.mov'
    other = tmp_path/'short.mov'
    run(ffmpeg_binary(), '-v', 'error', '-i', str(src), '-c:v', 'copy', '-c:a', 'pcm_s16le',
        '-af', 'atrim=end_sample=76000', str(other))
    original = crossfade.verify_overlap_sources

    def change_after_proof(*args, **kwargs):
        result = original(*args, **kwargs)
        other.replace(src)
        return result

    monkeypatch.setattr(crossfade, 'verify_overlap_sources', change_after_proof)
    target = tmp_path/('result.mp4' if video else 'result.wav')
    if video:
        with closing(RenderEngine(timeout=30)) as engine, pytest.raises(RenderError, match='source changed'):
            engine.render(p, target)
    else:
        with pytest.raises(ValueError, match='source changed'):
            export_project_audio(p, target)
    assert not other.exists() and not target.exists()


@pytest.mark.parametrize('offset', [-.1, .3])
def test_real_av_offsets_and_stereo_survive_crossfade(tmp_path, offset, record_property):
    from test_linked_av_split_media import split_source

    m, _, signal = split_source(tmp_path, Fraction(24), offset=offset)
    p = Project(width=256, height=144, fps_num=24, fps_den=1, media=[m], clips=[
        Clip('left', m.id, 0, 0, 12, 24), Clip('right', m.id, 0, 24, 15, 24)])
    before = pcm(p)
    p = apply(p)
    verify(p)
    raw = pcm(p)
    delta = round(offset*48000)
    expected = np.zeros((96000, 2), dtype='float64')
    expected[:54000] = signal[24000-delta:78000-delta]
    x = np.arange(12000, dtype='float64')[:, None] * np.pi/24000
    expected[42000:54000] *= np.cos(x)
    right = signal[24000-delta:78000-delta].astype('float64')
    right[:12000] *= np.sin(x)
    expected[42000:] += right
    np.testing.assert_array_equal(raw[:42000], before[:42000])
    np.testing.assert_array_equal(raw[54000:], before[54000:])
    np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-7)
    record_property('av_offset', json.dumps(dict(seconds=offset, samples=delta,
                                                 errors=np.abs(raw-expected).max(axis=0).tolist())))


@pytest.mark.parametrize('case', ['out', 'in', 'speed', 'muted', 'no_head'])
def test_incompatible_edit_is_atomic(tmp_path, case):
    p = project(tmp_path)
    if case == 'out':
        p.clips[0].fade_out = 2
    if case == 'in':
        p.clips[1].fade_in = 1
    if case == 'muted':
        p.clips[1].muted = True
    if case == 'speed':
        trial = Editor(p)
        trial.set_clip_speed('right', Fraction(3, 2))
        p = trial.project
    if case == 'no_head':
        p.clips[1].source_in = 2
    p.validate()
    before = deepcopy(p)
    editor = Editor(p)
    with pytest.raises(ValueError, match='manual fade|normal-speed|Unmute|continuous audio'):
        editor.add_audio_crossfade('left', 'right', 6)
    assert editor.project == before and not editor.can_undo


def test_do_not_guess_between_two_equally_close_cuts(tmp_path):
    from lumen.audio_crossfade import find_adjacent_audio_cut

    p = project(tmp_path)
    m = p.media[0]
    p.clips.extend([Clip('a', m.id, 2, 0, 12, 24), Clip('b', m.id, 2, 24, 8, 24)])
    p.validate()
    assert find_adjacent_audio_cut(p, 24) is None
    assert find_adjacent_audio_cut(p, 24, selected='b') == tuple(p.clips[2:])
    assert find_adjacent_audio_cut(p, 24, selected='left') == tuple(p.clips[:2])
