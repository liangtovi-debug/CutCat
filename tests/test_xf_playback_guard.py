"""Keep raw playback shortcuts, analysis and single-clip proofs sound at audio cuts."""
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from lumen import audio_analysis, audio_crossfade, gpu_playback, live_stream, source_playback
from lumen.audio_crossfade import AudioCrossfade
from lumen.clip_audio_translation import local_audio_contract
from lumen.media import ffmpeg_available
from lumen.model import Clip, Media, Project
from test_audio_mix import _pcm, pcm_source

requires_tools = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def timeline(count=2):
    media = [Media(str(i), f'input-{i}.mp4', f'input-{i}', 4., 160, 90, has_audio=True,
                   color_range='tv', color_space='bt709', color_transfer='bt709', color_primaries='bt709')
             for i in range(count)]
    clips = [Clip(f'c{i}', m.id, 0, i * 30, 30, 30) for i, m in enumerate(media)]
    return Project(width=160, height=90, fps_num=30, fps_den=1, media=media, clips=clips)


def transition(mode):
    return AudioCrossfade('xf', 0, 'c0', 'c1', 9, 'qsin', mode=mode)


@pytest.mark.parametrize('mode', ['legacy', 'overlap'])
def test_raw_proxy_cannot_bypass_audio_edits_but_scrub_is_picture_only(mode):
    p = timeline()
    assert source_playback.quick_bounds(p, 0) == (0, 60)
    p.audio_crossfades = [transition(mode)]
    assert source_playback.quick_bounds(p, 0) == (0, 0)
    assert source_playback.quick_frame_available(p, 30)
    assert source_playback.quick_bounds(p, 30) == (0, 0)


@pytest.mark.parametrize('mode', ['legacy', 'overlap'])
def test_music_proxy_cannot_replace_mixed_audio(mode):
    p = timeline()
    p.clips.append(Clip('bed', '0', 2, 0, 0, 60))
    assert source_playback.music_proxy_bounds(p, 0) == (0, 60)
    p.audio_crossfades = [transition(mode)]
    assert source_playback.music_proxy_bounds(p, 0) == (0, 0)
    assert source_playback.music_proxy_bounds(p, 30) == (0, 0)


def test_layer_proxy_cannot_drop_just_out_of_window_audio():
    p = timeline()
    p.clips.append(Clip('top', '0', 1, 0, 0, 60))
    for start, stop in [(20, 30), (30, 40)]:
        p.audio_crossfades = [transition('legacy')]
        assert len(gpu_playback.window_layers(p, start, stop)) == 2
        p.audio_crossfades = [transition('overlap')]
        assert not gpu_playback.window_layers(p, start, stop)


def test_live_overlap_keeps_full_soundtrack_and_pre_cut_dependencies():
    p = timeline(5)
    assert live_stream._windowed(p)
    p.audio_crossfades = [transition('legacy')]
    assert live_stream._windowed(p)
    p.audio_crossfades = [transition('overlap')]
    assert live_stream.supports(p, 30)
    assert not live_stream._windowed(p)


@pytest.mark.parametrize('mode', ['legacy', 'overlap'])
def test_crossfade_invalidates_analysis_when_clips_did_not_change(mode, tmp_path):
    p = timeline()
    for item in p.media:
        path = tmp_path.resolve() / item.path
        path.write_bytes(b'file state only')
        item.path = str(path)
    gui = audio_analysis.audio_settings_fingerprint
    worker = audio_analysis.audio_context_fingerprint
    before = gui(p)
    prior = SimpleNamespace(context_fingerprint=worker(p))
    xf = transition(mode)
    p.audio_crossfades = [xf]
    changed = gui(p)
    assert before != changed
    assert not audio_analysis.result_is_current(p, prior)
    current = SimpleNamespace(context_fingerprint=worker(p))
    for variant in (replace(xf, duration_frames=8), replace(xf, curve='tri'),
                    replace(xf, mode='legacy' if mode == 'overlap' else 'overlap')):
        p.audio_crossfades = [variant]
        assert gui(p) != changed
        assert not audio_analysis.result_is_current(p, current)
    p.audio_crossfades.clear()
    assert gui(p) == before
    assert audio_analysis.result_is_current(p, prior)


def test_single_clip_contract_cannot_prove_a_joint_edit():
    p = timeline(3)
    def proof(i):
        return local_audio_contract(p.clips[i], p, operation='Ripple delete')
    plain = [proof(i) for i in range(3)]
    p.audio_crossfades = [transition('legacy')]
    assert proof(0) != plain[0] and proof(1) != plain[1]
    p.audio_crossfades = [transition('overlap')]
    assert proof(2) == plain[2]
    for i in (0, 1):
        with pytest.raises(ValueError, match='audio crossfade'):
            proof(i)


@pytest.mark.parametrize('mode', ['legacy', 'overlap'])
def test_clipboard_rejects_orphaned_endpoint_and_keeps_unrelated_copies(mode):
    from lumen.clip_copy_paste import _snapshot, prepare_clip_copy
    from lumen.model import Editor

    p = timeline(3)
    p.audio_crossfades = [transition(mode)]
    editor = Editor(p)
    before = editor.project.to_dict()
    request = prepare_clip_copy(editor, ('c2',))
    snapshot = _snapshot(request)
    assert not snapshot.audio_crossfades and snapshot.clips == [p.clips[2]]
    for ids in [('c0',), ('c1',), ('c0', 'c1')]:
        with pytest.raises(ValueError, match='audio crossfade endpoint'):
            prepare_clip_copy(editor, ids)
    assert editor.project.to_dict() == before and not editor.can_undo


@pytest.fixture
def edited(pcm_source):
    p = Project(width=160, height=90, fps_num=30, fps_den=1, media=[pcm_source], clips=[
        Clip('c0', pcm_source.id, 2, 0, 15, 30),
        Clip('c1', pcm_source.id, 2, 30, 60, 30),
    ])
    p.audio_crossfades = [replace(transition('overlap'), track=2, duration_frames=6)]
    p.validate()
    return p


@requires_tools
def test_analysis_checks_private_snapshot_before_publishing_measured_mix(edited, monkeypatch):
    checks = []
    verify = audio_crossfade.verify_overlap_sources

    def observe(project, media, *, check_cancel):
        snapshot = Path(media[edited.media[0].id].path)
        assert snapshot.is_file() and snapshot != Path(edited.media[0].path)
        verify(project, media, check_cancel=check_cancel)
        checks.append(snapshot)

    monkeypatch.setattr(audio_crossfade, 'verify_overlap_sources', observe)
    measured = audio_analysis.analyze_audio(edited)
    assert len(checks) == 1 and not checks[0].exists()
    # The first-channel handoff produces peaks well above a single .39
    # source. The second-channel marker away from the cut is unchanged.
    assert measured.sample_count == 96000 and audio_analysis.result_is_current(edited, measured)
    assert .55 < measured.sample_peaks[0] < .65
    assert measured.sample_peaks[1] == pytest.approx(.8, abs=1e-7)
    edited.audio_crossfades.clear()
    assert not audio_analysis.result_is_current(edited, measured)


@requires_tools
@pytest.mark.parametrize('cancelled', [False, True])
def test_analysis_handle_rejection_or_cancellation_cannot_publish(edited, monkeypatch, cancelled):
    cancel = Event()
    snapshots = []

    def stop(project, media, *, check_cancel):
        snapshots.append(Path(media[edited.media[0].id].path))
        if cancelled:
            cancel.set()
            check_cancel()
        raise ValueError('Insufficient audio handles')

    monkeypatch.setattr(audio_crossfade, 'verify_overlap_sources', stop)
    expected = audio_analysis.AudioAnalysisCancelled if cancelled else audio_analysis.AudioAnalysisError
    with pytest.raises(expected, match='cancelled' if cancelled else 'Insufficient audio handles'):
        audio_analysis.analyze_audio(edited, cancel=cancel)
    assert len(snapshots) == 1 and not snapshots[0].exists()


@requires_tools
def test_live_worker_verifies_before_reading_pcm_and_seeks_through_overlap(edited, monkeypatch):
    import numpy as np
    from lumen.range_preview import _guard

    stream = live_stream.Stream(edited, 30, SimpleNamespace(media_proofs={}))
    deps = gpu_playback._identities(edited, 0, stream.end)
    guard = _guard(stream.cancel, 20)
    with live_stream._soundtrack(stream, deps, '', guard) as output:
        samples = np.frombuffer(output.read(4 * stream.samples), '<i2').reshape(-1, 2)
    assert len(samples) == stream.samples == 48000
    # Two equal-phase 440 Hz signals add and two opposite-phase 997 Hz
    # signals almost cancel. Neither a serial fade nor a raw cut can do both.
    assert np.max(np.abs(samples[:100, 0])) > 15000
    assert np.max(np.abs(samples[:100, 1])) < 180
    plan = live_stream.compile_audio_mix(edited, {m.id: m for m in edited.media})
    mixed = np.frombuffer(_pcm(plan.inputs, plan.graph), '<f4').reshape(-1, 2)
    assert mixed.shape == (96000, 2)
    t = np.arange(100) / 48000
    phase = np.pi / 4 + np.arange(100) * np.pi / 19200
    expected = np.column_stack((
        .39 * np.sin(2*np.pi*440*t) * (np.sin(phase) + np.cos(phase)),
        .23 * np.sin(2*np.pi*997*t) * (np.sin(phase) - np.cos(phase)),
    ))
    np.testing.assert_allclose(mixed[48000:48100], expected, rtol=0, atol=1e-7)

    def reject(project, media, *, check_cancel):
        assert media[edited.media[0].id].path == edited.media[0].path
        check_cancel()
        raise ValueError('Insufficient audio handles')

    monkeypatch.setattr(audio_crossfade, 'verify_overlap_sources', reject)
    with pytest.raises(ValueError, match='Insufficient audio handles'):
        with live_stream._soundtrack(stream, deps, '', guard):
            pytest.fail('An unverified handle reached playback')
