"""Real Media Bin picture substitutions must never supply monitor audio."""
from dataclasses import replace
from pathlib import Path
import subprocess
from threading import Event

import numpy as np
import pytest

from lumen import source_playback as playback
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Project
from lumen.proxy_media import ProxyMediaStore
from lumen.range_preview import RangePreviewError


def _media(path, color, tone, *, offset=0., seconds=2, fps=30, size='160x96'):
    args = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
            '-f', 'lavfi', '-i', f'color={color}:size={size}:rate={fps}:duration={seconds}']
    if tone is not None:
        sound = (f'sine=frequency={tone}:sample_rate=48000:duration={seconds-offset}'
                 if tone else f'anullsrc=r=48000:cl=stereo:d={seconds-offset}')
        args += ['-itsoffset', str(offset), '-f', 'lavfi', '-i', sound, '-ac', '2', '-c:a', 'pcm_s16le']
    args += ['-c:v', 'libx264', '-preset', 'ultrafast', '-threads:v', '1', '-pix_fmt', 'yuv420p',
             '-vf', 'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
             '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
             '-color_trc', 'bt709', str(path)]
    subprocess.run(args, check=True, timeout=15)
    return path


def _pcm(snapshot):
    data = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                                    '-i', str(snapshot.path), '-vn', '-ac', '1', '-ar', '48000',
                                    '-f', 's16le', 'pipe:1'], timeout=20)
    return np.frombuffer(data, '<i2')


def _color(snapshot, channel, *, offset=0.):
    data = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1',
                                    '-ss', str(offset), '-i', str(snapshot.path), '-an', '-frames:v', '1',
                                    '-vf', 'scale=8:8', '-pix_fmt', 'rgb24', '-threads:v', '1',
                                    '-f', 'rawvideo', 'pipe:1'], timeout=15)
    pixel = np.frombuffer(data, np.uint8).reshape(8, 8, 3)[4, 4]
    assert pixel[channel] > 160 and pixel.argmax() == channel


def _project(path, duration=60):
    video = probe(path)
    p = Project(width=160, height=96, media=[video], clips=[Clip('v', video.id, 0, 0, 0, duration)])
    p.validate()
    return p


def _attach(project, path):
    root = Path(project.media[0].path).parent / 'bin'
    store = ProxyMediaStore(root)
    store.register(project.media[0].path, path, width=80, height=48)
    project._monitor_proxy_root = root
    return store


@pytest.mark.parametrize('proxy_tone', [None, 0, 1200], ids=['video-only', 'silent-track', 'different-track'])
def test_proxy_video_has_original_audio_and_offset_including_next_unproxied_cut(tmp_path, proxy_tone):
    original = _media(tmp_path/'original.mov', 'red', 440, offset=.15)
    other = probe(_media(tmp_path/'other.mov', 'lime', 660))
    proxy = _media(tmp_path/'proxy.mov', 'blue', proxy_tone, size='80x48')
    p = _project(original, 30)
    assert p.media[0].audio_offset == pytest.approx(.15, abs=.001)
    p.media.append(other)
    p.clips.append(Clip('v2', other.id, 0, 30, 9, 30))
    p.validate()
    before = p.to_dict()
    reference = playback.capture_source_playback(p, 0, 60)
    _attach(p, proxy)
    candidate = playback.capture_source_playback(p, 0, 60)
    try:
        assert p.to_dict() == before and p.media[0].path == str(original)
        assert len(candidate.picture_bindings) == 1
        assert {Path(i[0]) for i in candidate.identity.dependencies} == {original, proxy, Path(other.path)}
        assert playback.verify_source_playback(candidate, p)
        _color(reference, 0)
        _color(candidate, 2)
        _color(candidate, 1, offset=1.3)
        pcm = _pcm(candidate)
        np.testing.assert_array_equal(pcm, _pcm(reference))
        assert np.abs(pcm[:5500]).max() < 10
        assert np.abs(pcm[9600:30000]).max() > 1000
        assert np.abs(pcm[54000:82000]).max() > 1000
    finally:
        candidate.close()
        reference.close()


@pytest.mark.parametrize('change', ['source', 'proxy', 'detach', 'reattach', 'disable'])
def test_proxy_snapshot_requires_both_identities_and_the_registration(tmp_path, change):
    original = _media(tmp_path/'original.mov', 'red', 440)
    proxy = _media(tmp_path/'proxy.mov', 'blue', 880, size='80x48')
    p = _project(original)
    store = _attach(p, proxy)
    snap = playback.capture_source_playback(p, 0, 60)
    try:
        assert snap.picture_bindings and playback.verify_source_playback(snap, p)
        if change == 'source':
            original.write_bytes(b'changed')
        elif change == 'proxy':
            proxy.write_bytes(b'changed')
        elif change == 'detach':
            store.forget(original)
        elif change == 'disable':
            p._monitor_proxy_root = None
        else:
            replacement = _media(tmp_path/'another.mov', 'green', 880, size='80x48')
            store.register(original, replacement, width=80, height=48)
        assert not playback.verify_source_playback(snap, p)
        if change == 'proxy':
            recovered = playback.capture_source_playback(p, 0, 60)
            try:
                assert not recovered.picture_bindings and playback.verify_source_playback(recovered, p)
                _color(recovered, 0)
            finally:
                recovered.close()
    finally:
        snap.close()


@pytest.mark.parametrize('case', ['clock', 'duration', 'shape', 'undecodable'])
def test_nonmatching_proxy_uses_the_original_picture_and_sound(tmp_path, case):
    p = _project(_media(tmp_path/'original.mov', 'red', 440))
    proxy = _media(tmp_path/'proxy.mov', 'blue', 880, size='80x80' if case=='shape' else '80x48',
                   fps=24 if case=='clock' else 30, seconds=1 if case=='duration' else 2)
    if case == 'undecodable':
        proxy.write_bytes(b'not a movie')
    _attach(p, proxy)
    snap = playback.capture_source_playback(p, 0, 60)
    try:
        assert not snap.picture_bindings
        assert playback.verify_source_playback(snap, p)
        _color(snap, 0)
        assert np.abs(_pcm(snap)[5000:30000]).max() > 1000
    finally:
        snap.close()


def test_music_cache_and_handoff_keep_original_track_on_both_windows(tmp_path, monkeypatch):
    from lumen import color_output, ui_quick_monitor
    monkeypatch.setattr(color_output, 'detect_hardware_h264_encoder', lambda *_: None)
    original = _media(tmp_path/'original.mov', 'red', 440, seconds=10)
    proxy = _media(tmp_path/'proxy.mov', 'blue', 1200, size='80x48', seconds=10)
    p = _project(original, 300)
    # Reuse the same video as a separate audio clip. Both paths must preserve
    # the original audio, including its independently selected in-point.
    p.clips.append(Clip('music', p.media[0].id, 2, 1, 1, 299))
    p.validate()
    baseline = replace(p)
    refs = [playback.capture_music_proxy_playback(baseline, *window)
            for window in ((0, 240), (240, 300))]
    _attach(p, proxy)
    first = ui_quick_monitor._decode(p, 'proxy_first', (0, 240), Event())
    assert first.path != refs[0].path and first.picture_bindings
    assert playback.capture_music_proxy_playback(p, 0, 240).path == first.path
    bounds = playback.music_proxy_handoff_bounds(p, first)
    assert bounds == (240, 300)
    second = ui_quick_monitor._decode(p, 'music_next', (first, bounds), Event())
    for ref, candidate in zip(refs, (first, second)):
        assert playback.verify_source_playback(candidate, p)
        assert {Path(i[0]) for i in candidate.identity.dependencies} == {original, proxy}
        np.testing.assert_array_equal(_pcm(candidate), _pcm(ref))
        _color(candidate, 2)
    proxy.write_bytes(b'replaced')
    assert not playback.verify_source_playback(first, p)
    with pytest.raises(RangePreviewError, match='source changed'):
        ui_quick_monitor._decode(p, 'music_next', (first, bounds), Event())


@pytest.mark.parametrize('music', [False, True])
@pytest.mark.parametrize('change_original', [False, True])
def test_mid_decode_failure_retries_original_only_if_still_current(tmp_path, monkeypatch,
                                                                   music, change_original):
    from lumen import color_output, color_picker_source
    monkeypatch.setattr(color_output, 'detect_hardware_h264_encoder', lambda *_: None)
    original = _media(tmp_path/'original.mov', 'red', 440)
    proxy = _media(tmp_path/'proxy.mov', 'blue', 880, size='80x48')
    p = _project(original)
    if music:
        p.clips.append(Clip('music', p.media[0].id, 2, 0, 0, 60))
    _attach(p, proxy)
    capture = playback.capture_music_proxy_playback if music else playback.capture_source_playback
    run = color_picker_source._run
    attempts = []

    def fail_proxy(command, *args, **kwargs):
        if '-filter_complex' in command:
            inputs = [command[i+1] for i, item in enumerate(command) if item == '-i']
            attempts.append(inputs)
            if str(proxy) in inputs:
                assert str(original) in inputs and '-xerror' in command
                if change_original:
                    original.write_bytes(b'changed during read')
                raise color_picker_source.PickerSourceError('Failed during video decoding')
        return run(command, *args, **kwargs)

    monkeypatch.setattr(color_picker_source, '_run', fail_proxy)
    if change_original:
        with pytest.raises(RangePreviewError, match='source changed'):
            capture(p, 0, 60)
        assert len(attempts) == 1
        return
    snap = capture(p, 0, 60)
    try:
        assert len(attempts) == 2 and set(attempts[1]) == {str(original)}
        assert not snap.picture_bindings and playback.verify_source_playback(snap, p)
        assert p._monitor_proxy_root == tmp_path/'bin'
        _color(snap, 0)
        assert np.abs(_pcm(snap)[5000:30000]).max() > 1000
    finally:
        snap.close()
