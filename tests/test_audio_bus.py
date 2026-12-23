"""Real 48 kHz strip routing, dynamics, project history and mixer UI."""
import subprocess
import wave
import numpy as np
import pytest

from lumen.audio_analysis import audio_settings_fingerprint
from lumen.audio_bus import AudioStrip, track_key
from lumen.audio_mix import compile_audio_mix
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, Editor, Project
from lumen.range_audio_mix import compile_range_audio_mix
from lumen.source_playback import music_proxy_bounds, quick_bounds
from lumen.ui_mixer import AudioMixerDialog
from test_ui import app, window


@pytest.fixture
def project(tmp_path):
    path = tmp_path / 'stereo.wav'
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((2, 2, 48000, 0, 'NONE', ''))
        x = np.arange(96000) / 48000.
        tone = np.rint(np.sin(2*np.pi*1000*x) * 10000).astype('<i2')
        wav.writeframes(np.repeat(tone, 2).tobytes())
    audio = probe(path)
    return Project(media=[audio], clips=[Clip('c', audio.id, 2, 0, 0, 60)])


def pcm(p, *bounds):
    lookup = {m.id:m for m in p.media}
    mix = compile_range_audio_mix(p, lookup, *bounds) if bounds else compile_audio_mix(p, lookup)
    result = subprocess.run([ffmpeg_binary(), '-nostdin', '-v', 'error', *mix.inputs,
                             '-filter_complex', mix.graph, '-map', '[aout]', '-ar', '48000',
                             '-ac', '2', '-f', 'f32le', 'pipe:1'], capture_output=True, timeout=15)
    assert not result.returncode, result.stderr.decode(errors='replace')
    samples = np.frombuffer(result.stdout, '<f4').reshape(-1,2)
    assert len(samples) == mix.end_sample
    return samples


def test_post_sum_limiter_pan_eq_and_shared_routing(project):
    raw = pcm(project)
    peak = np.max(np.abs(raw))
    project.audio_strips = {'track:2': AudioStrip(output='dialogue', pan=-1., mid_db=6.),
                            'dialogue': AudioStrip(gain_db=-3.)}
    processed = pcm(project)
    assert np.max(np.abs(processed[:,1])) == 0.
    assert np.max(np.abs(processed[4800:,0])) == pytest.approx(peak * 10**(3/20), abs=.001)
    project.clips.append(Clip('other', project.media[0].id, 3, 0, 0, 60))
    project.audio_strips['track:3'] = AudioStrip(output='dialogue', pan=-1.)
    project.audio_strips['dialogue'] = AudioStrip(limiter=True, ceiling_db=-6.)
    limited = pcm(project)
    assert np.max(np.abs(limited)) == pytest.approx(10**(-6./20.), abs=.001)
    assert np.max(np.abs(limited[:,1])) == 0.
    assert np.max(np.abs(pcm(project, 15, 30) - limited[24000:48000])) < .001


def test_compression_master_and_range_match(project):
    project.audio_strips = {'track:2': AudioStrip(output='music', pan=1.),
                            'music': AudioStrip(ratio=8., threshold_db=-24.)}
    result = pcm(project)
    assert np.max(np.abs(result[:,0])) == 0.
    assert .06 < np.max(np.abs(result[48000:,1])) < .13
    assert np.max(np.abs(pcm(project, 18, 42) - result[28800:67200])) < .001
    project.master_gain_db = 18.
    project.audio_strips['master'] = AudioStrip(limiter=True, ceiling_db=-3.)
    assert np.max(np.abs(pcm(project))) == pytest.approx(10**(-3./20.), abs=.001)


def test_persistent_channel_does_not_rewrite_clip_gain_and_is_undoable(project):
    e = Editor(project)
    before = audio_settings_fingerprint(project)
    assert 'audio_strips' not in project.to_dict()
    e.set_mixer_gains(-1., {}, strips={'track:2': AudioStrip(output='effects', gain_db=-7., bass_db=3.)})
    assert e._clip('c').gain_db == 0.
    assert Project.from_dict(e.project.to_dict()) == e.project
    assert before != audio_settings_fingerprint(e.project)
    e.undo()
    assert not e.project.audio_strips and not e.project.master_gain_db
    e.redo()
    assert e.project.audio_strips['track:2'].gain_db == -7.
    e.set_track_edit_lock(2, True)
    with pytest.raises(ValueError, match='locked'):
        e.set_mixer_gains(-7., {}, strips={})
    assert e.project.master_gain_db == -1.


def test_empty_track_lifetime_and_invalid_settings(project):
    e = Editor(project)
    track = e.add_audio_track()
    e.set_mixer_gains(0., {}, strips={track_key(track):AudioStrip(gain_db=-4.)})
    e.remove_empty_track(track)
    assert not e.project.audio_strips
    e.undo()
    assert e.project.audio_strips[track_key(track)].gain_db == -4.
    for value in (float('nan'), 2., -2., True):
        with pytest.raises(ValueError):
            AudioStrip(pan=value)
    with pytest.raises(ValueError):
        e.set_mixer_gains(0., {}, strips={'music':AudioStrip(output='effects')})
    with pytest.raises(ValueError):
        e.set_mixer_gains(0., {}, strips={'track:888':AudioStrip(gain_db=6.)})


def test_quick_proxy_cannot_bypass_channel_processing():
    from test_audio_meter_mix_and_controls import project_with_video
    p = project_with_video()
    assert quick_bounds(p,0) != (0,0)
    p.audio_strips = {'track:0':AudioStrip(pan=1.)}
    assert quick_bounds(p,0) == (0,0)
    p.clips.append(Clip('music', 'm',2,0,0,30))
    assert music_proxy_bounds(p,0) == (0,0)


def test_mixer_control_switch_stages_multiple_channels_as_one_edit(window, project):
    window.editor = Editor(project)
    window.refresh()
    d = AudioMixerDialog(window)
    d.channel.setCurrentIndex(d.channel.findData('track:2'))
    d.routing.setCurrentIndex(d.routing.findData('music'))
    d.parameters['pan'].setValue(-50.)
    d.channel.setCurrentIndex(d.channel.findData('music'))
    assert not d.routing.isEnabled()
    d.parameters['ratio'].setValue(4.)
    d.limiter.setChecked(True)
    d.channel.setCurrentIndex(d.channel.findData('track:2'))
    assert d.parameters['pan'].value() == -50.
    assert not window.project.audio_strips
    d.apply_settings()
    assert window.project.audio_strips['music'].limiter
    assert window.project.audio_strips['track:2'].pan == -.5
    assert window.project.audio_strips['track:2'].output == 'music'
    window.undo()
    assert not window.project.audio_strips


def test_rendered_preview_range_and_export_keep_routed_video_audio(tmp_path):
    from lumen.render import RenderEngine
    from lumen.range_preview import capture_range_preview
    src = tmp_path / 'av.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
                    'color=c=blue:size=96x64:r=30:d=1', '-f', 'lavfi', '-i',
                    'sine=frequency=1000:sample_rate=48000:duration=1',
                    '-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',str(src)], check=True, timeout=15)
    m = probe(src)
    p = Project(width=96,height=64,media=[m],clips=[Clip('v',m.id,0,0,0,30)],
                audio_strips={'track:0':AudioStrip(output='dialogue'),
                              'dialogue':AudioStrip(pan=1.,mid_db=4.)})
    engine = RenderEngine()
    snap = capture_range_preview(p, 3, 21)
    try:
        target = tmp_path/'out.mp4'
        engine.render(p, str(target))
        for path in (engine.preview(p), target, snap.path):
            result = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', str(path),
                                              '-vn', '-ac', '2', '-f', 'f32le','pipe:1'], timeout=15)
            frames = np.frombuffer(result, '<f4').reshape(-1,2)
            left, right = np.sqrt(np.mean(frames[4800:9600]**2, axis=0))
            assert right > .06 and left < .001
    finally:
        snap.close()
        engine.close()
