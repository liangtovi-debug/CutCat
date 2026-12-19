from lumen.audio_presets import AUDIO_PRESETS, audio_preset_filters
from lumen.beauty import BeautySettings
from lumen.model import Clip, ClipEffect, Editor, Media, Project


def test_audio_voice_presets_are_bounded_and_compile_to_real_filters():
    assert len(AUDIO_PRESETS) >= 10
    for name in AUDIO_PRESETS:
        filters = audio_preset_filters(name)
        assert filters and all(isinstance(item, str) and item for item in filters)


def test_audio_preset_round_trips_with_the_clip():
    project = Project(media=[Media('m', 'local.wav', 'local.wav', 1.0, has_audio=True)])
    clip = Clip('c', 'm', 2, 0, 0, 30)
    clip.audio_preset = 'deep_voice'
    project.clips.append(clip)
    payload = project.to_dict()
    assert payload['clips'][0]['audio_preset'] == 'deep_voice'
    loaded = Project.from_dict(payload)
    assert loaded.clips[0].audio_preset == 'deep_voice'


def test_audio_and_effect_edits_preserve_committed_beauty():
    project = Project(media=[Media('m', 'local.wav', 'local.wav', 1.0, has_video=True, has_audio=True)])
    clip = Clip('c', 'm', 0, 0, 0, 30, beauty=BeautySettings(enabled=True, smooth=.7))
    editor = Editor(project)
    project.clips.append(clip)
    editor.update_clip('c', gain_db=-3, audio_preset='robot')
    assert project.clips[0].beauty.smooth == .7
    editor.add_effect('c', ClipEffect('fx', 'dream_glow', .4))
    assert project.clips[0].beauty.smooth == .7
