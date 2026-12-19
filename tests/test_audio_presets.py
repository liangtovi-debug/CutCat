from lumen.audio_presets import AUDIO_PRESETS, audio_preset_filters
from lumen.model import Clip, Media, Project


def test_audio_voice_presets_are_bounded_and_compile_to_real_filters():
    assert len(AUDIO_PRESETS) >= 10
    for name in AUDIO_PRESETS:
        filters = audio_preset_filters(name)
        assert filters and all(isinstance(item, str) and item for item in filters)


def test_audio_preset_round_trips_with_the_clip():
    project = Project(media=[Media('m', 'local.wav', 'local.wav', 1.0, has_audio=True)])
    project.clips.append(Clip('c', 'm', 2, 0, 0, 30, audio_preset='deep_voice'))
    payload = project.to_dict()
    assert payload['clips'][0]['audio_preset'] == 'deep_voice'
    loaded = Project.from_dict(payload)
    assert loaded.clips[0].audio_preset == 'deep_voice'
