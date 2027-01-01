"""Track placement contract for media drag/drop."""
from lumen.model import ClipEffect, Editor, Media, Project


def test_video_layers_are_above_audio_and_media_cannot_cross_tracks():
    video = Media("video", "/tmp/video.mp4", "video.mp4", 2, 640, 360, True, True)
    audio = Media("audio", "/tmp/audio.wav", "audio.wav", 2, 0, 0, False, True)
    editor = Editor(Project(media=[video, audio]))
    video_track, audio_track = editor.project.video_tracks[0], editor.project.audio_tracks[0]

    assert editor.project.timeline_rows == [1, 0, 2, 3]
    assert editor.preview_media_run((video.id,), video_track, 0)
    assert not editor.preview_media_run((video.id,), audio_track, 0)
    assert editor.preview_media_run((audio.id,), audio_track, 0)
    assert not editor.preview_media_run((audio.id,), video_track, 0)


def test_effect_clips_are_not_media_drop_targets():
    video = Media("video", "/tmp/video.mp4", "video.mp4", 2, 640, 360, True, True)
    editor = Editor(Project(media=[video]))
    effect = editor.add_effect_clip([ClipEffect(id="fx", kind="saturation_boost", amount=1.0)], start=0, duration=12, name="grade layer")
    assert effect in editor.project.effect_clips
    assert not any(clip.id == effect.id for clip in editor.project.clips)
