from fractions import Fraction
import subprocess

import pytest

from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Editor, Media, Project, SOLO_VERSION
from lumen.reverse_clip import generate_reversed_clip_asset
from test_speed_ui import app, window


@pytest.mark.skipif(not ffmpeg_available(), reason="Reverse requires FFmpeg")
def test_reverse_one_frame_never_imports_the_next_trimmed_picture(tmp_path):
    path = tmp_path / "red-green-blue.mkv"
    pixels = b"".join(bytes(rgb) * (32 * 32) for rgb in ((255, 0, 0), (0, 255, 0), (0, 0, 255)))
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x32",
                    "-r", "30", "-i", "pipe:0", "-c:v", "ffv1", str(path)], input=pixels, check=True)
    media = probe(path)
    project = Project(width=32, height=32, media=[media], clips=[Clip("clip", media.id, 0, 0, 0, 1)])
    reversed_media = generate_reversed_clip_asset(project, project.clips[0], output_dir=tmp_path)
    raw = subprocess.check_output([ffmpeg_binary(), "-v", "error", "-i", reversed_media.path, "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "pipe:1"])
    assert len(raw) == 32 * 32 * 3
    assert min(raw[0::3]) > 240 and max(raw[1::3]) < 10 and max(raw[2::3]) < 10


def test_reverse_preserves_exact_source_span_and_slow_timeline_duration():
    original = Media("m", "original.mp4", "Source", 1, 32, 32, True, False)
    derived = Media("r", "reversed.mp4", "Reversed", 1, 32, 32, True, False)
    editor = Editor(Project(media=[original], clips=[Clip("c", "m", 0, 4, 0, 30)]))
    editor.set_clip_speed("c", Fraction(1, 2))
    clip = editor.replace_clip_with_reversed_media("c", derived)
    assert (clip.start, clip.duration, clip.source_in, clip.source_out, clip.speed) == (4, 60, 0, 30, Fraction(1, 2))


def test_solo_switch_and_save_preserve_manual_mutes_and_history(tmp_path):
    media = Media("m", "example.mp4", "Video", 3, 32, 32, True, True)
    editor = Editor(Project(media=[media], clips=[
        Clip("picture", "m", 0, 0, 0, 10),
        Clip("voice", "m", 2, 0, 0, 10),
        Clip("quiet", "m", 3, 0, 0, 10, muted=True)]))
    assert "solo_original_mutes" not in editor.project.to_dict()
    assert editor.solo_track(0)
    assert editor.solo_track(2)
    assert editor.project.to_dict()['version'] == SOLO_VERSION
    path = tmp_path / "solo.lumen"
    editor.project.save(path)
    loaded = Editor(Project.load(path))
    assert not loaded.solo_track(2)
    assert {c.id: c.muted for c in loaded.project.clips} == {"picture": False, "voice": False, "quiet": True}
    assert "solo_track_id" not in loaded.project.to_dict() and loaded.project.to_dict()['version'] == 43
    assert loaded.undo() and loaded.project.solo_track_id == 2
    assert loaded.redo() and loaded.project.solo_track_id is None
    assert editor.set_track_muted(0, True) == 1  # Already inaudible, but a new manual choice.
    assert not editor.solo_track(2)
    assert next(c for c in editor.project.clips if c.id == "picture").muted


def test_adjusting_gain_on_a_solo_suppressed_clip_keeps_its_manual_mute(window):
    window.editor.solo_track(1)
    window.refresh()
    window.select_clip('c')
    assert window.selected_clip().muted and not window.mute.isChecked()
    window.gain.setValue(-3)
    assert not window.editor.solo_track(1)
    assert window.selected_clip().gain_db == -3 and not window.selected_clip().muted


@pytest.mark.parametrize('message', [
    'Unknown solo track', 'Invalid solo mute state', 'Incomplete solo mute state in saved project',
    'Version 46 projects require an active solo track and its manual mute state',
    'Legacy projects cannot contain solo state', 'Unknown gap participating track',
    'Unknown ripple participating track', 'Unknown insert participating track',
    'Choose an audio track for source audio separation',
])
def test_track_edit_errors_are_localized_at_the_ui_boundary(message):
    from lumen.i18n import get_locale, set_locale, tr_error
    previous = get_locale()
    try:
        set_locale('en')
        assert tr_error(message) == message
        set_locale('zh-CN')
        assert message not in tr_error(message) and '技术错误' not in tr_error(message)
    finally:
        set_locale(previous)


@pytest.mark.parametrize(("owner", "normal_version"), [(None, 43), ("voice", 44), ("picture", 45)])
def test_solo_reader_gate_preserves_other_versioned_features(owner, normal_version, monkeypatch):
    from lumen import model
    from lumen.timeline_markers import TimelineMarker
    media = Media("m", "source.mp4", "AV", 2, 32, 32, True, True)
    project = Project(media=[media], clips=[Clip("picture", "m", 0, 0, 0, 30),
                                            Clip("voice", "m", 2, 0, 0, 30, muted=True)])
    if owner is not None:
        project.timeline_markers = [TimelineMarker("b", "Beat", "auto-beat", "cyan", 10, None, owner)]
    initial = project.to_dict()
    assert initial["version"] == normal_version
    editor = Editor(project)
    assert editor.solo_track(0)
    active = project.to_dict()
    assert active["version"] == SOLO_VERSION
    reopened = Editor(Project.from_dict(active))
    assert not reopened.solo_track(0)
    assert reopened.project.to_dict() == initial
    # A reader advertising only schemas through 45 must reject the active mix
    # at its format gate, before attempting to use any effective clip mutes.
    with monkeypatch.context() as old:
        old.setattr(model, 'SOLO_VERSION', -1)
        with pytest.raises(ValueError, match='Unsupported project format or version'):
            Project.from_dict(active)
        assert Project.from_dict(initial).to_dict() == initial


def test_dynamic_picture_track_retains_inspector_and_grade_tools(window):
    from lumen.grade_transfer import is_picture_clip
    window.editor.move_clip("c", 10, window.editor.add_video_track())
    window.refresh()
    window.select_clip("c")
    assert window.editor.plan_ripple_delete('c').participating_tracks == (window.selected_clip().track,)
    assert window.inspector_tabs.isTabEnabled(1)
    assert window.stabilization_group.isEnabled() and window.restoration_group.isEnabled()
    assert window.window_animation_button.isEnabled() and is_picture_clip(window.project, "c")


def test_source_viewer_targets_dynamic_track_id_and_keeps_audio_separate(window):
    from lumen.source_insert import plan_source_insert
    from lumen.source_overwrite import plan_source_overwrite
    from lumen.ui_source_viewer import SourceViewerDialog
    picture = window.editor.add_video_track()
    audio = window.editor.add_audio_track()
    window.refresh_track_choice()
    window.track_choice.setCurrentIndex(window.track_choice.findData(picture))
    dialog = SourceViewerDialog(window, "m")
    try:
        assert dialog.track_choice.currentIndex() != picture
        assert dialog.track_choice.currentData() == picture
        assert dialog._participation()[0] == (picture,)
        assert audio in dialog.track_ids
    finally:
        dialog.reject()
    source = window.editor.add_media(Media("picture-only", "silent.mp4", "Picture", 2, 32, 32, True, False,
                                          fps_num=30, fps_den=1))
    for plan in (plan_source_insert, plan_source_overwrite):
        assert plan(window.editor, source.id, picture, 0, 0, 10).track == picture
        with pytest.raises(ValueError, match="incompatible"):
            plan(window.editor, source.id, audio, 0, 0, 10)


def test_full_thumbnail_queue_resumes_when_timeline_is_shown(app, monkeypatch):
    from PySide6.QtTest import QTest
    from lumen import ui_thumbnails
    from lumen.ui import Timeline
    monkeypatch.setattr(ui_thumbnails, "_extract_rgb", lambda path, timestamp, w, h: bytes(w * h * 3))
    timeline = Timeline()
    controller = timeline.thumbnails
    try:
        timeline.show()
        app.processEvents()
        for key in range(ui_thumbnails._MAX_PENDING):
            controller.get(str(key), 0, 2, 2)
        timeline.hide()
        for task in controller._inflight.values():
            task.result(timeout=5)
        assert not controller._timer.isActive()
        timeline.show()
        QTest.qWait(150)
        assert not controller._inflight
        assert controller.get("0", 0, 2, 2) is not None
    finally:
        timeline.close()
        timeline.deleteLater()
