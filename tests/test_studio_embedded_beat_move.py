"""Keep detected embedded-audio beats attached through picture edits."""
import pytest
from PySide6.QtGui import QAction

from lumen.model import Clip, Editor, Media, Project
from test_studio_audio_normalize import wait_jobs
from test_studio_beat_offset import rendered_onsets, staggered_source
from test_studio_playback_integration import app, make_editor


def detect(w, app):
    next(a for a in w.findChildren(QAction) if a.text() == 'Detect music beats…').trigger()
    wait_jobs(w, app)
    return sorted((m for m in w.project.timeline_markers if m.comment.startswith('auto-beat')),
                  key=lambda m: m.start_frame)


def test_video_track_beats_follow_move_and_redetect(app, make_editor, tmp_path):
    w = make_editor()
    source = staggered_source(tmp_path, .5)
    w.project.media.append(source)
    clip = Clip('embedded', source.id, w.project.video_tracks[0], 17, 0, 110)
    w.project.clips.append(clip)
    manual = w.editor.add_timeline_marker('Keep here', 61, color='cyan')
    w.refresh()
    w.select_clip(clip.id)
    first = detect(w, app)
    old = [m.start_frame for m in first]
    assert len(old) >= 5
    prior_onsets = rendered_onsets(w.project, tmp_path / 'before.wav')
    assert all(any(abs(frame-at) <= 2 for at in prior_onsets) for frame in old)
    delta = 134
    moved_to = clip.start + delta
    w.move_clip(clip.id, moved_to, clip.track)
    moved = [m for m in w.project.timeline_markers if m.comment.startswith('auto-beat')]
    want = [t + delta for t in old]
    assert sorted(m.start_frame for m in moved) == want
    assert {m.id for m in moved} == {m.id for m in first}
    assert all(m.soundtrack_clip_id == clip.id for m in moved)
    assert manual in w.project.timeline_markers
    w.undo()
    assert sorted(m.start_frame for m in w.project.timeline_markers if m.soundtrack_clip_id) == old
    w.redo()
    assert sorted(m.start_frame for m in w.project.timeline_markers if m.soundtrack_clip_id) == want
    w.select_clip(clip.id)
    redetected = detect(w, app)
    assert [m.start_frame for m in redetected] == want
    assert {m.id for m in redetected}.isdisjoint(m.id for m in first)
    assert manual in w.project.timeline_markers
    new_onsets = rendered_onsets(w.project, tmp_path / 'after.wav')
    assert all(any(abs(frame-at) <= 2 for at in new_onsets) for frame in want)
    project_path = tmp_path / 'reopen.lumen'
    w.project.save(project_path)
    reopened = Project.load(project_path)
    assert reopened.timeline_markers == w.project.timeline_markers
    assert reopened.to_dict()["version"] == 45
    with pytest.raises(ValueError):
        Project.from_dict({**reopened.to_dict(), "version": 44})



def test_wire_versions_and_split_preserve_legacy_markers():
    src = Media("s", "/synthetic/source.mov", "Fixture", 12, 160, 90, True, True)
    project = Project(media=[src])
    project.clips.extend([Clip("v", "s", project.video_tracks[0], 10, 0, 100),
                          Clip("a", "s", project.audio_tracks[0], 0, 0, 100)])
    editor = Editor(project)
    legacy, = editor.add_beat_markers([18], 90, clip_start=1, clip_end=21)
    manual = editor.add_timeline_marker("Manual", 63)
    assert Project.from_dict(editor.project.to_dict()).to_dict()["version"] == 43
    audio, = editor.add_beat_markers([30], 120, soundtrack_clip_id="a")
    assert Project.from_dict(editor.project.to_dict()).to_dict()["version"] == 44
    editor.add_beat_markers([39, 50, 80], 120, soundtrack_clip_id="v")
    assert editor.project.to_dict()["version"] == 45
    _, right = editor.split_clip("v", 50)
    owners = {m.start_frame: m.soundtrack_clip_id for m in editor.project.timeline_markers}
    assert owners == {18: None, 63: None, 30: "a", 39: "v", 50: right.id, 80: right.id}
    editor.move_clip(right.id, 130)
    owners = {m.start_frame: m.soundtrack_clip_id for m in editor.project.timeline_markers}
    assert owners == {18: None, 63: None, 30: "a", 39: "v", 130: right.id, 160: right.id}
    editor.delete_clip(right.id)
    editor.delete_clip("v")
    assert editor.project.timeline_markers == [legacy, manual, audio]
    assert Project.from_dict(editor.project.to_dict()).to_dict()["version"] == 44


@pytest.mark.parametrize('stage', ['embedded', 'detached'])
def test_verified_audio_handoff_preserves_owned_beats_and_pcm(tmp_path, stage):
    from dataclasses import replace
    from lumen.audio_export import export_project_audio
    from lumen.source_audio_separation import (
        apply_source_audio_separation, plan_source_audio_separation, verify_source_audio_separation,
    )
    from lumen.source_audio_reattach import (
        apply_source_audio_reattach, plan_source_audio_reattach, verify_source_audio_reattach,
    )
    source = staggered_source(tmp_path, .5)
    project = Project(media=[source])
    clip = Clip('v', source.id, project.video_tracks[0], 10, 0, 110,
                gain_db=-3.0, fade_out=6)
    project.clips.append(clip)
    editor = Editor(project)
    manual = editor.add_timeline_marker('Keep here', 60)
    if stage == 'embedded':
        owned = editor.add_beat_markers([38, 53], 120, soundtrack_clip_id=clip.id)
    before = export_project_audio(editor.project, tmp_path / "before.wav").read_bytes()
    plan = plan_source_audio_separation(editor, clip.id, project.audio_tracks[0])
    preview = verify_source_audio_separation(plan)
    audio = apply_source_audio_separation(editor, plan, verify_source_audio_separation(plan, previous=preview))
    if stage == 'embedded':
        transferred = [replace(m, soundtrack_clip_id=audio.id) for m in owned]
        assert editor.project.timeline_markers == [manual, *transferred]
        assert editor.project.to_dict()['version'] == 44
        editor.undo()
        assert editor.project.timeline_markers == [manual, *owned]
        editor.redo()
        assert editor.project.timeline_markers == [manual, *transferred]
    else:
        transferred = editor.add_beat_markers([38, 53], 120, soundtrack_clip_id=audio.id)
        owned = [replace(m, soundtrack_clip_id=clip.id) for m in transferred]
    assert export_project_audio(editor.project, tmp_path / "detached.wav").read_bytes() == before
    plan = plan_source_audio_reattach(editor, clip.id, audio.id)
    preview = verify_source_audio_reattach(plan)
    apply_source_audio_reattach(editor, plan, verify_source_audio_reattach(plan, previous=preview))
    assert editor.project.timeline_markers == [manual, *owned]
    assert export_project_audio(editor.project, tmp_path / "reattached.wav").read_bytes() == before
    saved = tmp_path / 'reattached.lumen'
    editor.project.save(saved)
    reopened = Project.load(saved)
    assert reopened.timeline_markers == [manual, *owned]
    assert reopened.to_dict()['version'] == 45
    editor.undo()
    assert editor.project.timeline_markers == [manual, *transferred]
    editor.redo()
    assert editor.project.timeline_markers == [manual, *owned]


@pytest.mark.parametrize('op', ['overwrite', 'insert'])
def test_beat_ownership_does_not_block_previewed_source_edits(op):
    from lumen.source_insert import apply_source_insert, plan_source_insert
    from lumen.source_overwrite import apply_source_overwrite, plan_source_overwrite
    media = Media('s', '/synthetic/source.mov', 'Fixture', 12, 160, 90, True, True,
                  fps_num=24, fps_den=1)
    project = Project(fps_num=24, fps_den=1, media=[media])
    track = project.video_tracks[0]
    project.clips.append(Clip('v', 's', track, 10, 0, 80))
    editor = Editor(project)
    manual = editor.add_timeline_marker('Fixed', 90)
    beats = editor.add_beat_markers([20, 35, 60], 120, soundtrack_clip_id='v')
    if op == 'overwrite':
        result = apply_source_overwrite(editor, plan_source_overwrite(editor, 's', track, 30, 0, 20))
        right = next(c for c in editor.project.clips if c.start == 50)
        expected = {20: 'v', 60: right.id}
    else:
        result = apply_source_insert(editor, plan_source_insert(editor, 's', track, 10, 0, 110))
        expected = {130: 'v', 145: 'v', 170: 'v'}
    assert not any(m.soundtrack_clip_id == result.id for m in editor.project.timeline_markers)
    assert {m.start_frame: m.soundtrack_clip_id for m in editor.project.timeline_markers
            if m.soundtrack_clip_id} == expected
    assert manual in editor.project.timeline_markers
    assert Project.from_dict(editor.project.to_dict()).timeline_markers == editor.project.timeline_markers
    editor.undo()
    assert editor.project.timeline_markers == [manual, *beats]


@pytest.mark.parametrize('invalid', ['missing', 'out_of_range', 'disabled', 'no_audio'])
def test_project_rejects_invalid_embedded_beat_owner(invalid):
    media = Media('s', '/synthetic/source.mov', 'Fixture', 12, 160, 90, True, True)
    project = Project(media=[media])
    project.clips.append(Clip('v', 's', project.video_tracks[0], 10, 0, 80))
    editor = Editor(project)
    editor.add_beat_markers([25], 120, soundtrack_clip_id='v')
    data = editor.project.to_dict()
    if invalid == 'missing':
        data['timeline_markers'][0]['soundtrack_clip_id'] = 'no-owner'
    elif invalid == 'out_of_range':
        data['timeline_markers'][0]['start_frame'] = 90
    elif invalid == 'disabled':
        data['clips'][0]['source_audio_enabled'] = False
    else:
        data['media'][0]['has_audio'] = False
    with pytest.raises(ValueError, match='Soundtrack beat'):
        Project.from_dict(data)
