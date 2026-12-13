import numpy as np
import pytest
from copy import deepcopy

from lumen.model import Clip, Editor, Media, Project
from lumen.timeline_markers import TimelineMarker
from lumen.movie_visual_plan import build_visual_movie
from lumen.render import RenderEngine
from lumen.media import ffmpeg_binary
from test_studio_imported_soundtrack import input_media, prepare
from test_studio_playback_integration import app, make_editor


def test_beats_follow_soundtrack_move_and_survive_history(input_media, tmp_path):
    import subprocess
    videos, music, _ = input_media
    source = Project(width=64, height=48, media=[*videos, music])
    draft = build_visual_movie(prepare(source, videos, (videos[0].id, music.id)),
        '{"segments":[1,2],"seconds":4,"orientation":"keep","captions":false}')
    project_path = tmp_path / "draft.json"
    draft.save(project_path)
    editor = Editor(Project.load(project_path))
    manual = editor.add_timeline_marker('Manual', 45)
    legacy = editor.add_timeline_marker('Legacy', 55, comment='auto-beat')
    id_ = 'model-movie-music'
    original = {m.id: m.start_frame for m in editor.project.timeline_markers}
    picture = [(c.id,c.start) for c in editor.project.clips if c.id != id_]
    editor.move_clip(id_, 7)
    assert [(c.id,c.start) for c in editor.project.clips if c.id != id_] == picture

    out = tmp_path / 'moved.mp4'
    engine = RenderEngine()
    try:
        engine.render(editor.project, out)
    finally:
        engine.close()
    pcm = np.frombuffer(subprocess.check_output([ffmpeg_binary(), '-v','error','-i',str(out),
        '-map','0:a:0','-ac','1','-ar','48000','-f','s16le','pipe:1'],timeout=25),'<i2').astype(float)
    for beat in np.arange(.25,4,.5):
        n = round((beat + 7/30)*48000)
        assert np.max(np.abs(pcm[n:n+1440])) > 3000
        assert np.max(np.abs(pcm[n-7200:n-3600])) < 300

    def marks(project):
        return {m.id: m.start_frame for m in project.timeline_markers}
    wanted = {key: val + (0 if key in (manual.id, legacy.id) else 7) for key, val in original.items()}
    assert marks(editor.project) == wanted
    editor.undo()
    assert marks(editor.project) == original
    editor.redo()
    assert marks(editor.project) == wanted
    editor.project.save(project_path)
    assert marks(Project.load(project_path)) == wanted


def fixture_project():
    p = Project()
    p.media.append(Media('music','music.wav','Sample',20,0,0,False,True))
    p.clips.append(Clip('sound','music',p.audio_tracks[0],20,5,90))
    p.timeline_markers = [
        TimelineMarker('one','Beat 1','auto-beat','cyan',30,None,'sound'),
        TimelineMarker('two','Beat 2','auto-beat','cyan',60,None,'sound'),
        TimelineMarker('manual','Manual','','yellow',45),
    ]
    return p


def test_batch_move_trim_and_delete_keep_manual_fixed():
    e = Editor(fixture_project())
    def where():
        return {m.id: m.start_frame for m in e.project.timeline_markers}
    e.move_clips(['sound'], 7)
    assert where() == {'one':37,'two':67,'manual':45}
    e.trim_clip_left('sound', 15)
    assert where() == {'two':67,'manual':45}
    e.delete_clips(['sound'])
    assert where() == {'manual':45}
    e.undo()
    assert where() == {'two':67,'manual':45}
    e.undo()
    assert where() == {'one':37,'two':67,'manual':45}


def test_owned_beat_wire_version_is_scoped_and_strict():
    p = fixture_project()
    payload = p.to_dict()
    assert payload['version'] == 44
    assert Project.from_dict(payload) == p
    for key, value in [('soundtrack_clip_id','missing'),('start_frame',19),('end_frame',41)]:
        broken = deepcopy(payload)
        broken['timeline_markers'][0][key] = value
        with pytest.raises(ValueError):
            Project.from_dict(broken)
    old = deepcopy(payload)
    old['version'] = 43
    with pytest.raises(ValueError):
        Project.from_dict(old)
    for marker in old['timeline_markers']:
        marker.pop('soundtrack_clip_id', None)
    original = Project.from_dict(old)
    assert original.to_dict() == old
    e = Editor(original)
    e.move_clips(['sound'], 7)
    assert e.project.timeline_markers == original.timeline_markers


def test_moving_a_beat_by_hand_turns_it_into_fixed_point():
    e = Editor(fixture_project())
    fixed = e.update_timeline_marker('one',name='My cue',comment='Manual',color='yellow',
                                    start_frame=32,end_frame=None)
    assert fixed.soundtrack_clip_id is None
    e.move_clips(['sound'], 7)
    assert {m.id: m.start_frame for m in e.project.timeline_markers} == {'one':32,'two':67,'manual':45}


def test_undo_clear_all_beats_is_metadata_only_even_across_wire_versions(app,make_editor,monkeypatch):
    window = make_editor()
    for field in ('media','clips','timeline_markers'):
        setattr(window.project, field, getattr(fixture_project(), field))
    assert window.project.to_dict()['version'] == 44
    assert window.editor.clear_beat_markers() == 2
    changes = []
    monkeypatch.setattr(window,'changed',lambda: changes.append('render'))
    monkeypatch.setattr(window,'marker_metadata_changed',lambda: changes.append('markers'))
    window.undo()
    assert window.project.to_dict()['version'] == 44
    window.redo()
    assert window.project.to_dict()['version'] == 43
    assert changes == ['markers', 'markers']


@pytest.mark.parametrize('beat_comment', ['auto-beat', 'auto-beat \u00b7 120 BPM'])
def test_frame_only_edit_keeps_dragged_beat_after_redetect_and_clear(tmp_path, beat_comment):
    e = Editor(fixture_project())
    e.update_timeline_marker('one', name='Beat 1', comment=beat_comment, color='cyan',
                             start_frame=30, end_frame=None)
    fixed = e.update_timeline_marker('one', name='Beat 1', comment=beat_comment, color='cyan',
                                     start_frame=32, end_frame=None)
    assert (fixed.soundtrack_clip_id, fixed.start_frame, fixed.name, fixed.color) == (None, 32, 'Beat 1', 'cyan')
    assert fixed.comment == ''
    e.undo()
    assert next(m for m in e.project.timeline_markers if m.id == 'one').soundtrack_clip_id == 'sound'
    e.redo()
    e.move_clips(['sound'], 7)
    assert next(m for m in e.project.timeline_markers if m.id == 'one') == fixed
    e.add_beat_markers([38, 68], 120, soundtrack_clip_id='sound')
    e.add_beat_markers([42], 120, clip_start=27, clip_end=117)
    path = tmp_path / 'edited.json'
    e.project.save(path)
    e = Editor(Project.load(path))
    assert e.clear_beat_markers() == 3
    assert {m.id for m in e.project.timeline_markers} == {'manual', 'one'}
    assert next(m for m in e.project.timeline_markers if m.id == 'one') == fixed
    e.undo()
    assert len(e.project.timeline_markers) == 5
    e.redo()
    assert {m.id for m in e.project.timeline_markers} == {'manual', 'one'}


def test_beat_clear_uses_owner_and_strict_legacy_points():
    e = Editor(fixture_project())
    e.update_timeline_marker('one', name='My beat', comment='authored note', color='yellow',
                             start_frame=30, end_frame=None)
    e.update_timeline_marker('two', name='Beat 2', comment='moved by hand', color='cyan',
                             start_frame=61, end_frame=None)
    point = e.add_timeline_marker('Manual point', 33, comment='auto-beat reference')
    legacy = e.add_timeline_marker('Old beat', 36, comment='auto-beat \u00b7 120 BPM')
    span = e.add_timeline_marker('Authored range', 41, end_frame=44, comment='auto-beat')
    before = list(e.project.timeline_markers)
    e.add_beat_markers([37], 120, clip_start=25, clip_end=65)
    after = {m.id for m in e.project.timeline_markers}
    assert point.id in after and span.id in after and legacy.id not in after and 'one' in after
    assert e.clear_beat_markers() == 2
    assert {m.id for m in e.project.timeline_markers} == {point.id, span.id, 'two', 'manual'}
    assert next(m for m in e.project.timeline_markers if m.id == 'two').comment == 'moved by hand'
    e.undo()
    e.undo()
    assert e.project.timeline_markers == before


def test_clear_beat_menu_matches_model_classification(make_editor):
    from PySide6.QtCore import QPoint, QTimer
    from PySide6.QtWidgets import QApplication, QMenu

    w = make_editor()
    for field in ('media', 'clips'):
        setattr(w.project, field, getattr(fixture_project(), field))
    w.set_selected_clip_ids(('sound',))
    titles = []

    def capture():
        menu = QApplication.activePopupWidget()
        if isinstance(menu, QMenu):
            for action in menu.actions():
                submenu = action.menu()
                if submenu is not None:
                    titles.extend(item.text() for item in submenu.actions())
            menu.close()
        else:
            for child in w.findChildren(QMenu):
                if child.isVisible():
                    child.close()
    for marker, visible in (
        (TimelineMarker('m', 'Manual', 'auto-beat reference', 'yellow', 28), False),
        (TimelineMarker('m', 'Renamed beat', 'first chorus', 'cyan', 28, None, 'sound'), True),
    ):
        w.project.timeline_markers = [marker]
        titles.clear()
        QTimer.singleShot(0, capture)
        w._open_timeline_context_menu(QPoint(0, 0), 'sound')
        assert 'Clear audio fades' in titles  # The real selected-clip submenu was inspected.
        assert ('Clear beat markers' in titles) is visible
