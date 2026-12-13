import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from lumen.model import Clip, Media
from test_studio_playback_integration import app, make_editor


def populate(window, path, marker, *, linked=False, locked=False, neighbor=False, source_in=20):
    path.write_bytes(b'not decoded')
    project = window.project
    project.media.append(Media('src',str(path),'Fixture',8,64,48,True,True))
    project.clips.append(Clip('v','src',project.video_tracks[0],20,source_in,80))
    if linked:
        project.clips[0].source_audio_enabled = False
        project.clips.append(Clip('a','src',project.audio_tracks[0],20,20,80))
        window.editor.link_av_clips('v','a')
    if neighbor:
        project.clips.append(Clip('neighbor','src',project.video_tracks[0],101,0,40))
    window.editor.add_timeline_marker('Beat',marker,comment='auto-beat',color='cyan')
    if locked:
        window.editor.set_track_edit_lock(project.video_tracks[0],True)
    project.validate()
    window.refresh()
    return project


def spans(window):
    return {c.id:(c.start,c.end,c.source_in,c.source_out) for c in window.project.clips}


def drag_edge(window, edge, delta, *, cancel=False):
    timeline = window.timeline
    clip = next(c for c in window.project.clips if c.id=='v')
    rect = timeline.rect_for(clip)
    press = QPoint(int(rect.left()+1 if edge=='left' else rect.right()-1),int(rect.center().y()))
    release = QPoint(press.x()+round(delta*timeline.scale),press.y())
    QTest.mousePress(timeline,Qt.MouseButton.LeftButton, pos=press)
    if delta:
        QTest.mouseMove(timeline,release)
    preview = timeline.trim_drag.delta if timeline.trim_drag else None
    if cancel:
        QTest.keyClick(timeline,Qt.Key.Key_Escape)
    QTest.mouseRelease(timeline,Qt.MouseButton.LeftButton,pos=release)
    return preview


@pytest.mark.parametrize('edge,raw,marker,snapping,win', [
    ('left',3,24,True,24),('right',-4,97,True,97),
    ('right',-4,97,False,96),('right',-6,97,True,94)])
def test_trim_snaps_only_near_markers_with_toggle(app,make_editor,tmp_path,edge,raw,marker,snapping,win):
    w=make_editor()
    populate(w,tmp_path/'clip.mov',marker)
    if not snapping:
        w.toggle_snapping()
    before=spans(w)
    rev=w.revision
    preview=drag_edge(w,edge,raw)
    ix=0 if edge=='left' else 1
    assert spans(w)['v'][ix]==win and preview==win-(20 if ix==0 else 100)
    assert w.revision==rev+1
    w.undo()
    assert spans(w)==before
    w.redo()
    assert spans(w)['v'][ix]==win


def test_snap_cannot_extend_into_neighbor(app,make_editor,tmp_path):
    w=make_editor()
    populate(w,tmp_path/'clip.mov',102,neighbor=True)
    assert drag_edge(w,'right',1)==1
    assert spans(w)['v'][1]==101
    assert spans(w)['neighbor'][:2]==(101,141)


def test_linked_trim_is_joint_and_cancel_does_not_commit(app,make_editor,tmp_path):
    w=make_editor()
    populate(w,tmp_path/'clip.mov',97,linked=True)
    v = next(c for c in w.project.clips if c.id=='v')
    QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton,
                     pos=w.timeline.rect_for(v).center().toPoint())
    assert set(w.timeline.selected_clip_ids)=={'v','a'}
    before=spans(w)
    assert drag_edge(w,'right',-4,cancel=True)==-3
    assert spans(w)==before
    assert drag_edge(w,'right',-4)==-3
    assert spans(w)['v']==spans(w)['a']==(20,97,20,97)
    w.undo()
    assert spans(w)==before


@pytest.mark.parametrize('locked',[True,False])
def test_click_or_locked_trim_cannot_commit_on_nearby_marker(app,make_editor,tmp_path,locked):
    w=make_editor()
    populate(w,tmp_path/'clip.mov',99,locked=locked)
    before=spans(w)
    drag_edge(w,'right',-2 if locked else 0)
    assert spans(w)==before


def test_snap_cannot_exceed_available_source(app,make_editor,tmp_path):
    w=make_editor()
    populate(w,tmp_path/'clip.mov',19,source_in=0)
    assert drag_edge(w,'left',1)==1
    assert spans(w)['v']==(21,100,1,80)


@pytest.mark.parametrize('anchor,enabled,expected', [
    ('playhead', True, 97), ('playhead', False, 96),
    ('other-track-cut', True, 97), ('other-track-cut', False, 96),
])
def test_trim_aligns_to_playhead_or_stationary_cut(app,make_editor,tmp_path,anchor,enabled,expected):
    w = make_editor()
    p = populate(w,tmp_path/'clip.mov',50)
    if anchor == 'playhead':
        w.seek_frame(97)
    else:
        p.clips.append(Clip('upper','src',p.video_tracks[1],97,0,40))
        p.validate()
        w.refresh()
    if not enabled:
        w.toggle_snapping()
    before = spans(w)
    assert drag_edge(w,'right',-4) == expected - 100
    after = spans(w)
    assert after['v'] == (20,expected,20,expected)
    if anchor == 'other-track-cut':
        assert after['upper'] == before['upper']
    w.undo()
    assert spans(w) == before
    w.redo()
    assert spans(w) == after


def test_trim_playhead_moving_mid_drag_cannot_change_snap_at_drop(app,make_editor,tmp_path):
    w = make_editor()
    populate(w,tmp_path/'clip.mov',50)
    w.seek_frame(97)
    timeline = w.timeline
    rect = timeline.rect_for(w.project.clips[0])
    press = QPoint(int(rect.right()-1),int(rect.center().y()))
    release = QPoint(press.x()-round(4*timeline.scale),press.y())
    QTest.mousePress(timeline,Qt.MouseButton.LeftButton,pos=press)
    QTest.mouseMove(timeline,release)
    assert timeline.trim_drag.delta == -3
    # The display clock can advance without changing the project.
    timeline.playhead = 95
    QTest.mouseRelease(timeline,Qt.MouseButton.LeftButton,pos=release)
    assert spans(w)['v'][1] == 97


def test_linked_trim_does_not_snap_to_partner_original_boundary(app,make_editor,tmp_path):
    w = make_editor()
    populate(w,tmp_path/'clip.mov',50,linked=True)
    v = next(c for c in w.project.clips if c.id == 'v')
    QTest.mouseClick(w.timeline,Qt.MouseButton.LeftButton,
                     pos=w.timeline.rect_for(v).center().toPoint())
    assert drag_edge(w,'right',-1) == -1
    assert spans(w)['v'] == spans(w)['a'] == (20,99,20,99)


def snap_guide_visible(timeline, frame, track):
    from PySide6.QtCore import QRect
    from lumen.model import Clip

    x = round(88 + frame * timeline.scale)
    y = round(timeline.rect_for(Clip("sample", "src", track, 0, 0, 1)).center().y())
    # Sample an otherwise empty lane, not the dragged rectangle or marker.
    pixels = timeline.grab(QRect(x, y, 1, 1)).toImage()
    return any(pixels.pixelColor(i, j).name() == "#9cffe2"
               for i in range(pixels.width()) for j in range(pixels.height()))


@pytest.mark.parametrize("edge,raw,target,expected,snapping,neighbor,linked", [
    ("left", 3, 24, 24, True, False, False),
    ("right", -4, 97, 97, True, False, True),
    ("right", -4, 97, 96, False, False, False),
    ("right", 1, 102, 101, True, True, False),
    ("left", 1, 19, 21, True, False, False),
])
def test_trim_snap_guide_matches_validated_edge(
        app, make_editor, tmp_path, edge, raw, target, expected, snapping, neighbor, linked):
    w = make_editor()
    project = populate(w, tmp_path / "source.mov", target, linked=linked, neighbor=neighbor,
                       source_in=0 if target == 19 else 20)
    w.seek_frame(10)
    if not snapping:
        w.toggle_snapping()
    tl = w.timeline
    tl.scale = 2
    clip = project.clips[0]
    empty_track = project.video_tracks[1]
    rect = tl.rect_for(clip)
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=rect.center().toPoint())
    x = rect.left() + 1 if edge == "left" else rect.right() - 1
    press = QPoint(int(x), round(rect.center().y()))
    release = press + QPoint(round(raw * tl.scale), 0)
    before, revision = spans(w), w.revision

    for cancel in (True, False):
        QTest.mousePress(tl, Qt.MouseButton.LeftButton, pos=press)
        QTest.mouseMove(tl, release)
        assert tl.trim_drag.candidate is not None and not tl.trim_drag.error
        boundary = "start" if edge == "left" else "end"
        assert getattr(tl.trim_drag.candidate, boundary) == expected
        assert snap_guide_visible(tl, target, empty_track) == (expected == target)
        if neighbor:
            assert snap_guide_visible(tl, expected, empty_track)
        if cancel:
            QTest.keyClick(tl, Qt.Key.Key_Escape)
        QTest.mouseRelease(tl, Qt.MouseButton.LeftButton, pos=release)
        assert not snap_guide_visible(tl, target, empty_track)
        if cancel:
            assert spans(w) == before and w.revision == revision
    assert getattr(w.project.clips[0], boundary) == expected
    assert w.revision == revision + 1
