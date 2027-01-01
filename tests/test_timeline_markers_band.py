"""Independent annotation lane: no clip hit-layout changes or hidden seeks."""
from copy import deepcopy

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from lumen.i18n import set_locale, tr
from lumen.model import Clip, Editor, Media, Project, TimelineMarker
from lumen.ui import Timeline
from lumen.ui_timeline_marker_band import (MARKER_BAND_TOP, MARKER_BAND_BOTTOM,
    marker_at, marker_rect, marker_tooltip)
from test_speed_ui import app, window
from test_clip_multiselection_timeline import mouse


@pytest.fixture
def band(app, monkeypatch):
    set_locale('en')
    w = Timeline()
    p = Project(media=[Media('m', '/not-decoded.mp4', 'Media', 10, 640, 360, True, False)],
        clips=[Clip('c', 'm', 0, 0, 0, 60)], timeline_markers=[
            TimelineMarker('p', '<b>Point</b>', '<img src="file:///private">', 'yellow', 10),
            TimelineMarker('r', 'Range', 'Some notes', 'blue', 30, 50),
            TimelineMarker('o', 'Outside', '', 'red', 1000),
            TimelineMarker('partial', 'Long range', '', 'green', 55, 1000),
        ])
    monkeypatch.setattr(w.waveforms, 'request', lambda *_: None)
    w.set_project(p); w.resize(800, 420); w.show(); app.processEvents()
    yield w
    w.close(); w.deleteLater(); app.processEvents()


def test_existing_tracks_locks_captions_stickers_geometry_unchanged(band):
    assert band.project.timeline_rows == [1,0,2,3]
    assert band.project.clips[0].track == 0
    vtop = band.video_tracks_top()
    # Center-anchored timeline leaves generous open blank drop space above the top track.
    assert vtop >= 34 + 68
    assert band.rect_for(band.project.clips[0]).y() == vtop + 53
    # Mute and lock now share the gutter. Test lane ownership and separation
    # rather than the retired one-button width.
    track_left = band.rect_for(band.project.clips[0]).left()
    assert len(band.track_lock_buttons) == len(band.project.all_tracks)
    for row, track in enumerate(band.project.timeline_rows):
        lock = band.findChild(QPushButton, f"trackEditLock{track}")
        mute = band.findChild(QPushButton, f"trackMute{track}")
        top = vtop + 53 * row
        for button in (mute, lock):
            assert button.isVisible() and button.isCheckable() and button.accessibleName()
            box = button.geometry()
            assert box.isValid() and 0 <= box.left() <= box.right() < track_left
            assert top <= box.top() <= box.bottom() < top + 53
        assert not mute.geometry().intersects(lock.geometry())
    from lumen.model import Caption, Overlay
    # Subtitles and stickers share unified upper overlay lanes right above the centered V1 main track
    v1_top = band.main_track_y()
    cap_r = band.caption_rect(Caption('caption', 0, 10, 'Caption'))
    ov_r = band.overlay_rect(Overlay('overlay', '/unused.png', 'sticker', 0, 10))
    assert 34 <= cap_r.top() < cap_r.bottom() <= v1_top
    assert 34 <= ov_r.top() < ov_r.bottom() <= v1_top
    # Markers are pinned directly onto the top time ruler (y = 0..33)
    assert MARKER_BAND_TOP == 0 and MARKER_BAND_BOTTOM == 33 and band.minimumHeight() >= 34 + 4 * 53
    assert '4' in band.accessibleDescription() and 'Timeline markers' in band.accessibleDescription()


@pytest.mark.parametrize('scale', [1, 4, 20])
def test_marker_geometry_scale_and_no_duration_or_scroll_extension(band, scale):
    band.scale = scale; band.set_project(band.project)
    assert band.project.duration_frames == 60
    assert band.minimumWidth() == max(700, int(150 + 120 * scale))
    for marker in band.project.timeline_markers:
        rect = marker_rect(band, marker)
        if marker.id == 'o':
            assert rect.isEmpty(); continue
        assert rect.left() == 88 + marker.start_frame * scale
        assert MARKER_BAND_TOP <= rect.top() < rect.bottom() <= MARKER_BAND_BOTTOM
        assert rect.right() <= 88 + band.project.duration_frames * scale + 2
        assert not rect.intersects(band.rect_for(band.project.clips[0]))


def test_marker_click_and_doubleclick_emit_only_marker_ids(band):
    clicks, edits, seeks, clips, transitions = [], [], [], [], []
    band.marker_selected.connect(clicks.append); band.marker_edit_requested.connect(edits.append)
    band.seeked.connect(seeks.append); band.selected.connect(clips.append)
    band.transition_selected.connect(transitions.append)
    before = deepcopy(band.project.to_dict())
    p = marker_rect(band, band.project.timeline_markers[0]).center()
    mouse(band, QEvent.Type.MouseButtonPress, p)
    mouse(band, QEvent.Type.MouseButtonRelease, p, buttons=Qt.MouseButton.NoButton)
    mouse(band, QEvent.Type.MouseButtonDblClick, p)
    assert clicks == ['p'] and edits == ['p']
    assert not seeks and not clips and not transitions and band.drag is None and band.trim_drag is None
    assert band.project.to_dict() == before


def test_empty_band_click_never_falls_through_to_seek(band):
    seeks = []; band.seeked.connect(seeks.append)
    # Clicking left ruler gutter never seeks; clicking empty ruler seeks playhead normally
    mouse(band, QEvent.Type.MouseButtonPress, QPointF(20, MARKER_BAND_TOP + 10))
    assert seeks == []
    mouse(band, QEvent.Type.MouseButtonPress, QPointF(700, MARKER_BAND_TOP + 10))
    assert len(seeks) == 1


def test_same_frame_records_remain_individual_and_tooltips_escape_markup(band):
    band.project.timeline_markers.append(TimelineMarker('same', 'Twin', 'literal <script>', 'pink', 10))
    point = marker_rect(band, band.project.timeline_markers[0]).topLeft() + QPointF(2, 2)
    assert marker_at(band, point).id == 'same'  # deterministic topmost record
    assert len(band.project.timeline_markers) == 5
    tooltip = marker_tooltip(band, band.project.timeline_markers[0])
    assert '&lt;b&gt;Point&lt;/b&gt;' in tooltip and '&lt;img' in tooltip
    assert '<img' not in tooltip and 'file:///private' in tooltip
    assert marker_at(band, QPointF(point.x(), 34)) is None


def test_unknown_old_selection_reconciles_on_project_switch(band):
    band.marker_selection = 'p'
    band.set_project(Project())
    assert band.marker_selection == ''


def test_paint_and_hit_do_not_revalidate_annotation_text(band, app, monkeypatch):
    import lumen.timeline_markers as model_markers
    def forbidden(*_args, **_kwargs):
        raise AssertionError('Validated UI metadata must not rescan text per painted record')
    monkeypatch.setattr(model_markers, 'validate_timeline_marker', forbidden)
    rect = marker_rect(band, band.project.timeline_markers[0])
    assert marker_at(band, rect.center()) is not None
    assert not band.grab().isNull()


def test_track_mute_header_announces_its_lane_and_action(window, app):
    w = window
    w.show()
    app.processEvents()
    # Use a video lane with a real clip in the normal editor fixture.
    button = w.timeline.findChild(QPushButton, "trackMute0")
    assert button.isVisible() and not button.isChecked()
    assert button.accessibleName() == tr("Mute track {track}", track="V1 / A1")
    assert button.accessibleDescription() == tr("Mute all on this track")

    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    # Track mute is independent of each clip's own mute toggle.
    assert button.isChecked() and 0 in w.project.muted_tracks and w.project.clips[0].muted
    assert not w.project.clip_manually_muted(w.project.clips[0])
    try:
        set_locale("zh-CN")
        assert button.accessibleName() == "\u9759\u97f3\u8f68\u9053 V1 / A1"
        assert button.accessibleDescription() == tr("Unmute all on this track")
        assert button.text() == "M"
        w.undo()
        assert not button.isChecked() and not w.project.clip_manually_muted(w.project.clips[0])
        assert 0 not in w.project.muted_tracks and not w.project.clips[0].muted
        assert button.accessibleDescription() == tr("Mute all on this track")
    finally:
        set_locale("en")
