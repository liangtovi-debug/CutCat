"""The toolbar must not push the track viewport or decoded sample meter off screen."""
from copy import deepcopy
from itertools import combinations
from struct import pack

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest

from test_ui import app, window


def bounds(widget, window):
    assert widget.isVisible() and not widget.rect().isEmpty()
    visible = widget.visibleRegion()
    assert visible.boundingRect() == widget.rect(), (widget.objectName(), widget.rect(), visible.boundingRect())
    rect = QRect(widget.mapTo(window, QPoint()), widget.size())
    assert window.rect().contains(rect), rect
    return rect


def check_workspace(w):
    tracks = bounds(w.timeline_scroll, w)
    meter = bounds(w.audio_meter, w)
    assert tracks.right() < meter.left() and tracks.top() == meter.top()
    assert meter.width() >= 78 and meter.height() >= 130
    anchors = [w.select_tool_button, w.razor_tool_button, w.ripple_trim_button, w.split_clip_button,
               w.delete_clips_button, w.snapping_button, w.timecode_label, w.track_height_button,
               w.zoom_slider, w.video_transition_button]
    rects = [bounds(widget, w) for widget in anchors]
    assert max(r.bottom() for r in rects) < tracks.top()
    assert all(not a.intersects(b) for a, b in combinations(rects, 2))
    assert w.timecode_label.width() >= w.timecode_label.sizeHint().width()
    assert w.zoom_slider.width() >= max(96, w.zoom_slider.minimumSizeHint().width())
    # Read pixels from the whole workspace. Grabbing the meter itself could
    # paint a healthy-looking widget entirely outside the window.
    w.audio_meter.accept_pcm(w.timeline, pack('<hh', 16384, 1024))
    try:
        image = w.grab().toImage()
        scale = image.devicePixelRatio()
        green_rows = []
        for fraction in (.21, .48):
            x = meter.x() + 7 + (meter.width() - 14) * fraction
            green_rows.append(sum(image.pixelColor(int(x * scale), int(y * scale)).name() == '#63d9a0'
                                  for y in range(meter.top(), meter.bottom())))
        assert green_rows[0] > green_rows[1] > 10, green_rows
    finally:
        w.audio_meter.release_pcm(w.timeline)


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_timeline_and_both_sample_bars_fit_window(window, app, language):
    w = window
    w.set_ui_language(language, persist=False)
    w.show()
    before = deepcopy(w.project)
    for width, height in [(1366, 768), (1000, 760), (1000, 700)]:
        w.resize(width, height)
        QTest.qWait(50)
        assert w.size().toTuple() == (width, height)
        check_workspace(w)
    assert w.project == before and not w.editor.can_undo


def page(w):
    bar = w.timeline_tools
    row = bounds(bar, w)
    assert bounds(w.snapping_button, w).right() < row.left() < row.right() < bounds(w.timecode_label, w).left()
    buttons = [b for b in bar.buttons if not b.visibleRegion().isEmpty()]
    assert buttons
    shown = buttons + [arrow for arrow in (bar.previous, bar.next) if arrow.isVisible()]
    rects = [bounds(b, w) for b in shown]
    assert all(row.contains(r) for r in rects)
    assert all(not a.intersects(b) for a, b in combinations(rects, 2))
    for button in buttons:
        assert button.width() >= button.sizeHint().width()
        assert button.height() >= button.minimumHeight()
    return tuple(buttons)


@pytest.mark.parametrize('language', ['en', 'zh-CN'])
def test_whole_tool_pages_click_tab_resize_and_translation(window, app, language):
    w = window
    w.set_ui_language(language, persist=False)
    w.resize(1000, 760)
    w.show()
    w.activateWindow()
    QTest.qWait(80)
    before = deepcopy(w.project)
    bar = w.timeline_tools
    assert bar.buttons == (w.add_video_track_button, w.add_audio_track_button, w.add_fx_track_button,
                           w.add_adj_layer_button, w.voiceover_button, w.group_clips_button,
                           w.compound_clip_button, w.palette_button, w.keyframe_dock_button)
    names = ('显示上一组时间线工具', '显示下一组时间线工具') if language == 'zh-CN' else (
        'Show previous timeline tools', 'Show next timeline tools')
    assert (bar.previous.accessibleName(), bar.next.accessibleName()) == names
    first = page(w)
    if first != bar.buttons:
        assert not bar.previous.isEnabled() and bar.next.isEnabled()
        seen = list(first)
        while bar.next.isEnabled():
            QTest.mouseClick(bar.next, Qt.MouseButton.LeftButton)
            app.processEvents()
            visible = page(w)
            assert not set(visible).intersection(seen)
            seen.extend(visible)
        assert tuple(seen) == bar.buttons and bar.previous.isEnabled()
        for _ in bar.buttons:
            if not bar.previous.isEnabled():
                break
            QTest.mouseClick(bar.previous, Qt.MouseButton.LeftButton)
            app.processEvents()
            page(w)
        assert page(w) == first
        # Space on a paging arrow must keep focus on the toolbar even
        # if the arrow becomes disabled after revealing the last page.
        bar.next.setFocus(Qt.FocusReason.TabFocusReason)
        for _ in bar.buttons:
            if not bar.next.isEnabled():
                break
            QTest.keyClick(bar.next, Qt.Key.Key_Space)
            app.processEvents()
        assert not bar.next.isEnabled() and w.focusWidget() in page(w)
    enabled = [b for b in bar.buttons if b.isEnabled()]
    enabled[0].setFocus(Qt.FocusReason.TabFocusReason)
    for button in enabled[1:]:
        QTest.keyClick(w.focusWidget(), Qt.Key.Key_Tab)
        app.processEvents()
        assert w.focusWidget() is button and button in page(w), button.text()
    for button in reversed(enabled[:-1]):
        QTest.keyClick(w.focusWidget(), Qt.Key.Key_Backtab)
        app.processEvents()
        assert w.focusWidget() is button and button in page(w), button.text()
    w.resize(1366, 768)
    QTest.qWait(40)
    if bar.width() >= bar.sizeHint().width():
        assert page(w) == bar.buttons and not bar.previous.isVisible() and not bar.next.isVisible()
    enabled[-1].setFocus(Qt.FocusReason.TabFocusReason)
    w.resize(1000, 760)
    w.set_ui_language('en' if language == 'zh-CN' else 'zh-CN', persist=False)
    QTest.qWait(40)
    assert enabled[-1] in page(w) and w.focusWidget() is enabled[-1]
    assert names != (bar.previous.accessibleName(), bar.next.accessibleName())
    check_workspace(w)
    assert w.project == before and not w.editor.can_undo
