"""Real Qt event routing with a stale timeline selection. No media playback."""
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QInputMethodEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QWidget

from lumen.i18n import set_locale
from test_ui import app, window, populate, pump_until

KEYS = (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)


def state(w):
    return deepcopy((w.project.to_dict(), w.revision, w.dirty, w.editor._undo, w.editor._redo))


class Trace(QObject):
    def __init__(self, w):
        super().__init__(w)
        self.w = w
        self.source = 'setup'
        self.actions = 0
        self.keys = []
        self.names = {w: 'editor', w.timeline: 'timeline', w.media_tree: 'tree',
                      w.media_tree.viewport(): 'tree.viewport', w.bin: 'bin',
                      w.bin.viewport(): 'bin.viewport', w.media_search: 'search',
                      w.delete_clips_button: 'delete-button', w.video: 'video'}

    def record(self, event, target=None, **extra):
        path = os.environ.get('FOCUS_LOG')
        if not path:
            return
        w = self.w
        app = QApplication.instance()
        focus = app.focusWidget()
        def label(widget):
            if widget is None:
                return None
            return self.names.get(widget, type(widget).__name__)
        data = dict(test=os.environ.get('PYTEST_CURRENT_TEST', '').split(' ')[0],
                    qt=app.platformName(), source=self.source, event=event,
                    active=label(app.activeWindow()), host=label(QWidget.window(w)),
                    current=w._preview_tab_is_current(), focus=label(focus),
                    target=label(target), proxy=label(target.focusProxy()) if target else None,
                    visible=target.isVisible() if target else None,
                    focused=target.hasFocus() if target else None,
                    popup=label(app.activePopupWidget()), modal=label(app.activeModalWidget()),
                    preedit=bool(w.shortcuts._composing), clips=len(w.project.clips),
                    revision=w.revision, actions=self.actions, **extra)
        with Path(path).open('a', encoding='utf8') as f:
            print(json.dumps(data, sort_keys=True), file=f)

    def command(self):
        self.actions += 1
        self.record('edit.delete')

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.KeyPress and isinstance(obj, QWidget) and event.key() in KEYS:
            self.keys.append((obj, event.key()))
            self.record('keypress', obj, key=Qt.Key(event.key()).name)
        return False

    def press(self, obj, key):
        self.source = 'QTest.' + key.name
        count = len(self.keys)
        QTest.keyClick(obj, key)
        QApplication.processEvents()
        assert self.keys[count] == (obj, key)
        self.record('after', obj)


@pytest.fixture
def trace(app, window):
    observer = Trace(window)
    window.shortcuts.actions['edit.delete'].triggered.connect(observer.command)
    app.installEventFilter(observer)
    try:
        yield observer
    finally:
        app.removeEventFilter(observer)
        window.shortcuts.actions['edit.delete'].triggered.disconnect(observer.command)


def activate(app, w, control):
    host = QWidget.window(w)
    host.show()
    host.activateWindow()
    app.setActiveWindow(host)
    control.setFocus()
    pump_until(app, lambda: app.activeWindow() is host and app.focusWidget() is control)
    assert w.isVisible() and control.isVisible() and control.hasFocus()


@pytest.mark.parametrize('source', ['direct', 'action', 'Delete', 'Backspace'])
def test_cleared_focus_never_authorizes_timeline_delete(window, tmp_path, app, trace, source):
    w = window
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    before = state(w)
    w.timeline.clearFocus()
    app.processEvents()
    trace.source = source
    trace.record('no-focus', w.timeline)
    assert app.activeWindow() is w and app.focusWidget() is None
    assert w.shortcuts.actions['edit.delete'].isEnabled()
    if source == 'direct':
        w.delete_active_selection()
    elif source == 'action':
        w.shortcuts.actions['edit.delete'].trigger()
    else:
        trace.press(w.timeline, getattr(Qt.Key, 'Key_' + source))
    trace.record('after-clear', w.timeline)
    assert state(w) == before
    assert trace.actions == int(source == 'action')


def test_collapsed_tree_is_not_a_delete_target(window, tmp_path, app, trace):
    w = window
    populate(w, tmp_path)
    folder = w.editor.create_media_bin('Bin')
    w.refresh()
    activate(app, w, w.timeline)
    assert not w.media_tree.isVisible()
    w.media_tree.itemDoubleClicked.emit(w.media_tree.topLevelItem(2), 0)
    assert w.media_scope == folder.id
    before = state(w)
    w.timeline.clearFocus()
    app.processEvents()
    assert app.focusWidget() is None
    w.media_tree.setFocus()
    app.processEvents()
    trace.source = 'collapsed-direct'
    trace.record('after-setFocus', w.media_tree)
    # Some backends grant a hidden tree logical focus. Neither state
    # establishes a visible target for a destructive command.
    assert not w.media_tree.isVisible() and app.focusWidget() in (None, w.media_tree)
    w.delete_active_selection()
    trace.record('after-direct', w.media_tree)
    assert state(w) == before


def reveal_tree(w, app):
    w.open_asset_panel('media')
    drawer = w.media_organize_drawer.header_button
    app.processEvents()
    assert drawer.isVisible()
    if not drawer.isChecked():
        QTest.mouseClick(drawer, Qt.MouseButton.LeftButton)
    pump_until(app, w.media_tree.isVisible)


@pytest.mark.parametrize('mode', ['simple', 'professional'])
@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_real_media_focus_then_timeline_keys(window, tmp_path, app, trace, mode, locale):
    w = window
    w.set_workspace_mode(mode)
    set_locale(locale)
    clip = populate(w, tmp_path)
    w.editor.create_media_bin('Bin')
    w.refresh()
    w.resize(1280, 800)
    activate(app, w, w.timeline)
    reveal_tree(w, app)
    assert w.workspace_mode == mode
    before = state(w)
    for control, owner in ((w.media_tree, w.media_tree), (w.media_tree.viewport(), w.media_tree),
                           (w.bin, w.bin), (w.bin.viewport(), w.bin), (w.media_search, w.media_search)):
        w.media_scroll.ensureWidgetVisible(owner)
        app.processEvents()
        control.setFocus()
        app.processEvents()
        trace.source = 'media'
        trace.record('requested', control, owner=trace.names[owner], locale=locale, mode=mode)
        assert control.isVisible() and not control.visibleRegion().isEmpty()
        assert app.activeWindow() is w and app.focusWidget() is owner and owner.hasFocus()
        assert control is owner or control.focusProxy() is owner
        assert w.selected_clip_ids == (clip.id,)
        for key in KEYS:
            trace.press(control, key)
            assert state(w) == before and trace.actions == 0
        trace.source = 'media-direct'
        w.delete_active_selection()
        assert state(w) == before
    for key in KEYS:
        w.select_clip(clip.id)
        activate(app, w, w.timeline)
        n = trace.actions
        trace.press(w.timeline, key)
        assert trace.actions == n + 1 and not w.project.clips
        assert len(w.editor._undo) == len(before[3]) + 1
        w.undo()
        assert w.project.to_dict() == before[0]
        w.redo()
        assert not w.project.clips
        w.undo()
        assert w.project.to_dict() == before[0]


@pytest.mark.parametrize('target', ['header', 'mismatch', 'search', 'inactive', 'ime', 'popup', 'modal'])
def test_protected_contexts(window, app, tmp_path, trace, target):
    w = window
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    before = state(w)
    obj = w.timeline
    other = None
    try:
        if target == 'header':
            obj = w.timeline.track_lock_buttons[1]
            activate(app, w, obj)
        elif target == 'mismatch':
            obj = w.bin
            assert obj.isVisible() and app.focusWidget() is w.timeline
        elif target == 'search':
            w.media_search.setText('ABC')
            activate(app, w, w.media_search)
            obj = w.media_search
        elif target == 'ime':
            w.timeline.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled)
            app.sendEvent(w.timeline, QInputMethodEvent('拼音', []))
            assert w.shortcuts._composing is w.timeline
        elif target == 'popup':
            other = QMenu(w)
            other.addAction('Local')
            other.popup(w.mapToGlobal(w.rect().center()))
            pump_until(app, lambda: app.activePopupWidget() is other)
        else:
            other = QDialog(w)
            other.setModal(target == 'modal')
            other.show()
            other.activateWindow()
            app.setActiveWindow(other)
            pump_until(app, lambda: app.activeWindow() is other)
            assert (app.activeModalWidget() is other) == (target == 'modal')
        for key in KEYS:
            trace.press(obj, key)
            assert state(w) == before and not trace.actions
        if target == 'search':
            assert w.media_search.text() == 'AB'
        if target != 'mismatch':
            trace.source = 'protected-direct'
            w.delete_active_selection()
            trace.record('after-direct', obj)
            assert state(w) == before
    finally:
        if target == 'ime':
            app.sendEvent(w.timeline, QInputMethodEvent('', []))
        if other:
            other.close()
            app.processEvents()


def test_tab_ownership_and_switch(window, tmp_path, app, trace):
    from lumen.ui_project_tabs import project_tab_host
    from lumen.ui import MainWindow
    from PySide6.QtCore import QSettings
    w = window
    populate(w, tmp_path)
    host = project_tab_host(w)
    trace.names[host] = 'tabs'
    settings = QSettings(str(tmp_path/'other.ini'), QSettings.Format.IniFormat)
    other = MainWindow(workspace_settings=settings, shortcut_settings=settings)
    try:
        host.add_draft(other)
        populate(other, tmp_path)
        activate(app, other, other.timeline)
        trace.names[other.timeline] = 'other.timeline'
        assert not w.isVisible() and other._preview_tab_is_current()
        before, second = state(w), state(other)
        trace.source = 'wrong-tab'
        w.delete_active_selection()
        w.shortcuts.actions['edit.delete'].trigger()
        for key in KEYS:
            trace.press(w.timeline, key)
            assert state(w) == before and state(other) == second
        host.tabs.setCurrentWidget(w)
        activate(app, w, w.timeline)
        trace.press(w.timeline, KEYS[0])
        assert not w.project.clips and state(other) == second
        w.undo()
        assert w.project.to_dict() == before[0]
    finally:
        other.dirty = False
        other.close()
        app.processEvents()
        host.hide()


@pytest.mark.parametrize('source', ['toolbar', 'menu', 'locked'])
def test_explicit_delete_and_track_lock(window, tmp_path, app, trace, source):
    w = window
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    if source == 'locked':
        w.toggle_track_edit_lock(0, True)
        assert w.selection_edit_locked()
        before = state(w)
        for key in KEYS:
            trace.press(w.timeline, key)
        w.delete_active_selection()
        w.shortcuts.actions['edit.delete'].trigger()
        assert state(w) == before
        return
    before = state(w)
    trace.source = source
    if source == 'toolbar':
        activate(app, w, w.bin)
        assert w.delete_clips_button.isVisible() and w.delete_clips_button.isEnabled()
        QTest.mouseClick(w.delete_clips_button, Qt.MouseButton.LeftButton)
    else:
        w.shortcuts.actions['edit.delete'].trigger()
    app.processEvents()
    trace.record('explicit', w.delete_clips_button if source == 'toolbar' else w.timeline)
    assert not w.project.clips and len(w.editor._undo) == len(before[3]) + 1
    w.undo()
    assert w.project.to_dict() == before[0]


def test_palette_keeps_text_keys_and_runs_explicit_command(window, tmp_path, app, trace):
    from lumen.ui_command_palette import CommandPaletteDialog
    w = window
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    before = state(w)
    dialog = CommandPaletteDialog(w)
    dialog.setModal(True)
    dialog.show()
    try:
        dialog.activateWindow()
        app.setActiveWindow(dialog)
        dialog.search.setText('add video trackX')
        dialog.search.setFocus()
        pump_until(app, lambda: app.focusWidget() is dialog.search)
        trace.names[dialog.search] = 'palette.search'
        trace.press(dialog.search, KEYS[1])
        assert dialog.search.text() == 'add video track' and dialog.results.count() == 1
        assert state(w) == before and trace.actions == 0
        count = len(w.project.video_tracks)
        QTest.keyClick(dialog.search, Qt.Key.Key_Return)
        app.processEvents()
        assert len(w.project.video_tracks) == count + 1 and len(w.project.clips) == 1
        w.undo()
        assert w.project.to_dict() == before[0]
    finally:
        dialog.close()


@pytest.mark.parametrize('origin', ['timeline', 'changed', 'bin', 'enter'])
def test_menu_click_with_timeline_focus(window, tmp_path, app, trace, origin):
    w = window
    # Exercise the real in-window menu used by the multi-project host.
    w.menuBar().setNativeMenuBar(False)
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    if origin == 'bin':
        activate(app, w, w.bin)
    before = state(w)
    action = w.shortcuts.actions['edit.delete']
    menu, = [m for m in w.menuBar().findChildren(QMenu) if action in m.actions()]
    menu.aboutToShow.connect(lambda: trace.record('show', menu, selected=menu.activeAction() is action))
    menu.aboutToHide.connect(lambda: trace.record('hide', menu, selected=menu.activeAction() is action))
    menu.triggered.connect(lambda triggered: trace.record('trigger', menu, selected=triggered is action))
    trace.source = 'menu-click'
    bar = w.menuBar()
    assert bar.isVisible()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.actionGeometry(menu.menuAction()).center())
    try:
        pump_until(app, lambda: menu.isVisible() and app.activePopupWidget() is menu)
        rect = menu.actionGeometry(action)
        assert action.isEnabled() and not rect.isEmpty()
        trace.record('menu-open', menu)
        if origin == 'changed':
            w.editor.create_media_bin('New folder')
            before = state(w)
        if origin == 'enter':
            menu.setActiveAction(action)
            QTest.keyClick(menu, Qt.Key.Key_Return)
        else:
            QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=rect.center())
        app.processEvents()
        trace.record('menu-close', w.timeline)
        assert trace.actions == 1
        if origin in ('changed', 'bin'):
            assert state(w) == before
            return
        assert not w.project.clips
        w.undo()
        assert w.project.to_dict() == before[0]
    finally:
        menu.close()


def test_fx_track_delete_uses_own_identity(window, tmp_path, app, trace):
    from lumen.model import ClipEffect
    w = window
    populate(w, tmp_path)
    fx = w.editor.add_effect_clip([ClipEffect('fx', 'negative', 1)], start=0, duration=8)
    w.changed()
    w.clear_clip_selection()
    w.select_effect_track_clip(fx.id)
    activate(app, w, w.timeline)
    assert not w.selected_clip_ids and w.selected_effect_track_clip().id == fx.id
    before = state(w)
    assert w.shortcuts.actions['edit.delete'].isEnabled()
    trace.press(w.timeline, KEYS[1])
    assert not w.project.effect_clips and len(w.project.clips) == 1
    w.undo()
    assert w.project.to_dict() == before[0]


def test_picker_and_remapped_delete(window, tmp_path, app, trace):
    w = window
    populate(w, tmp_path)
    activate(app, w, w.timeline)
    before = state(w)
    w.video.start_color_pick(lambda *_: None)
    try:
        pump_until(app, lambda: app.focusWidget() is w.video)
        assert w.video.is_color_picking()
        trace.press(w.video, KEYS[0])
        assert state(w) == before and not trace.actions
    finally:
        w.video.cancel_color_pick()
    w.shortcuts.set_bindings('edit.delete', ('F12',))
    activate(app, w, w.media_search)
    QTest.keyClick(w.media_search, Qt.Key.Key_F12)
    assert state(w) == before
    activate(app, w, w.timeline)
    trace.press(w.timeline, KEYS[0])
    assert state(w) == before
    trace.source = 'remapped'
    QTest.keyClick(w.timeline, Qt.Key.Key_F12)
    assert not w.project.clips and trace.actions == 1
    w.undo()
    assert w.project.to_dict() == before[0]


def test_same_ids_in_another_editor_have_no_fx_owner(window, tmp_path, app, trace):
    from lumen.model import ClipEffect, Editor
    w = window
    populate(w, tmp_path)
    fx = w.editor.add_effect_clip([ClipEffect('fx', 'negative', 1)], start=0, duration=8)
    w.changed()
    w.select_effect_track_clip(fx.id)
    activate(app, w, w.timeline)
    w.editor = Editor(deepcopy(w.project))
    w.refresh()
    activate(app, w, w.timeline)
    before = state(w)
    for key in KEYS:
        trace.press(w.timeline, key)
        assert state(w) == before
    assert not w.timeline.effect_clip_selection and w.selected_effect_track_clip() is None


def test_canvas_reselection_owns_delete(window, tmp_path, app, trace):
    from lumen.model import Overlay, OverlayKeyframe
    from lumen.sticker_assets import load_sticker
    from PySide6.QtGui import QImage, QColor
    w = window
    clip = populate(w, tmp_path)
    path = tmp_path / 'square.png'
    image = QImage(128, 128, QImage.Format.Format_RGBA8888)
    image.fill(QColor('#dd5533'))
    assert image.save(str(path))
    ov = w.editor.add_overlay(Overlay(id='target', asset_path=str(path), asset_sha256=load_sticker(path).digest,
                                      start=0, duration=30, keyframes=[OverlayKeyframe(0, 60, 60, 1, 1)]))
    w.changed()
    w.select_overlay(ov.id)
    w.select_clip(clip.id)
    assert not w.canvas_gizmo_button.isChecked()
    activate(app, w, w.timeline)
    before = state(w)
    rect = w.video._active_gizmo_rect()
    from PySide6.QtCore import QPointF
    point = QPointF(rect.left() + 124 * rect.width() / w.project.width,
                    rect.top() + 124 * rect.height() / w.project.height)
    ctl = w.video._canvas_items_controller
    assert ctl._hit_test(point, rect)[:2] == ('overlay', ov.id)
    QTest.mouseClick(w.video, Qt.MouseButton.LeftButton, pos=point.toPoint())
    app.processEvents()
    assert app.focusWidget() is w.video and not ctl.is_dragging()
    assert state(w) == before
    assert w.active_selection_type == 'overlay' and w.timeline.overlay_selection == ov.id
    trace.press(w.video, Qt.Key.Key_Delete)
    assert [c.id for c in w.project.clips] == [clip.id] and not w.project.overlays
    w.undo()
    assert w.project.to_dict() == before[0]


def test_blank_timeline_does_not_delete_unhighlighted_transition(window, tmp_path, app, trace, monkeypatch):
    from lumen.model import Clip, Editor, Project
    from lumen.ui_video_transition import transition_rect
    import lumen.video_transition_render as render
    import lumen.video_transition_sources as sources
    monkeypatch.setattr(render, 'validate_transition_sources', lambda *_: None)
    monkeypatch.setattr(sources, 'prepare_transition_source_certificate', lambda *args, **kwargs: ())
    monkeypatch.setattr(sources, 'verify_transition_source_identities', lambda *_: None)
    w = window
    populate(w, tmp_path)
    w.editor = Editor(Project(media=w.project.media, clips=[
        Clip('left', 'source', 0, 0, 20, 30), Clip('right', 'source', 0, 30, 70, 30)]))
    transition = w.editor.add_video_transition('left', 'right', 8)
    w.changed()
    tl = w.timeline
    activate(app, w, tl)
    marker = transition_rect(tl, transition).center().toPoint()
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=marker)
    assert tl.transition_selection == transition.id
    blank = tl.rect_for(w.project.clips[-1]).center().toPoint()
    blank.setX(int(tl.rect_for(w.project.clips[-1]).right()) + 24)
    assert tl.rect().contains(blank)
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=blank)
    app.processEvents()
    assert not tl.transition_selection and tl.hasFocus()
    before = state(w)
    for key in KEYS:
        trace.press(tl, key)
        assert state(w) == before
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=marker)
    assert tl.transition_selection == transition.id
    trace.press(tl, Qt.Key.Key_Delete)
    assert not w.project.video_transitions and len(w.project.clips) == 2
    w.undo()
    assert w.project.to_dict() == before[0]


def test_keyframe_change_inside_open_menu_cannot_redirect_delete(window, tmp_path, app, trace):
    from lumen.model import Overlay, OverlayKeyframe
    from lumen.sticker_assets import load_sticker
    from PySide6.QtGui import QImage, QColor
    w = window
    w.menuBar().setNativeMenuBar(False)
    populate(w, tmp_path)
    asset = tmp_path / 'menu.png'
    image = QImage(16, 16, QImage.Format.Format_RGBA8888)
    image.fill(QColor('#80bbff'))
    assert image.save(str(asset))
    overlay = w.editor.add_overlay(Overlay(
        id='sticker', asset_path=str(asset), asset_sha256=load_sticker(asset).digest, start=0, duration=60,
        keyframes=[OverlayKeyframe(), OverlayKeyframe(25, 50, 0, 1, 1), OverlayKeyframe(50, 90, 10, 1, .8)]))
    w.changed()
    w.select_overlay(overlay.id)
    w.keyframe_toggle.setChecked(True)
    table = w.overlay_keyframes
    table.selectRow(1)
    activate(app, w, table)
    assert table.currentRow() == 1 and table.item(1, 0).data(Qt.ItemDataRole.UserRole) == 25
    action = w.shortcuts.actions['edit.delete']
    menu = w._edit_menu
    bar = w.menuBar()
    trace.source = 'menu-keyframe-changed'
    before = state(w)
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.actionGeometry(menu.menuAction()).center())
    try:
        pump_until(app, lambda: menu.isVisible() and app.activePopupWidget() is menu)
        assert menu.origin and menu.origin[0] is table and action.isEnabled()
        table.selectRow(2)
        assert table.currentRow() == 2 and table.item(2, 0).data(Qt.ItemDataRole.UserRole) == 50
        QTest.mouseClick(menu, Qt.MouseButton.LeftButton, pos=menu.actionGeometry(action).center())
        app.processEvents()
        trace.record('menu-keyframe-close', table)
        assert trace.actions == 1
        assert state(w) == before
    finally:
        menu.close()
