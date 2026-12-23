"""Exercise the actual Qt precision panel, commands, brush canvas and undo."""
from pathlib import Path
from copy import deepcopy

import numpy as np
from PySide6.QtCore import Qt,QPoint
from PySide6.QtWidgets import QDialog
from PySide6.QtTest import QTest
from lumen.beauty import ADVANCED_FIELDS,BODY_FIELDS,SIDE_FIELDS
from lumen.model import Editor
from lumen.ui_beauty_brush import RetouchDialog,open_brush
from test_portrait_precision import fixture,picture,mark,face
from test_ui import app,window,pump_until


def setup(window,app):
    window.editor=Editor(fixture())
    window.refresh()
    window.select_clip('a')
    window.set_ui_language('zh-CN',persist=False)
    window.side_tabs.setCurrentWidget(window.beauty_panel)
    app.processEvents()
    panel=window.beauty_precision
    panel.toggle.setChecked(True)
    return panel


def test_panel_signed_edit_preview_undo_and_restore(window,app,monkeypatch):
    panel=setup(window,app)
    assert set(panel.sliders)==set(ADVANCED_FIELDS)
    assert panel.choice.itemText(0)=='肤质修护'
    previews=[]
    monkeypatch.setattr(window,'_push_live_beauty_preview',lambda c,s:previews.append(s))
    panel.sliders['oil_control'].previewed.emit(.65)
    assert not window.selected_clip().beauty.oil_control
    assert previews[-1].oil_control==.65
    panel.sliders['oil_control'].committed.emit(.65)
    panel.choice.setCurrentIndex(2)
    assert panel.sliders['right_eye_size'].low==-1.
    panel.sliders['right_eye_size'].committed.emit(-.35)
    assert window.selected_clip().beauty.right_eye_size==-.35
    assert window.selected_clip().beauty.left_eye_size==0
    window.undo()
    assert window.selected_clip().beauty.right_eye_size==0.
    window.redo()
    assert window.selected_clip().beauty.right_eye_size==-.35
    panel.reset.click()
    assert not window.selected_clip().beauty.right_eye_size
    assert window.selected_clip().beauty.oil_control==.65
    window.set_ui_language('en',persist=False)
    app.processEvents()
    assert panel.sliders['right_eye_size'].accessibleName()=='Right · Eye size'
    assert panel.choice.itemText(0)=='Skin repair'
    assert not window.test_warnings


def test_body_controls_disabled_until_model_and_no_brush_copy(window,app):
    panel=setup(window,app)
    panel.choice.setCurrentIndex(3)
    window._portrait_assets.discard('body')
    window.refresh_beauty_controls()
    assert all(not panel.sliders[k].isEnabled() for k in BODY_FIELDS)
    window._portrait_assets.add('body')
    window.refresh_beauty_controls()
    assert all(panel.sliders[k].isEnabled() for k in BODY_FIELDS)
    panel.sliders['leg_length'].committed.emit(.55)
    clip=window.selected_clip()
    assert clip.beauty.leg_length==.55
    spec=deepcopy(clip.beauty)
    spec.retouch_strokes=[mark()]
    assert window._commit_beauty_settings(spec,'ok')
    assert window.apply_beauty_preset('peach_vitality')
    assert window.selected_clip().beauty.retouch_strokes==[mark()]
    assert window.selected_clip().beauty.leg_length==.55
    assert window.sync_beauty_to_track()
    assert window.project.clips[1].beauty.leg_length==.55
    assert not window.project.clips[1].beauty.retouch_strokes
    assert window.reset_clip_beauty()
    assert window.selected_clip().beauty.is_default()


def test_canvas_paints_local_points_and_clear(window,app):
    panel=setup(window,app)
    settings=window.selected_clip().beauty
    dlg=RetouchDialog(window,(picture()*255).astype(np.uint8),(face(),),settings)
    try:
        dlg.show()
        app.processEvents()
        dlg.tool.setCurrentIndex(dlg.tool.findData('lighten'))
        box=dlg.canvas
        a=box.rect().center()
        before=box.image.copy()
        QTest.mousePress(box,Qt.MouseButton.LeftButton,pos=a)
        QTest.mouseMove(box,a+QPoint(20,16))
        QTest.mouseRelease(box,Qt.MouseButton.LeftButton,pos=a+QPoint(24,22))
        assert len(dlg.strokes)==1 and len(dlg.strokes[0]['points'])>=2
        assert not settings.retouch_strokes and box.image!=before
        dlg.undo_button.click()
        assert not dlg.strokes and box.image==before
        QTest.mouseClick(box,Qt.MouseButton.LeftButton,pos=a)
        dlg.clear_button.click()
        assert not dlg.strokes
    finally:
        dlg.reject()


def test_brush_worker_commits_once_and_discards_changed_input(window,app,tmp_path,monkeypatch):
    panel=setup(window,app)
    path=tmp_path/'standing.mp4'
    path.write_bytes(b'fixture')
    window.project.media[0].path=str(path)
    window.timeline.playhead=5
    data=(picture()*255).astype(np.uint8).tobytes()
    monkeypatch.setattr('lumen.source_playback.capture_crisp_still_frame',lambda *a,**kw:(320,320,data))
    monkeypatch.setattr('lumen.ui_beauty_brush.detect_faces_rgb_u8',lambda *a,**kw:(face(),))
    def accept(dlg):
        dlg.strokes.append(mark())
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(RetouchDialog,'exec',accept)
    open_brush(window)
    pump_until(app,lambda:not window.jobs)
    assert not window.test_warnings
    assert window.project.clips[0].beauty.retouch_strokes==[mark()]
    window.undo()
    assert window.project.clips[0].beauty.is_default()
    def change(dlg):
        path.write_bytes(b'source changed')
        return accept(dlg)
    monkeypatch.setattr(RetouchDialog,'exec',change)
    open_brush(window)
    pump_until(app,lambda:not window.jobs)
    assert window.project.clips[0].beauty.is_default()
