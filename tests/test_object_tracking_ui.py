"""Cocoa/offscreen coverage of the editor, not a cached composite or a detached model."""
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from threading import Event, get_ident

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from lumen import ui_object_tracking as ui
from lumen.clip_mask import ClipMask, MaskCenterKey
from lumen.i18n import set_locale, tr
from lumen.media import ffmpeg_available
from lumen.model import Caption, Clip, Overlay, OverlayKeyframe, Project
from lumen.sticker_assets import load_sticker
from test_png_sequence_media import _source
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')


def _setup(make_editor, tmp_path, *, lost=False, playhead=0):
    page = make_editor(shortcut_platform='macos')
    frames = np.full((8, 180, 320, 3), (29, 46, 23), dtype=np.uint8)
    texture = np.random.default_rng(248).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    for n, image in enumerate(frames):
        if n != 3 or not lost:
            image[72:112, 90 + 3*n:130 + 3*n] = texture
    media = _source(tmp_path, 'selected', frames)
    top = _source(tmp_path, 'upper', np.full_like(frames, (21, 18, 197)))
    sticker = tmp_path / 'dot.png'
    assert cv2.imwrite(str(sticker), np.full((12, 12, 4), (11, 79, 100, 255), np.uint8))
    project = page.project
    project.width, project.height, project.fps_num, project.fps_den = 320, 180, 24, 1
    project.media.extend([media, top])
    project.clips.extend([Clip(k, m.id, project.video_tracks[i], 0, 0, 8, muted=True)
                          for i, (k, m) in enumerate([('lower', media), ('upper', top)])])
    project.captions.append(Caption('sub', 2, 5, 'Target'))
    project.overlays.append(Overlay('tag', str(sticker), load_sticker(sticker).digest, 1, 6))
    project.validate()
    page.refresh()
    page.select_clip('lower')
    page.timeline.playhead = playhead
    stale = QImage(37, 29, QImage.Format.Format_RGB888)
    stale.fill(QColor('magenta'))
    page.video.image = page.video.proxy_image = stale
    return page


def _open(page, app):
    dialog = ui.open_object_tracker(page)
    assert dialog is not None
    app.processEvents()
    pump(app, lambda: not page.jobs, 'selected clip frame did not load')
    assert dialog.isVisible()
    return dialog


def _draw(dialog, start=0):
    canvas = dialog.canvas
    rect = canvas._image_rect()

    def pos(x, y):
        return QPoint(round(rect.left() + (x + 3*start)*rect.width()/320),
                      round(rect.top() + y*rect.height()/180))
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=pos(90, 72))
    QTest.mouseMove(canvas, pos(130, 112))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=pos(130, 112))
    assert canvas.box_norm == pytest.approx(((110 + 3*start)/320, 92/180, 40/320, 40/180), abs=.005)


def test_reference_is_selected_source_not_stale_video_proxy_or_upper_track(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path, playhead=2)
    before = deepcopy(page.project)
    dialog = _open(page, app)
    try:
        image = dialog.canvas._image
        assert (image.width(), image.height()) == (320, 180)
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(180, 320, 3)
        expected = np.full_like(pixels, (29, 46, 23))
        expected[72:112, 96:136] = np.random.default_rng(248).integers(0, 256, (40, 40, 3), dtype=np.uint8)
        np.testing.assert_array_equal(pixels, expected)
        assert not dialog.track_btn.isEnabled()
        _draw(dialog, 2)
    finally:
        dialog.reject()
    assert page.project == before and not page.editor.can_undo


def test_bind_targets_are_reachable_from_a_clip_selection(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path)
    assert page.selected_caption() is page.selected_overlay() is None
    dialog = _open(page, app)
    try:
        assert dialog.target_combo.count() == 3
        assert not dialog.track_btn.isEnabled()
        _draw(dialog)
        assert dialog.track_btn.isEnabled()
    finally:
        dialog.reject()


def _choose(dialog, kind):
    index = dialog.target_combo.findData(kind)
    assert index >= 0
    dialog.target_combo.setCurrentIndex(index)
    assert dialog.target_combo.currentData() == kind


def _capture(dialog, name):
    QApplication.processEvents()
    visible = {}
    for field in ('intro', 'canvas', 'target_combo', 'hint', 'warning', 'status_lbl', 'close_btn', 'track_btn'):
        widget = getattr(dialog, field)
        box = QRect(widget.mapTo(dialog, QPoint()), widget.size())
        assert widget.isVisible() and not box.isEmpty() and dialog.rect().contains(box), field
        assert widget.visibleRegion().boundingRect() == widget.rect(), (field, widget.rect())
        assert not any(box.intersects(prior) for prior in visible.values()), field
        if isinstance(widget, QLabel):
            assert widget.height() >= widget.heightForWidth(widget.width()), (field, box, widget.text())
        if field.endswith('_btn'):
            assert widget.sizeHint().width() <= widget.width(), (field, widget.sizeHint(), box)
        visible[field] = box
    output = os.getenv('CUTCAT_TRACK_UI_CAPTURE')
    if output:
        base = Path(output) / name
        assert dialog.grab().save(str(base.with_suffix('.png')))
        base.with_suffix('.json').write_text(json.dumps({
            'platform': QApplication.platformName(), 'dpr': dialog.devicePixelRatioF(),
            'dialog': dialog.rect().getRect(), 'target': dialog.target_combo.currentText(),
            'warning': dialog.warning.text(), 'hint': dialog.hint.text(),
            'controls': {k: v.getRect() for k, v in visible.items()},
        }, ensure_ascii=False, indent=2), encoding='utf-8')


@pytest.mark.parametrize('kind', ['mask', 'caption', 'overlay'])
def test_real_editor_apply_undo_redo_reopen_and_locales(kind, make_editor, tmp_path, app, monkeypatch):
    page = _setup(make_editor, tmp_path)
    before = deepcopy(page.project)
    threads = []
    original = ui.track_clip_object

    def inspect(*args, **kwargs):
        assert args[0] is not page.project and kwargs['expected_source'] is not None
        threads.append(get_ident())
        return original(*args, **kwargs)

    monkeypatch.setattr(ui, 'track_clip_object', inspect)
    assert page.mk_object_tracker_btn.isEnabled()
    page.mk_object_tracker_btn.click()
    dialog = page.findChild(ui.ObjectTrackerDialog)
    assert dialog is not None
    pump(app, lambda: not page.jobs, 'reference did not complete')
    _choose(dialog, kind)
    _draw(dialog)
    for locale in ('zh-CN', 'en'):
        set_locale(locale)
        assert dialog.target_combo.currentData() == kind
        assert dialog.track_btn.text() == tr('Start Tracking')
        assert ('不能' in dialog.warning.text() or '无法' in dialog.warning.text()) == (locale == 'zh-CN')
        assert dialog.track_btn.isEnabled(), dialog.hint.text()
        _capture(dialog, f'{kind}-{locale}')
    accepted, progress = [], []
    dialog.accepted.connect(lambda: accepted.append(True))
    dialog.progress.valueChanged.connect(progress.append)
    dialog.track_btn.click()
    assert page.jobs and not dialog.track_btn.isEnabled() and not dialog.target_combo.isEnabled()
    assert dialog.close_btn.text() == tr('Cancel')
    pump(app, lambda: not page.jobs, 'worker did not complete')
    assert accepted == [True], dialog.status_lbl.text()
    assert len(threads) == 1 and threads[0] != get_ident()
    assert 100 in progress and any(0 < p < 100 for p in progress)
    assert 'Undo once' in page.statusBar().currentMessage()
    after = deepcopy(page.project)
    expected = deepcopy(before)
    if kind == 'mask':
        mask = after.clips[0].mask
        assert mask.center_keys and mask.center_at(7)[0] * 320 == pytest.approx(131, abs=2)
        expected.clips[0].mask = mask
    elif kind == 'caption':
        sub = after.captions[0]
        assert sub.tracking_keyframes and sub.pos_x * 320 == pytest.approx(116, abs=2)
        expected.captions[0] = sub
    else:
        keys = after.overlays[0].keyframes
        assert len(keys) >= 2 and keys[-1].x + 6 * keys[-1].scale == pytest.approx(128, abs=2)
        expected.overlays[0].keyframes = keys
    assert page.project == expected
    assert page.editor.can_undo and not page.editor.can_redo
    page.undo()
    assert page.project == before and not page.editor.can_undo and page.editor.can_redo
    page.redo()
    assert page.project == after and page.editor.can_undo and not page.editor.can_redo
    save = tmp_path / 'tracked.lumen'
    page.project.save(save)
    assert Project.load(save) == after


def _state(page):
    editor = page.editor
    return deepcopy((page.project, editor._undo, editor._redo, editor.session_id, editor.revision,
                     page.revision, page.dirty, page.selection, page.timeline.playhead))


def _queued(page, app, kind):
    dialog = _open(page, app)
    _choose(dialog, kind)
    _draw(dialog)
    assert dialog.track_btn.isEnabled(), dialog.status_lbl.text()
    dialog.track_btn.click()
    job = page.object_tracking_job
    # Hold the real, completed worker result in the GUI event queue.
    assert job in page.jobs and job.wait(15000)
    return dialog


@pytest.mark.parametrize('change', [
    'clip', 'caption', 'overlay', 'lock', 'selection-return', 'session', 'edit-undo', 'tab-return',
    'playhead', 'source', 'sticker', 'close', 'cancel',
])
def test_completed_but_not_delivered_is_rechecked(change, make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path)
    if change == 'tab-return':
        draft = type(page)(ui_language='en', workspace_settings=page.workspace_settings,
                           shortcut_settings=page.workspace_settings, shortcut_platform='macos',
                           recovery_root=tmp_path / 'other-recovery')
    dialog = _queued(page, app, 'overlay' if change in ('overlay', 'sticker') else 'caption')
    if change == 'clip':
        page.project.clips[0].muted = False
    elif change == 'caption':
        page.project.captions[0].text = 'Edited in place'
    elif change == 'overlay':
        page.project.overlays[0].keyframes[0].scale = 1.5
    elif change == 'lock':
        page.editor.set_track_edit_lock(page.project.video_tracks[0], True)
    elif change == 'selection-return':
        page.select_clip('upper')
        page.select_clip('lower')
    elif change == 'session':
        page.editor.project = deepcopy(page.project)
    elif change == 'edit-undo':
        page.editor.update_caption('sub', text='Another version')
        assert page.editor.undo()
    elif change == 'tab-return':
        page._project_tabs.add_draft(draft)
        page._project_tabs.tabs.setCurrentWidget(page)
    elif change == 'playhead':
        page.timeline.playhead = 1
    elif change in ('source', 'sticker'):
        path = tmp_path / ('dot.png' if change == 'sticker' else 'selected.mkv')
        temporary = tmp_path / 'new-copy'
        temporary.write_bytes(path.read_bytes())
        temporary.replace(path)
    elif change == 'cancel':
        page.cancel_button.click()
        assert page.object_tracking_job.cancel.is_set()
    elif change == 'close':
        dialog.close_btn.click()
        assert page.object_tracking_job.cancel.is_set()
    before = _state(page)
    pump(app, lambda: not page.jobs, 'late worker did not finish')
    assert _state(page) == before
    assert 'Undo once' not in page.statusBar().currentMessage()
    if change != 'close':
        try:
            text = dialog.status_lbl.text()
            if change == 'cancel':
                assert 'canceled' in text
            elif change == 'source':
                assert 'source changed' in text
            else:
                assert 'discarded' in text
                assert not dialog.track_btn.isEnabled()
        finally:
            dialog.reject()


@pytest.mark.parametrize('phase', ['validation', 'refresh', 'nested'])
def test_failed_apply_keeps_project_history_redo_and_display(phase, make_editor, tmp_path, app, monkeypatch):
    page = _setup(make_editor, tmp_path)
    page.editor.update_caption('sub', text='Redo survives')
    redo = deepcopy(page.project)
    assert page.editor.undo()
    page.refresh()
    dialog = _queued(page, app, 'mask')
    prior, before = page.project, _state(page)
    events = []
    changed, guard = page.changed, page.editor._guard_track_edit_locks

    def validation(old, new):
        guard(old, new)
        events.append(new.clips[0].mask.is_active())
        raise ValueError('failed-validation')

    def refresh():
        changed()
        events.append(page.project.clips[0].mask.is_active())
        if phase == 'nested':
            page.editor.update_caption('sub', text='Rejected')
        raise ValueError('failed-refresh')

    if phase == 'validation':
        monkeypatch.setattr(page.editor, '_guard_track_edit_locks', validation)
    else:
        monkeypatch.setattr(page, 'changed', refresh)
    pump(app, lambda: not page.jobs, 'commit did not finish')
    try:
        assert events == [True]
        assert page.project is prior and _state(page) == before
        assert page.timeline.project is prior
        assert 'Undo once' not in page.statusBar().currentMessage()
        assert ('Nested editor' if phase == 'nested' else 'failed-') in dialog.status_lbl.text()
        assert page.editor.redo() and page.project == redo
    finally:
        dialog.reject()


def test_lost_and_reacquired_does_not_bind_or_claim_protection(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path, lost=True)
    before = _state(page)
    dialog = _queued(page, app, 'mask')
    pump(app, lambda: not page.jobs, 'worker did not finish')
    try:
        assert 'Uncertain frames · 1 of 8' in dialog.status_lbl.text(), dialog.status_lbl.text()
        assert _state(page) == before
        assert 'cannot guarantee' in dialog.warning.text()
        assert 'Undo once' not in page.statusBar().currentMessage()
    finally:
        dialog.reject()


def test_cancel_during_reference_and_real_worker(make_editor, tmp_path, app, monkeypatch):
    page = _setup(make_editor, tmp_path)
    before = _state(page)
    for function in ('tracking_reference', 'track_clip_object'):
        entered, stopped = Event(), Event()
        original = getattr(ui, function)

        def delayed(*args, **kwargs):
            entered.set()
            if kwargs['cancel'].wait(5):
                stopped.set()
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ui, function, delayed)
            dialog = ui.open_object_tracker(page)
            if function == 'track_clip_object':
                pump(app, lambda: not page.jobs, 'reference did not finish')
                _draw(dialog)
                dialog.track_btn.click()
            pump(app, entered.is_set, 'job did not start')
            assert not dialog.track_btn.isEnabled()
            assert dialog.progress.isVisible()
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            pump(app, lambda: not page.jobs, 'canceled job did not finish')
            assert stopped.is_set() and _state(page) == before
            assert 'Undo once' not in page.statusBar().currentMessage()


def test_target_timing_existing_keys_and_locked_track_are_protected(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path, playhead=2)
    page.project.captions[0].tracking_keyframes = [
        dict(frame=0, x=.3, y=.4, interpolation='linear')]
    page.project.overlays[0].keyframes.append(OverlayKeyframe(3, 18, 20))
    page.project.validate()
    before = _state(page)
    for start in (2, 0):
        page.timeline.playhead = start
        dialog = _open(page, app)
        try:
            _draw(dialog, start)
            for kind in ('caption', 'overlay', 'mask'):
                _choose(dialog, kind)
                if kind == 'mask' and not start:
                    assert dialog.track_btn.isEnabled()
                else:
                    assert not dialog.track_btn.isEnabled()
                    assert any(term in dialog.hint.text() for term in ('keys', 'entire', 'clip start'))
                    dialog.start_tracking()
                    assert not page.jobs
        finally:
            dialog.reject()
    page.timeline.playhead = 2
    assert _state(page) == before
    page.timeline.playhead = 8
    assert ui.open_object_tracker(page) is None and not page.jobs
    page.timeline.playhead = 0
    page.editor.set_track_edit_lock(page.project.video_tracks[0], True)
    assert ui.open_object_tracker(page) is None and not page.jobs


def test_duplicate_caption_names_use_selected_identity_and_playhead(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path, playhead=2)
    page.project.captions.append(Caption('other', 2, 5, 'Target', pos_x=.3, pos_y=.2, layer=1))
    page.project.validate()
    before = deepcopy(page.project)
    dialog = _open(page, app)
    assert dialog.target_combo.count() == 4
    assert dialog.target_combo.itemText(1) != dialog.target_combo.itemText(2)
    dialog.target_combo.setCurrentIndex(2)
    _draw(dialog, 2)
    assert dialog.track_btn.isEnabled(), dialog.status_lbl.text()
    dialog.track_btn.click()
    pump(app, lambda: not page.jobs, 'chosen caption did not finish')
    assert page.project.captions[0] == before.captions[0]
    selected = page.project.captions[1]
    assert selected.id == 'other' and selected.pos_x * 320 == pytest.approx(116, abs=2)
    assert selected.tracking_keyframes[0]['frame'] == 0
    assert selected.tracking_keyframes[-1]['frame'] == 4
    page.undo()
    assert page.project == before and not page.editor.can_undo


def test_low_texture_error_allows_redraw_without_edit(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path)
    dialog = _open(page, app)
    before = _state(page)
    try:
        canvas = dialog.canvas
        rect = canvas._image_rect()
        for pos in (QPoint(1, 1), rect.center().toPoint()):
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=pos)
            assert not dialog.track_btn.isEnabled()
        start = rect.topLeft().toPoint() + QPoint(12, 12)
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start + QPoint(50, 50))
        assert dialog.track_btn.isEnabled()
        dialog.track_btn.click()
        pump(app, lambda: not page.jobs, 'flat area was not rejected')
        assert 'texture' in dialog.status_lbl.text()
        assert dialog.isVisible() and _state(page) == before
        _draw(dialog)
        assert dialog.track_btn.isEnabled() and 'Ready to track' in dialog.status_lbl.text()
    finally:
        dialog.reject()


def test_reference_is_invalidated_on_intervening_changes(make_editor, tmp_path, app):
    page = _setup(make_editor, tmp_path)
    dialog = ui.open_object_tracker(page)
    job = page.object_tracking_job
    assert job.wait(15000) and job in page.jobs
    page.project.captions[0].text = 'New text'
    before = _state(page)
    pump(app, lambda: not page.jobs, 'stale reference did not finish')
    try:
        assert dialog.canvas._image.isNull()
        assert not dialog.track_btn.isEnabled()
        assert 'discarded' in dialog.status_lbl.text()
        assert _state(page) == before
    finally:
        dialog.reject()


def test_shared_position_transaction_is_narrow_and_preserves_previous_mask(make_editor, tmp_path):
    page = _setup(make_editor, tmp_path)
    clip = page.project.clips[0]
    mask = clip.mask = ClipMask(shape='ellipse', width=.2, height=.1, feather=.07)
    page.project.validate()
    keys = [MaskCenterKey(0, .5, .5), MaskCenterKey(7, .65, .5)]
    updated = replace(mask, center_keys=keys)
    before = _state(page)
    for target_id, changes in (('upper', dict(mask=updated)), ('lower', dict(mask=mask)),
                               ('lower', dict(mask=updated, muted=False)),
                               ('lower', dict(mask=replace(updated, width=.3))),
                               ('lower', dict(mask=replace(updated, feather=.3)))):
        with pytest.raises(ValueError, match='tracking path'):
            ui.apply_checked_tracking(page, 'lower', 'mask_position', target_id, changes)
        assert _state(page) == before
    assert ui.apply_checked_tracking(page, 'lower', 'mask_position', 'lower', dict(mask=updated))
    assert page.project.clips[0].mask == updated and clip.mask == mask
    with pytest.raises(ValueError, match='tracking path'):
        ui.apply_checked_tracking(page, 'lower', 'mask_position', 'lower', dict(mask=updated))
    page.undo()
    assert page.project == before[0] and not page.editor.can_undo
