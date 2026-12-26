"""Studio's real menu, modal, export worker and decoded PNG sequence."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QPushButton

from lumen import ui_export_extra as ui
from lumen.i18n import set_locale, tr
from lumen.media import ffmpeg_available
from lumen.model import Clip
from test_png_sequence_media import _decode, _source
from test_range_delivery_ui import _mark
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


def _show_png(dialog):
    assert dialog.mode_choice.currentData() == 'gif'
    assert 'H.264' in dialog.notice.text()
    assert not dialog.depth_choice.isVisible() and dialog.fps_choice.isVisible()
    dialog.mode_choice.setCurrentIndex(dialog.mode_choice.findData('png'))
    assert dialog.depth_choice.isVisible() and not dialog.fps_choice.isVisible()
    assert dialog.depth_choice.currentData() == 8
    assert [dialog.depth_choice.itemData(i) for i in range(dialog.depth_choice.count())] == [8, 16]
    assert 'Rec.709 SDR' in dialog.notice.text() and 'RGB' in dialog.notice.text()
    assert 'HDR' in dialog.notice.text() and 'Log' in dialog.notice.text()


def _capture(dialog, name, controls):
    QApplication.processEvents()
    controls = dict(controls)
    for key, field in list(controls.items()):
        label = dialog.labels.get(field)
        if label is not None:
            controls[f'{key}_label'] = label
    controls['cancel'] = next(b for b in dialog.findChildren(QPushButton) if b.text() == tr('Cancel'))
    seen = {}
    for key, widget in controls.items():
        assert widget.isVisible() and widget.isEnabled(), key
        box = QRect(widget.mapTo(dialog, QPoint()), widget.size())
        assert not box.isEmpty() and dialog.rect().contains(box), (key, box, dialog.rect())
        assert widget.visibleRegion().boundingRect() == widget.rect(), key
        for other, prior in seen.items():
            assert not box.intersects(prior), (key, box, other, prior)
        seen[key] = box
        if isinstance(widget, QLabel) and widget.wordWrap():
            assert widget.height() >= widget.heightForWidth(widget.width()), (key, widget.text())
        if key in ('marked', 'submit', 'cancel', 'summary') or key.endswith('_label'):
            assert widget.width() >= widget.sizeHint().width(), (key, widget.text(), box, widget.sizeHint())
    output = os.getenv('CUTCAT_PNG_UI_CAPTURE')
    if output:
        base = Path(output) / name
        assert dialog.grab().save(str(base.with_suffix('.png')))
        base.with_suffix('.json').write_text(json.dumps({
            'platform': QApplication.platformName(), 'dpr': dialog.devicePixelRatioF(),
            'dialog': dialog.rect().getRect(), 'notice': dialog.notice.text(),
            'controls': {k: v.getRect() for k, v in seen.items()},
        }, ensure_ascii=False, indent=2), encoding='utf-8')


def test_dialog_depth_mode_language_and_numbering(app, make_editor):
    page = make_editor(shortcut_platform='macos')
    dialog = ui.ExtraExportDialog(page)
    try:
        dialog.show()
        app.processEvents()
        _capture(dialog, 'gif-en', {'format': dialog.mode_choice, 'fps': dialog.fps_choice,
                                    'width': dialog.width_choice, 'notice': dialog.notice,
                                    'submit': dialog.export_btn})
        _show_png(dialog)
        dialog.depth_choice.setCurrentIndex(1)
        dialog.prefix_edit.setText('猫 ./样例_')
        for locale in ('zh-CN', 'en'):
            set_locale(locale)
            assert dialog.depth_choice.currentText() == ('16 位' if locale == 'zh-CN' else '16-bit')
            assert dialog.first_file.text() == '猫样例_000001.png'
            assert dialog.prefix_edit.text() == '猫 ./样例_'
            assert ('无损' if locale == 'zh-CN' else 'lossless') in dialog.notice.text()
            _capture(dialog, f'png-{locale}', {'format': dialog.mode_choice, 'depth': dialog.depth_choice,
                                              'prefix': dialog.prefix_edit, 'notice': dialog.notice,
                                              'first': dialog.first_file, 'submit': dialog.export_btn})
            dialog.mode_choice.setCurrentIndex(0)
            assert 'H.264' in dialog.notice.text() and not dialog.first_file.isVisible()
            dialog.mode_choice.setCurrentIndex(1)
            assert dialog.depth_choice.currentData() == 16
        dialog.prefix_edit.clear()
        assert dialog.first_file.text() == 'frame_000001.png'
    finally:
        dialog.reject()
        dialog.deleteLater()
    assert not page.jobs and not page.editor.can_undo


def _choose_from_menu(page, choose):
    """Enter the modal via Studio's actual File → Export submenu."""
    target = page.menuBar()
    for name in ('File', 'Export & Interchange'):
        target = next(a.menu() for a in target.actions() if a.text() == tr(name))
    action = next(a for a in target.actions() if a.text() == tr('Export Animated GIF / PNG Sequence…'))
    assert action.isEnabled() and action.isVisible()
    shown, errors = [], []

    def visit():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, ui.ExtraExportDialog)
            shown.append(dialog.windowTitle())
            _show_png(dialog)
            choose(dialog)
        except BaseException as error:
            errors.append(error)
        finally:
            if dialog is not None and dialog.isVisible():
                dialog.reject()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(visit)
    timer.start(0)
    try:
        action.trigger()
    finally:
        timer.stop()
    if errors:
        raise errors[0]
    assert shown == [tr('Export Animated GIF / PNG Sequence')]


def _media(make_editor, tmp_path, bits):
    page = make_editor(shortcut_platform='macos')
    y, x = np.indices((64, 96))
    raw = np.stack([np.stack([x + i * 16, y + 18, 224 - x], axis=2) for i in range(8)])
    frames = raw.astype(np.uint8) if bits == 8 else (raw * 256 + x[..., None]).astype(np.uint16)
    media = _source(tmp_path, 'clip', frames)
    p = page.project
    p.width, p.height, p.fps_num, p.fps_den = 96, 64, 24, 1
    p.media.append(media)
    p.clips.append(Clip('video', media.id, p.video_tracks[0], 0, 0, len(frames), muted=True))
    p.validate()
    page.refresh()
    return page, frames


def _messages(monkeypatch):
    info, warnings = [], []
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: info.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: warnings.append(args[2]))
    return info, warnings


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
@pytest.mark.parametrize('locale,depth,first,last,marked', [
    ('en', 8, 2, 2, True), ('zh-CN', 16, 1, 5, True),
    ('zh-CN', 8, 3, 4, False), ('en', 16, 3, 3, False),
])
def test_file_menu_exports_decoded_composite_with_real_worker(
        app, make_editor, tmp_path, monkeypatch, locale, depth, first, last, marked):
    page, frames = _media(make_editor, tmp_path, depth)
    _mark(page, first, last)
    set_locale(locale)
    before = deepcopy(page.project.to_dict()), page.revision, page.editor.revision
    directory = tmp_path / '帧目录'
    directory.mkdir()

    def choose_folder(_parent, title, _initial, options):
        assert title == tr('Choose empty folder for PNG sequence')
        assert options & QFileDialog.Option.DontResolveSymlinks
        assert options & QFileDialog.Option.ShowDirsOnly
        return str(directory)

    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', choose_folder)
    info, warnings = _messages(monkeypatch)
    expected = frames[first:last + 1] if marked else frames
    progress = []
    page.progress_bar.valueChanged.connect(progress.append)

    def choose(dialog):
        assert dialog.range_check.isChecked() and dialog._marked_range == (first, last + 1)
        if not marked:
            dialog.range_check.click()
        dialog.depth_choice.setCurrentIndex(dialog.depth_choice.findData(depth))
        dialog.prefix_edit.setText('镜头 /_')
        assert dialog.first_file.text() == '镜头_000001.png'
        expected_count = f'{len(expected)} 张 PNG' if locale == 'zh-CN' else f'{len(expected)} PNG'
        assert expected_count in dialog.summary.text()
        if first == last:
            assert dialog.range_check.text() == tr('Export marked frame only (I → O: f{frame})', frame=first)
        assert f'RGB {depth}' in dialog.summary.text()
        _capture(dialog, f'marked-{locale}-{depth}', {
            'format': dialog.mode_choice, 'depth': dialog.depth_choice, 'prefix': dialog.prefix_edit,
            'first': dialog.first_file, 'notice': dialog.notice, 'submit': dialog.export_btn,
            'marked': dialog.range_check, 'summary': dialog.summary})
        dialog.export_btn.click()

    _choose_from_menu(page, choose)
    pump(app, lambda: not page.jobs, 'PNG export did not finish', timeout=60)
    assert not warnings, warnings
    assert page.export_job is None and 100 in progress
    files = sorted(directory.iterdir())
    assert [f.name for f in files] == [f'镜头_{n+1:06d}.png' for n in range(len(expected))]
    actual = np.stack([_decode(p) for p in files])
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    if len(expected) == 1:
        assert info == [tr('Saved one {bits}-bit RGB PNG file to\n{path}', bits=depth, path=directory)]
    else:
        assert info == [tr('Saved {count} PNG files in {bits}-bit RGB to\n{path}',
                           count=len(expected), bits=depth, path=directory)]
    assert (page.project.to_dict(), page.revision, page.editor.revision) == before
    assert page.timeline.preview_selection == (first, last + 1) and not page.editor.can_undo
    output = os.getenv('CUTCAT_PNG_UI_CAPTURE')
    if output:
        (Path(output) / f'output-{locale}-{depth}.json').write_text(json.dumps({
            'platform': app.platformName(), 'bits': depth, 'marked_only': marked,
            'inclusive_selection': [first, last], 'progress': progress,
            'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            'shape': actual.shape, 'dtype': str(actual.dtype),
            'input_pixels_sha256': hashlib.sha256(expected.tobytes()).hexdigest(),
            'output_pixels_sha256': hashlib.sha256(actual.tobytes()).hexdigest(),
        }, ensure_ascii=False, indent=2), encoding='utf-8')


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
def test_cancel_folder_or_background_worker_and_preserve_snapshot(app, make_editor, tmp_path, monkeypatch):
    page, _ = _media(make_editor, tmp_path, 8)
    _mark(page, 2, 7)
    before = deepcopy(page.project.to_dict())
    info, warnings = _messages(monkeypatch)
    directory = tmp_path / 'frames'
    directory.mkdir()
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: '')
    _choose_from_menu(page, lambda d: d.export_btn.click())
    assert not page.jobs and not info and not warnings

    # Hold the real export in its worker on a progress callback. The GUI
    # remains free to cancel, and the backend must observe the same event.
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(directory))
    export, entered, calls = ui.export_png_sequence, Event(), []
    main_thread = get_ident()

    def pause(snapshot, folder, *, cancel, progress, **kw):
        def report(value):
            progress(value)
            if 0 < value < 1 and not entered.is_set():
                entered.set()
                assert cancel.wait(15)
        calls.append((snapshot, get_ident(), kw))
        return export(snapshot, folder, cancel=cancel, progress=report, **kw)

    monkeypatch.setattr(ui, 'export_png_sequence', pause)
    _choose_from_menu(page, lambda d: d.export_btn.click())
    try:
        pump(app, lambda: entered.is_set() or not page.jobs, 'No worker progress', timeout=30)
        assert entered.is_set(), warnings
        assert page.cancel_button.isEnabled() and page.export_job is not None
        page.cancel_button.click()
        assert page.export_job.cancel.is_set()
    finally:
        if page.export_job is not None:
            page.export_job.cancel.set()
        pump(app, lambda: not page.jobs, 'Canceled job still alive', timeout=30)
    (snapshot, worker, kwargs), = calls
    assert worker != main_thread and snapshot is not page.project and snapshot.clips[0] is not page.project.clips[0]
    assert kwargs == {'prefix': 'frame_', 'bit_depth': 8, 'frame_window': (2, 8)}
    assert not list(directory.iterdir()) and not info and not warnings
    assert page.project.to_dict() == before and not page.editor.can_undo


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_existing_destination_fails_with_localized_warning_and_no_success(
        app, make_editor, tmp_path, monkeypatch, locale):
    page, _ = _media(make_editor, tmp_path, 8)
    set_locale(locale)
    before = deepcopy(page.project.to_dict())
    directory = tmp_path / 'already occupied'
    directory.mkdir()
    old = directory / 'frame_000001.png'
    old.write_bytes(b'old project')
    info, warnings = _messages(monkeypatch)
    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(directory))
    _choose_from_menu(page, lambda d: d.export_btn.click())
    pump(app, lambda: not page.jobs, 'Destination check did not finish', timeout=30)
    assert not info and warnings == [tr('Choose an empty folder for PNG image sequence export.')]
    if locale == 'zh-CN':
        assert '空文件夹' in warnings[0]
    assert list(directory.iterdir()) == [old] and old.read_bytes() == b'old project'
    assert page.export_job is None and page.project.to_dict() == before and not page.editor.can_undo


@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_narrow_and_large_text_layout(app, make_editor, locale):
    page = make_editor(shortcut_platform='macos')
    set_locale(locale)
    dialog = ui.ExtraExportDialog(page, marked_range=(137, 258))
    try:
        font = dialog.font()
        font.setPointSize(16)
        dialog.setFont(font)
        dialog.resize(480, dialog.height())
        dialog.show()
        app.processEvents()
        _show_png(dialog)
        dialog.depth_choice.setCurrentIndex(1)
        _capture(dialog, f'narrow-{locale}', {
            'format': dialog.mode_choice, 'depth': dialog.depth_choice, 'prefix': dialog.prefix_edit,
            'first': dialog.first_file, 'notice': dialog.notice, 'submit': dialog.export_btn,
            'summary': dialog.summary, 'marked': dialog.range_check})
    finally:
        dialog.reject()
        dialog.deleteLater()


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg and ffprobe required')
def test_gif_keeps_its_own_timing_and_export_controls(app, make_editor, tmp_path, monkeypatch):
    from PIL import Image

    page, frames = _media(make_editor, tmp_path, 8)
    _mark(page, 2, 5)
    set_locale('zh-CN')
    before = deepcopy(page.project.to_dict())
    output = tmp_path / 'animation.gif'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(output), ''))
    info, warnings = _messages(monkeypatch)

    def choose(dialog):
        dialog.depth_choice.setCurrentIndex(1)
        dialog.mode_choice.setCurrentIndex(dialog.mode_choice.findData('gif'))
        assert dialog.range_check.isChecked() and not dialog.depth_choice.isVisible()
        assert 'H.264' in dialog.notice.text() and '压缩' in dialog.notice.text()
        dialog.fps_choice.setCurrentIndex(dialog.fps_choice.findData(24))
        dialog.width_choice.setCurrentIndex(dialog.width_choice.count() - 1)
        assert dialog.width_choice.currentData() is None
        _capture(dialog, 'gif-zh-CN', {'format': dialog.mode_choice, 'fps': dialog.fps_choice,
                                      'width': dialog.width_choice, 'notice': dialog.notice,
                                      'marked': dialog.range_check, 'submit': dialog.export_btn})
        dialog.export_btn.click()

    _choose_from_menu(page, choose)
    pump(app, lambda: not page.jobs, 'GIF export did not finish', timeout=60)
    assert not warnings and info == [tr('Animated GIF saved:\n{path}', path=output)]
    with Image.open(output) as gif:
        assert gif.format == 'GIF' and gif.n_frames == 4 and gif.size == (frames.shape[2], frames.shape[1])
        for i in range(4):
            gif.seek(i)
            gif.load()
    assert page.project.to_dict() == before and not page.editor.can_undo
