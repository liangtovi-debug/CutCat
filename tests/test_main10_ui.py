"""Opt-in Mac Main 10 exports through the Studio dialog, worker and real codec."""
from fractions import Fraction
import json
import platform
import subprocess
import sys
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from lumen import ui_color_export as ui
from lumen.beauty import BeautySettings
from lumen.i18n import set_locale, tr
from lumen.media import ffmpeg_binary, ffprobe_binary
from lumen.model import Clip, ClipEffect, Grade, Overlay
from test_beauty_precision_media import FACE, H, LOG, MARKER, N, W, _input
from test_color_export_ui import project
from test_range_delivery_ui import _mark
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


VT, SW = 'hevc_main10_vt', 'hevc_main10_sw'
mac = pytest.mark.skipif(sys.platform != 'darwin', reason='macOS delivery choices')


def _pick(box, key):
    index = box.findData(key)
    assert index >= 0, key
    box.setCurrentIndex(index)
    assert box.currentData() == key


def test_main10_choices_append_to_existing_profiles(app, project):
    dialog = ui.ExportProfileDialog(project)
    try:
        box = dialog.profile_choice
        original = ['h264_8bit', 'prores_422_hq_10bit', 'h264_hw_8bit',
                    'hevc_hw_8bit', 'hevc_8bit', 'av1_8bit']
        assert box.currentData() == original[0]
        assert [box.itemData(i) for i in range(box.count())] == (
            original + ([VT, SW] if sys.platform == 'darwin' else []))
    finally:
        dialog.close()


@mac
@pytest.mark.parametrize('profile,encoder', [(VT, 'hevc_videotoolbox'), (SW, 'libx265')])
@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_main10_opt_in_drafts_range_and_locale(app, project, monkeypatch, profile, encoder, locale):
    set_locale(locale)
    before = project.to_dict()
    dialog = ui.ExportProfileDialog(project, include_resolution=True, marked_range=(2, 11))
    calls = []

    def probe(binary, *, software=False):
        calls.append((binary, software, get_ident()))
        return encoder

    try:
        dialog.show()
        _pick(dialog.output_rate_choice, '60')
        dialog.optical_flow_choice.click()
        assert dialog.optical_flow_choice.isChecked()
        dialog.video_bitrate.setText('9.5')
        _pick(dialog.profile_choice, profile)
        monkeypatch.setattr(ui, 'detect_main10_encoder', probe)
        assert 'Main 10' in dialog.profile_choice.currentText()
        assert ('VideoToolbox' if profile == VT else 'CPU') in dialog.profile_choice.currentText()
        assert all(s in dialog.profile_detail.text() for s in ('Rec.709', 'SDR', 'Log', 'HDR', '4:2:0'))
        assert ('自动' if locale == 'zh-CN' else 'Automatic') in dialog.profile_limits.text()
        assert dialog.range_only_choice.isEnabled() and dialog.range_only_choice.isChecked()
        assert not dialog.video_bitrate.isEnabled()
        assert not dialog.optical_flow_choice.isEnabled() and not dialog.optical_flow_choice.isChecked()
        dialog.continue_button.click()
        assert dialog.isVisible() and dialog.validation_notice.isVisible() and not calls
        assert dialog.main10_reset.isVisible()
        _pick(dialog.profile_choice, 'h264_8bit')
        assert dialog.video_bitrate.text() == '9.5' and dialog.optical_flow_choice.isChecked()
        _pick(dialog.profile_choice, profile)
        dialog.main10_reset.click()
        assert not dialog.main10_reset.isVisible() and not dialog.video_bitrate.text()
        dialog.continue_button.click()
        pump(app, lambda: not dialog.isVisible(), 'Main 10 selection did not complete')
        settings = dialog.selected_settings
        assert settings.profile == profile and settings.frame_window == (2, 11)
        assert settings.output_rate == Fraction(60) and settings.video_bitrate_kbps is None
        assert not settings.optical_flow
        assert len(calls) == 1 and calls[0][:2] == (ffmpeg_binary(), profile == SW)
        assert calls[0][2] != get_ident()
        assert before == project.to_dict()
    finally:
        dialog.close()


@mac
@pytest.mark.parametrize('invalid', ['8K', 'odd', 'rate'])
def test_main10_size_and_rate_block_before_probe(app, project, monkeypatch, invalid):
    dialog = ui.ExportProfileDialog(project, include_resolution=True)
    calls = []
    try:
        dialog.show()
        _pick(dialog.profile_choice, VT)
        monkeypatch.setattr(ui, 'detect_main10_encoder', lambda *a, **kw: calls.append(1))
        if invalid == '8K':
            _pick(dialog.output_size_choice, '7680x4320')
        elif invalid == 'odd':
            _pick(dialog.output_size_choice, 'custom')
            dialog.custom_width.setText('153')
        else:
            project.fps_num, project.fps_den = 61, 1
        dialog.continue_button.click()
        assert dialog.isVisible() and dialog.validation_notice.isVisible()
        assert dialog.continue_button.isEnabled() and not calls
        assert dialog.selected_settings is None and dialog.selected_profile is None
    finally:
        dialog.close()


@mac
@pytest.mark.parametrize('invalid,expected', [('compound', '复合片段'), ('animation', '贴纸'),
                                              ('effect', '特效')])
def test_main10_localized_high_bit_rejections(app, project, invalid, expected):
    set_locale('zh-CN')
    if invalid == 'compound':
        project.media[0].compound_id = 'nested'
    elif invalid == 'animation':
        project.overlays = [Overlay('animated', 'pack.json', '0' * 64, 0, 10)]
    else:
        project.clips[0].effects = [ClipEffect('unknown', kind='unverified', amount=.8)]
    dialog = ui.ExportProfileDialog(project)
    try:
        dialog.show()
        _pick(dialog.profile_choice, SW)
        dialog.continue_button.click()
        text = dialog.validation_notice.text()
        assert 'HEVC Main 10' in text and expected in text and 'ProRes' not in text
        assert dialog.isVisible() and dialog.selected_settings is None
    finally:
        dialog.close()


@mac
@pytest.mark.parametrize('profile,result', [(VT, None), (SW, 'hevc_videotoolbox'), (VT, 'libx265')])
def test_unavailable_or_wrong_encoder_never_falls_back(app, project, monkeypatch, profile, result):
    dialog = ui.ExportProfileDialog(project, include_resolution=True)
    try:
        dialog.show()
        _pick(dialog.profile_choice, profile)
        monkeypatch.setattr(ui, 'detect_main10_encoder', lambda *a, **kw: result)
        dialog.continue_button.click()
        pump(app, dialog.continue_button.isEnabled, 'Capability check did not complete')
        assert dialog.isVisible() and dialog.validation_notice.isVisible()
        assert ('VideoToolbox' if profile == VT else 'libx265') in dialog.validation_notice.text()
        set_locale('zh-CN')
        assert '需要' in dialog.validation_notice.text()
        assert dialog.profile_choice.currentData() == profile
        assert dialog.selected_settings is None and dialog.selected_profile is None
    finally:
        dialog.close()


@mac
@pytest.mark.parametrize('action', ['cancel', 'change'])
def test_late_probe_cannot_accept_after_cancel_or_setting_change(app, project, monkeypatch, action):
    started, release, finished = Event(), Event(), Event()

    def probe(*args, **kw):
        started.set()
        try:
            return 'hevc_videotoolbox' if release.wait(4) else None
        finally:
            finished.set()

    dialog = ui.ExportProfileDialog(project, include_resolution=True)
    try:
        dialog.show()
        _pick(dialog.profile_choice, VT)
        monkeypatch.setattr(ui, 'detect_main10_encoder', probe)
        dialog.continue_button.click()
        pump(app, started.is_set, 'Capability check did not start')
        assert not dialog.continue_button.isEnabled() and not finished.is_set()
        if action == 'cancel':
            dialog.cancel_button.click()
        else:
            _pick(dialog.output_rate_choice, '24')
        release.set()
        pump(app, finished.is_set, 'Capability check did not finish')
        elapsed = Event()
        QTimer.singleShot(120, elapsed.set)
        pump(app, elapsed.is_set, 'Qt event loop stalled')
        assert dialog.isVisible() == (action == 'change')
        assert dialog.selected_settings is None and dialog.selected_profile is None
    finally:
        release.set()
        dialog.close()


def _choose_and_export(page, profile, rate):
    """Exercise modal selection with a bounded wait for the real async probe."""
    errors, choices = [], []

    def choose():
        dialog = QApplication.activeModalWidget()
        try:
            assert isinstance(dialog, ui.ExportProfileDialog)
            assert dialog.profile_choice.currentData() == 'h264_8bit'
            assert dialog.range_only_choice.isChecked()
            _pick(dialog.profile_choice, profile)
            if rate is not None:
                _pick(dialog.output_rate_choice, str(rate))
            dialog.accepted.connect(lambda: choices.append(dialog.selected_settings))
            guard = QTimer(dialog)
            guard.setSingleShot(True)
            guard.timeout.connect(dialog.reject)
            guard.start(30000)
            dialog.rejected.connect(lambda: errors.append(dialog.validation_notice.text()))
            dialog.continue_button.click()
        except Exception as exc:
            errors.append(repr(exc))
            if dialog is not None:
                dialog.reject()

    QTimer.singleShot(0, choose)
    page.export_button.click()
    assert not errors and len(choices) == 1, errors
    choice = choices[0]
    assert choice.profile == profile and choice.output_rate == rate and choice.frame_window == (1, 3)
    assert not choice.optical_flow and choice.video_bitrate_kbps is None


@mac
@pytest.mark.skipif(platform.machine() != 'arm64', reason='Real Apple silicon delivery')
@pytest.mark.parametrize('profile,rate', [(VT, Fraction(60)), (SW, None)])
def test_studio_main10_save_reopen_mark_export_decode_and_protect(
        app, make_editor, monkeypatch, tmp_path, profile, rate):
    media = _input(tmp_path / 'portrait.mkv', LOG)
    monkeypatch.setattr('lumen.beauty.detect_faces_rgb_u8', lambda *a, **kw: (FACE,))
    page = make_editor(shortcut_platform='macos')
    original = page.project
    original.width, original.height, original.fps_num, original.fps_den = W, H, 30, 1
    original.media.append(media)
    original.clips.append(Clip('portrait', media.id, original.video_tracks[0], 0, 0, N,
                               grade=Grade(input_encoding=LOG),
                               beauty=BeautySettings(enabled=True, smooth=.38, even_tone=.3)))
    original.validate()
    page.refresh()
    saved = tmp_path / 'Main10.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(saved), ''))
    page.shortcuts.actions['file.save'].trigger()
    assert page.project_path == saved and saved.is_file()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(saved), ''))
    page.shortcuts.actions['file.open'].trigger()
    assert page.project is not original and page.project == original
    _mark(page, 1, 2)
    before = page.project.to_dict(), page.revision, page.editor.revision, saved.read_bytes()
    notices, warnings, pickers = [], [], []
    output = tmp_path / 'result.mp4'

    def save_movie(_parent, _title, default, extensions):
        pickers.append((default, extensions))
        return str(output.with_suffix('')), ''

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', save_movie)
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: notices.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: warnings.append(a[2]))
    _choose_and_export(page, profile, rate)
    pump(app, lambda: not page.jobs, 'Main 10 export did not finish', timeout=90)
    assert not warnings, warnings
    assert output.is_file() and pickers[0][0].endswith('.mp4') and '*.mp4' in pickers[0][1]
    fps = rate or Fraction(30)
    count = 4 if fps == 60 else 2
    assert notices == [tr('Your edited film is saved:\n{path}\n\n{frames} frames · {fps:g} fps',
                          path=output, frames=count, fps=float(fps))]
    streams = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe', '-count_frames',
        '-show_streams', '-of', 'json', str(output)], timeout=30))['streams']
    video, audio = streams
    assert (video['codec_name'], video['profile'], video['pix_fmt'], video['codec_tag_string']) == (
        'hevc', 'Main 10', 'yuv420p10le', 'hvc1')
    assert all(video[k] == 'bt709' for k in ('color_space', 'color_primaries', 'color_transfer'))
    assert (video['color_range'], video['width'], video['height']) == ('tv', W, H)
    assert Fraction(video['avg_frame_rate']) == fps and int(video['nb_read_frames']) == count
    assert audio['codec_name'] == 'aac' and int(audio['sample_rate']) == 48000
    assert int(audio['duration_ts']) * Fraction(audio['time_base']) == Fraction(2, 30)
    raw = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe',
        '-i', str(output), '-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p10le',
        '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], timeout=30)
    y = np.frombuffer(raw, '<u2').reshape(count, H * 3 // 2, W)[:, :H]
    # Independent scalar Apple Log → Rec.709 reference from the portrait fixture.
    expected = 64 + 876 * np.repeat([17639., 34137.], count // 2) / 65535
    markers = y[MARKER].mean(axis=(1, 2))
    np.testing.assert_allclose(markers, expected, rtol=0, atol=5)
    print(profile, video['profile'], video['pix_fmt'], 'fps', fps, 'frames', count, 'Y', markers)
    # Reopening the chooser starts at H.264. Explicitly choose Main 10 again and
    # select the same filename to exercise Studio's existing-file protection.
    encoded = output.read_bytes()
    _choose_and_export(page, profile, rate)
    assert len(pickers) == 2 and len(notices) == 1
    assert warnings == [tr('This editor does not overwrite exports or source files. Choose a new filename.')]
    assert not page.jobs and output.read_bytes() == encoded
    assert before == (page.project.to_dict(), page.revision, page.editor.revision, saved.read_bytes())


@mac
@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_marked_main10_controls_fit_narrow_dialog(app, project, locale):
    from PySide6.QtWidgets import QScrollArea
    set_locale(locale)
    dialog = ui.ExportProfileDialog(project, include_resolution=True, marked_range=(2, 22))
    try:
        dialog.resize(380, 580)
        dialog.show()
        dialog.video_bitrate.setText('5')
        _pick(dialog.profile_choice, VT)
        for _ in range(5):
            app.processEvents()
        scroll = dialog.findChild(QScrollArea)
        assert scroll.horizontalScrollBar().maximum() == 0
        assert dialog.width() <= dialog.screen().availableGeometry().width()
        for field in (dialog.profile_choice, dialog.range_only_choice, dialog.main10_reset):
            scroll.ensureWidgetVisible(field)
            app.processEvents()
            assert field.visibleRegion().boundingRect() == field.rect()
            text = field.currentText() if field is dialog.profile_choice else field.text()
            assert field.fontMetrics().horizontalAdvance(text) + 10 <= field.width()
        for note in (dialog.profile_detail, dialog.profile_limits):
            assert note.height() >= note.heightForWidth(note.width())
    finally:
        dialog.close()
