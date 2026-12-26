"""Exercise the real Studio In/Out controls, export worker and encoded file."""
from fractions import Fraction
import json
from math import ceil
import subprocess

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from lumen.color_output import H264_8BIT, PRORES_10BIT
from lumen.i18n import set_locale, tr
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip
from lumen.ui_color_export import ExportProfileDialog
from lumen.ui_export_extra import ExtraExportDialog
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor


WIDTH, HEIGHT, RATE = 96, 64, 25
# Non-monotonic luma makes a shifted window or a frozen edge distinguishable.
Y = (30, 70, 115, 169, 204, 56, 99, 148, 191, 38, 81, 226)
IN, OUT = 3, 9  # Both displayed marks are inclusive.


def _mark(page, first=IN, last=OUT):
    for frame, name in ((first, 'in'), (last, 'out')):
        page.seek_frame(frame)
        action = page.shortcuts.actions['timeline.preview_' + name]
        assert action.isEnabled()
        action.trigger()
    assert page.timeline.preview_selection == (first, last + 1)


@pytest.fixture
def marked_page(make_editor, tmp_path):
    path = tmp_path / 'synthetic.mp4'
    pixels = WIDTH * HEIGHT
    raw = b''.join(bytes([level]) * pixels + bytes([128]) * (pixels // 2)
                   for level in (*Y, 212, 212))
    subprocess.run([
        ffmpeg_binary(), '-nostdin', '-v', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'yuv420p', '-s', f'{WIDTH}x{HEIGHT}', '-r', str(RATE),
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-crf', '0', '-threads:v', '1',
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
        '-color_trc', 'bt709', str(path)], input=raw, check=True, timeout=20)
    page = make_editor(shortcut_platform='macos')
    project = page.project
    project.width, project.height = WIDTH, HEIGHT
    project.fps_num, project.fps_den = RATE, 1
    media = probe(path)
    assert media.has_video and not media.has_audio
    project.media.append(media)
    project.clips.append(Clip('video', media.id, project.video_tracks[0], 0, 0, len(Y)))
    project.validate()
    page.refresh()
    _mark(page)
    return page


def _verify_output(path, video, audio, start, end, rate):
    # Independent timeline math. The production timing helper is under test.
    count = ceil(Fraction(end - start, RATE) * rate)
    assert (video['codec_name'], video['width'], video['height']) == ('h264', WIDTH, HEIGHT)
    assert int(video['nb_read_frames']) == count and Fraction(video['avg_frame_rate']) == rate
    assert (audio['codec_name'], audio['sample_rate'], int(audio['start_pts'])) == ('aac', '48000', 0)
    assert int(audio['duration_ts']) * Fraction(audio['time_base']) == Fraction(end - start, RATE)
    frames = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=pts', '-of', 'json', str(path)], timeout=20))['frames']
    assert [int(f['pts']) * Fraction(video['time_base']) for f in frames] == [
        Fraction(i, 1) / rate for i in range(count)]
    raw = subprocess.check_output([
        ffmpeg_binary(), '-nostdin', '-v', 'error', '-i', str(path), '-map', '0:v:0',
        '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-threads:v', '1',
        '-f', 'rawvideo', 'pipe:1'], timeout=20)
    pixels = WIDTH * HEIGHT
    pictures = np.frombuffer(raw, np.uint8).reshape(count, pixels * 3 // 2)
    # Sample the source at each output frame start. Allow small H.264 luma error.
    expected = [Y[start + int(i * RATE / rate)] for i in range(count)]
    assert (expected[0], expected[-1]) == (Y[start], Y[end - 1])
    for frame, level in zip(pictures, expected, strict=True):
        np.testing.assert_allclose(frame[:pixels], level, rtol=0, atol=4)
    return count


@pytest.mark.parametrize('range_only,rate,locale', [
    (True, None, 'en'),
    (True, Fraction(30000, 1001), 'zh-CN'),
    (False, Fraction(30000, 1001), 'en'),
], ids=['marked-native', 'marked-ntsc', 'explicit-whole-timeline'])
def test_real_marked_export_pixels_pts_and_completion(
        app, marked_page, tmp_path, monkeypatch, range_only, rate, locale):
    page = marked_page
    set_locale(locale)
    before = page.project.to_dict(), page.revision, page.editor.revision
    path = tmp_path / 'delivery.mp4'

    def choose(dialog):
        assert dialog.profile_choice.currentData() == H264_8BIT.key
        box = dialog.range_only_choice
        assert box is not None and box.isChecked() and box.isEnabled()
        if rate is not None:
            index = dialog.output_rate_choice.findData(str(rate))
            assert index > 0
            dialog.output_rate_choice.setCurrentIndex(index)
        if not range_only:
            box.click()
        assert box.isChecked() == range_only

    video, audio, messages = export(app, page, monkeypatch, path, choose)
    start, end = (IN, OUT + 1) if range_only else (0, len(Y))
    fps = rate or Fraction(RATE)
    count = _verify_output(path, video, audio, start, end, fps)
    assert (page.project.to_dict(), page.revision, page.editor.revision) == before
    assert page.timeline.preview_selection == (IN, OUT + 1)
    assert page.export_job is None and not page.jobs and not page.editor.can_undo
    assert messages == [tr('Your edited film is saved:\n{path}\n\n{frames} frames · {fps:g} fps',
                           path=path, frames=count, fps=float(fps))]


@pytest.mark.parametrize('extra', [False, True], ids=['movie', 'gif-and-png'])
@pytest.mark.parametrize('locale', ['en', 'zh-CN'])
def test_export_dialog_displays_inclusive_out(marked_page, extra, locale):
    set_locale(locale)
    selection = marked_page.timeline.preview_selection
    if extra:
        dialog = ExtraExportDialog(marked_page, marked_range=selection)
        box = dialog.range_check
    else:
        dialog = ExportProfileDialog(marked_page.project, marked_page,
                                     include_resolution=True, marked_range=selection)
        box = dialog.range_only_choice
    try:
        assert box.isEnabled() and box.isChecked()
        assert box.text() == tr('Export marked range only (I → O: f{start}–f{end}, {count} frames)',
                                start=IN, end=OUT, count=OUT - IN + 1)
    finally:
        dialog.reject()
        dialog.deleteLater()


@pytest.mark.parametrize('range_only', [False, True])
def test_format_roundtrip_preserves_explicit_range_choice(marked_page, range_only):
    selection = marked_page.timeline.preview_selection
    dialog = ExportProfileDialog(marked_page.project, marked_page, include_resolution=True,
                                 marked_range=selection)
    try:
        box = dialog.range_only_choice
        box.setChecked(range_only)
        profiles = dialog.profile_choice
        profiles.setCurrentIndex(profiles.findData(PRORES_10BIT.key))
        assert not box.isEnabled()  # Existing Studio guard against ProRes range export.
        assert not box.isChecked()
        # Editing another field while ProRes is selected must not erase the choice.
        dialog.output_rate_choice.setCurrentIndex(1)
        dialog.output_rate_choice.setCurrentIndex(0)
        profiles.setCurrentIndex(profiles.findData(H264_8BIT.key))
        assert box.isEnabled() and box.isChecked() == range_only
        dialog.accept()
        assert dialog.selected_settings.frame_window == (selection if range_only else None)
    finally:
        dialog.deleteLater()


def test_prores_requires_explicit_whole_timeline_when_marked(marked_page):
    set_locale('en')
    dialog = ExportProfileDialog(marked_page.project, marked_page, include_resolution=True,
                                 marked_range=marked_page.timeline.preview_selection)
    try:
        profiles = dialog.profile_choice
        profiles.setCurrentIndex(profiles.findData(PRORES_10BIT.key))
        dialog.continue_button.click()
        assert dialog.selected_settings is None and dialog.selected_profile is None
        assert not dialog.validation_notice.isHidden()
        assert 'ProRes exports the whole timeline' in dialog.validation_notice.text()
        set_locale('zh-CN')
        assert 'ProRes 只能导出整条时间线' in dialog.validation_notice.text()
        profiles.setCurrentIndex(profiles.findData(H264_8BIT.key))
        assert dialog.validation_notice.isHidden() and dialog.range_only_choice.isChecked()
        dialog.range_only_choice.click()
        profiles.setCurrentIndex(profiles.findData(PRORES_10BIT.key))
        dialog.continue_button.click()
        assert dialog.selected_profile == PRORES_10BIT.key
        assert dialog.selected_settings.frame_window is None
    finally:
        dialog.deleteLater()


def _open_and_cancel(page, extra):
    """Observe a real modal if the entry accepted the marks. Never select a destination."""
    dialogs = []

    def cancel():
        dialog = QApplication.activeModalWidget()
        if dialog is not None:
            dialogs.append((type(dialog), getattr(dialog, '_marked_range', None)))
            dialog.reject()

    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(cancel)
    timer.start(0)
    try:
        if extra:
            page.open_extra_export_ui()
        else:
            assert page.export_button.isEnabled()
            page.export_button.click()
    finally:
        timer.stop()
    assert not page.jobs and page.export_job is None
    return dialogs


@pytest.mark.parametrize('extra', [False, True], ids=['movie', 'gif-and-png'])
@pytest.mark.parametrize('reason,locale', [
    ('reversed', 'en'), ('empty', 'zh-CN'), ('shortened', 'zh-CN'),
])
def test_invalid_double_marks_stop_before_export_chooser(marked_page, extra, reason, locale):
    page = marked_page
    set_locale(locale)
    if reason == 'reversed':
        _mark(page, 9, 3)
    elif reason == 'empty':
        _mark(page, 4, 3)  # Out 3 inclusive gives exclusive end 4, equal to In.
    else:
        # Session marks stay at fixed frames when an edit shortens the timeline.
        page.project.clips[0].duration = OUT
        page.project.validate()
        page.refresh()
        assert page.timeline.preview_selection == (IN, OUT + 1)
    selection = page.timeline.preview_selection
    page.statusBar().clearMessage()
    assert _open_and_cancel(page, extra) == []
    assert page.timeline.preview_selection == selection
    assert page.statusBar().currentMessage() == (
        'Choose a nonempty existing integer frame range.' if locale == 'en'
        else '请选择时间线内非空的整数帧区间。')


@pytest.mark.parametrize('extra', [False, True], ids=['movie', 'gif-and-png'])
@pytest.mark.parametrize('kind', ['in', 'out', 'single-frame', 'long'])
def test_export_entry_allows_partial_or_valid_marks_without_preview_cap(marked_page, extra, kind):
    page = marked_page
    if kind in ('in', 'out'):
        page.set_preview_mark('clear')
        page.seek_frame(IN)
        page.set_preview_mark(kind)
        assert page.timeline.preview_selection == ((IN, None) if kind == 'in' else (None, IN + 1))
        expected = None
    elif kind == 'single-frame':
        _mark(page, IN, IN)
        expected = IN, IN + 1
    else:
        # A long leading gap puts the final clip after both preview limits.
        page.project.clips[0].start = 640
        page.project.validate()
        page.refresh()
        _mark(page, 0, 640)
        expected = 0, 641
    chooser = ExtraExportDialog if extra else ExportProfileDialog
    assert _open_and_cancel(page, extra) == [(chooser, expected)]
