"""Exercise the Windows Qt export button with real synthetic media."""
import json
import subprocess
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from lumen.i18n import tr
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip
from lumen.ui_color_export import ExportProfileDialog
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


@pytest.fixture
def project(make_editor, tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin',
                    '-f', 'lavfi', '-i',
                    'color=red:s=160x90:r=25,drawbox=x=80:y=0:w=80:h=90:color=blue:t=fill',
                    '-f', 'lavfi', '-i', 'sine=f=440:r=48000', '-t', '0.24',
                    '-threads:v', '1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', str(source)], check=True, timeout=25)
    page = make_editor()
    p = page.project
    p.width, p.height, p.fps_num, p.fps_den = 160, 90, 25, 1
    p.media.append(probe(source))
    p.clips.append(Clip('v', p.media[-1].id, p.video_tracks[0], 0, 0, 4))
    p.validate()
    page.refresh()
    return page


def export(app, page, monkeypatch, output, select):
    accepted, warnings, information, problems = [], [], [], []
    def choose():
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, ExportProfileDialog):
            problems.append(f'Unexpected dialog: {dialog!r}')
            if dialog:
                dialog.reject()
            return
        try:
            select(dialog)
            dialog.continue_button.click()
            accepted.append(dialog.selected_profile)
        except Exception as exc:
            problems.append(repr(exc))
            dialog.reject()
            return
        if dialog.isVisible():
            problems.append(dialog.validation_notice.text())
            dialog.reject()

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(output), ''))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: information.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a: warnings.append(a[2]))
    QTimer.singleShot(0, choose)
    page.export_button.click()
    assert not problems, problems
    assert accepted and accepted[0] is not None
    pump(app, lambda: not page.jobs, 'Export did not finish', timeout=90)
    assert not warnings, warnings
    assert output.is_file(), information
    data = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-count_frames', '-show_streams',
        '-of', 'json', str(output)], timeout=45))
    video, audio = data['streams']
    return video, audio, information


def assert_picture(output, portrait):
    width, height = (18, 32) if portrait else (32, 18)
    raw = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(output),
        '-frames:v', '1', '-vf', f'scale={width}:{height}', '-pix_fmt', 'rgb24',
        '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], timeout=45)
    assert len(raw) == width * height * 3
    def rgb(x, y):
        i = 3 * (x + width * y)
        return tuple(raw[i:i+3])
    r, g, b = rgb(width//4, height//2)
    assert r > 160 and max(g, b) < 50, (r, g, b)
    r, g, b = rgb(width*3//4, height//2)
    assert b > 150 and max(r, g) < 50, (r, g, b)
    if portrait:
        assert max(rgb(width//2, 1)) < 12
        assert max(rgb(width//2, height-2)) < 12


@pytest.mark.parametrize('size', [(3840,2160), (2160,3840)])
def test_4k_output_from_live_dialog(app, project, monkeypatch, tmp_path, size):
    p = project.project
    before = p.to_dict()
    revision = project.revision
    output = tmp_path / 'film.mp4'
    def select(dialog):
        box = dialog.output_size_choice
        idx = box.findData(f"{size[0]}x{size[1]}")
        assert idx >= 0
        box.setCurrentIndex(idx)
        assert str(size[0]) in box.currentText() and str(size[1]) in box.currentText()
    v, a, _ = export(app, project, monkeypatch, output, select)
    assert (v['width'], v['height'], v['codec_name'], v['pix_fmt']) == (*size, 'h264', 'yuv420p')
    assert v['nb_read_frames'] == '4'
    assert v['avg_frame_rate'] == '25/1'
    assert v['sample_aspect_ratio'] == '1:1'
    assert v['color_space'] == v['color_primaries'] == v['color_transfer'] == 'bt709'
    assert a['codec_name'] == 'aac' and a['sample_rate'] == '48000'
    assert_picture(output, size[0] < size[1])
    assert p.to_dict() == before and project.revision == revision


def test_prores_4k_keeps_ten_bit_and_rec709(app, project, monkeypatch, tmp_path):
    output = tmp_path / 'master.mov'
    def select(dialog):
        dialog.profile_choice.setCurrentIndex(
            dialog.profile_choice.findData('prores_422_hq_10bit'))
        dialog.output_size_choice.setCurrentIndex(
            dialog.output_size_choice.findData('3840x2160'))
    v, a, _ = export(app, project, monkeypatch, output, select)
    assert (v['width'], v['height'], v['codec_name'], v['pix_fmt'], v['profile']) == (
        3840, 2160, 'prores', 'yuv422p10le', 'HQ')
    assert v['nb_read_frames'] == '4'
    assert v['color_space'] == v['color_primaries'] == v['color_transfer'] == 'bt709'
    assert a['codec_name'] == 'aac'
    assert_picture(output, False)


def test_match_project_still_exports_at_native_size(app, project, monkeypatch, tmp_path):
    output = tmp_path / 'same.mp4'
    def select(dialog):
        assert dialog.output_size_choice.currentData() is None
        assert '160' in dialog.output_size_choice.currentText()
        assert '90' in dialog.output_size_choice.currentText()
    v, _, _ = export(app, project, monkeypatch, output, select)
    assert (v['width'], v['height'], v['nb_read_frames']) == (160, 90, '4')


def test_4k_resizing_leaves_export_only_and_invalid_sizes_fail_closed(project, tmp_path):
    from lumen.render import RenderEngine, RenderError

    out = tmp_path / 'blocked.mp4'
    engine = RenderEngine()
    try:
        for size in ((7682, 4320), (3840.0, 2160), [3840, 2160], (3841, 2160)):
            with pytest.raises(RenderError, match='even widths and heights'):
                engine.render(project.project, out, output_size=size)
        with pytest.raises(RenderError, match='only be selected for export'):
            engine.render(project.project, out, preview=True, output_size=(3840, 2160))
    finally:
        engine.close()
    assert not out.exists()


def test_8k_canvas_with_enabled_sticker_still_hits_compositor_budget(project, tmp_path):
    from PIL import Image
    from lumen.model import Overlay
    from lumen.render import RenderEngine, RenderError
    from lumen.sticker_assets import load_sticker

    sticker = tmp_path / 'sticker.png'
    Image.new('RGBA', (16, 16), (30, 245, 20, 255)).save(sticker)
    digest = load_sticker(sticker).digest
    p = project.project
    p.width, p.height = 7680, 4320
    p.overlays.append(Overlay('s', str(sticker), digest, 0, 4))
    p.validate()
    engine = RenderEngine()
    out = tmp_path / 'sticker-8k.mp4'
    try:
        with pytest.raises(RenderError, match='Sticker composition supports at most'):
            engine.render(p, out)
    finally:
        engine.close()
    assert not out.exists()


def test_output_choice_and_explanation_localized(app, project):
    from lumen.i18n import set_locale
    try:
        set_locale('zh-CN')
        dlg = ExportProfileDialog(project.project, include_resolution=True)
        assert dlg.output_size_choice.accessibleName() == '输出分辨率'
        assert dlg.output_size_choice.itemText(1) == '横版 4K（3840 × 2160）'
        assert dlg.output_size_choice.itemText(2) == '竖版 4K（2160 × 3840）'
        dlg.output_size_choice.setCurrentIndex(2)
        dlg.reject()
        assert dlg.selected_settings is None
    finally:
        set_locale('en')


@pytest.mark.parametrize('boundary', ['settings', 'filename', 'settings-cancel', 'filename-cancel', 'tab-cycle'])
def test_qt_export_rechecks_reviewed_timeline(app, project, tmp_path, monkeypatch, boundary):
    from lumen.ui_project_tabs import project_tab_host

    page = project
    output = tmp_path / 'should-not-export.mp4'
    filenames, jobs, errors = [], [], []
    changed = []

    def queued_edit():
        changed.append(page.edit(lambda: page.editor.add_caption(0, 1, 'New cue', 'en')))

    def choose():
        dlg = QApplication.activeModalWidget()
        if not isinstance(dlg, ExportProfileDialog):
            errors.append('Expected real format dialog')
            if dlg is not None:
                dlg.reject()
            return
        if boundary in ('settings', 'settings-cancel'):
            queued_edit()
        elif boundary == 'tab-cycle':
            host = project_tab_host(page)
            other = type(page)()
            host.add_draft(other)
            host.tabs.setCurrentWidget(page)
        if boundary == 'settings-cancel':
            dlg.reject()
        else:
            dlg.continue_button.click()

    def filename(*args, **kwargs):
        filenames.append(True)
        if boundary in ('filename', 'filename-cancel'):
            queued_edit()
        return ('' if boundary == 'filename-cancel' else str(output)), ''

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', filename)
    monkeypatch.setattr(page, 'start_job', lambda *args, **kw: jobs.append((args, kw)))
    QTimer.singleShot(0, choose)
    page.export_button.click()
    assert not errors
    assert bool(filenames) == (boundary in ('filename', 'filename-cancel'))
    assert not jobs and not output.exists()
    if boundary != 'tab-cycle':
        assert changed and changed[0] and page.project.captions[0].text == 'New cue'
    message = page.statusBar().currentMessage()
    if boundary.endswith('-cancel'):
        assert str(tr('The project changed while export was open. Review the timeline and start export again.')) not in message
    else:
        assert str(tr('The project changed while export was open. Review the timeline and start export again.')) in message

