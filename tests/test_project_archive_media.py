"""Move only the archive, then reopen and render through the actual Qt editor."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QSettings, QUrl
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox, QPushButton

from lumen import ui_project_archive
from lumen.media import ffmpeg_available, ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Clip, Grade, Project
from lumen.project_archive import collect_and_archive_project
from lumen.render import RenderEngine
from lumen.ui import MainWindow
from test_studio_export_resolution import app, export
from test_studio_paused_trim import pump


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
WIDTH, HEIGHT, LENGTH = 160, 90, 6
LUMA, TONES = (60, 115), (440, 880)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _project(root):
    root.mkdir()
    lut = root / '反相 look.cube'
    lut.write_text('LUT_3D_SIZE 2\n' + ''.join(
        f'{1-r} {1-g} {1-b}\n' for b in (0, 1) for g in (0, 1) for r in (0, 1)))
    project = Project(name='Portable', width=WIDTH, height=HEIGHT, fps_num=30, fps_den=1)
    for index, (luma, hz) in enumerate(zip(LUMA, TONES)):
        path = root / f'camera {index}' / 'take.mp4'
        path.parent.mkdir()
        frame = bytes([luma]) * (WIDTH * HEIGHT) + bytes([128]) * (WIDTH * HEIGHT // 2)
        subprocess.run([
            ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
            '-s', f'{WIDTH}x{HEIGHT}', '-r', '30', '-i', 'pipe:0',
            '-f', 'lavfi', '-i', f'sine=f={hz}:r=48000:duration=0.4',
            '-c:v', 'libx264', '-crf', '0', '-threads:v', '1', '-colorspace', 'bt709',
            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
            '-c:a', 'aac', str(path)], input=frame * 12, timeout=30, check=True)
        media = probe(path)
        assert media.has_video and media.has_audio
        project.media.append(media)
        grade = Grade(lut_path=str(lut)) if index == 0 else Grade()
        project.clips.append(Clip(str(index), media.id, 0, index * LENGTH, 0, LENGTH, grade=grade))
    project.validate()
    assert len({_digest(Path(m.path)) for m in project.media}) == 2
    return project


def _decode(path):
    """Check authored picture and sound independently of the application's media APIs."""
    info = json.loads(subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)],
        timeout=30))
    video, audio = info['streams']
    assert (video['codec_name'], video['width'], video['height'], int(video['nb_read_frames'])) == (
        'h264', WIDTH, HEIGHT, 2 * LENGTH)
    assert (audio['codec_name'], audio['sample_rate']) == ('aac', '48000')

    def raw(*args):
        return subprocess.check_output(
            [ffmpeg_binary(), '-v', 'error', '-nostdin', '-i', str(path), *args, 'pipe:1'], timeout=30)

    rgb = raw('-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24',
              '-threads:v', '1', '-f', 'rawvideo')
    pcm = raw('-map', '0:a:0', '-ac', '1', '-ar', '48000', '-c:a', 'pcm_s16le', '-f', 's16le')
    picture = np.frombuffer(rgb, np.uint8).reshape(2 * LENGTH, HEIGHT, WIDTH, 3)
    samples = np.frombuffer(pcm, '<i2')
    span = LENGTH * 48000 // 30
    assert len(samples) >= 2 * span
    for i, (y, hz) in enumerate(zip(LUMA, TONES)):
        # The first take must be inverted by the actual LUT. The second is neutral.
        level = (y - 16) / 219
        expected = level if i else 1 - level
        np.testing.assert_allclose(picture[i * LENGTH:(i + 1) * LENGTH] / 255,
                                   expected, atol=.025, rtol=0)
        section = samples[i * span + span // 4:i * span + 3 * span // 4]
        assert max(abs(section.astype(np.int32))) > 500
        assert np.argmax(np.abs(np.fft.rfft(section))) * 48000 / len(section) == hz
    return rgb, pcm


@contextmanager
def _window(app, root, project=None):
    root.mkdir()
    settings = QSettings(str(root / 'window.ini'), QSettings.Format.IniFormat)
    win = MainWindow(workspace_settings=settings, shortcut_settings=settings, ui_language='en',
                     sound_library_root=root / 'sounds', recovery_root=root / 'recovery',
                     initial_project=project)
    try:
        win.show()
        app.processEvents()
        yield win
    finally:
        for job in list(win.jobs):
            job.cancel.set()
        pump(app, lambda: not win.jobs, 'Project job cleanup did not finish', timeout=60)
        win.dirty = False
        win.close()
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def _state(win):
    return dict(revision=win.revision, editor_revision=win.editor.revision,
                project=win.project_path.name if win.project_path else None, dirty=win.dirty,
                selection=win.selection, playhead=win.timeline.playhead,
                jobs=len(win.jobs), mode=win.preview_mode, preview_revision=win.preview_revision,
                preview_active=win.preview_job is not None, export_active=win.export_job is not None,
                progress_active=win._progress_job is not None, progress=win.progress_bar.value(),
                cancel_visible=win.cancel_button.isVisible(), export_enabled=win.export_button.isEnabled())


def _archive(app, win, destination, as_zip, monkeypatch, information, errors, states):
    original = win.project
    before = deepcopy(original)
    states['before'] = _state(win)
    results = []

    def collect(snapshot, *args, **kwargs):
        assert snapshot == before and snapshot is not original
        result = collect_and_archive_project(snapshot, *args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(ui_project_archive, 'collect_and_archive_project', collect)
    if as_zip:
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(destination), ''))
    else:
        destination.mkdir()
        monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *_: str(destination))
    dialog = ui_project_archive.ProjectArchiveDialog(win)
    dialog.show()
    app.processEvents()
    dialog.zip_check.setChecked(as_zip)
    assert not dialog.include_unused_check.isChecked()
    dialog.findChild(QPushButton, 'primary').click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    states['collecting'] = _state(win)
    assert len(win.jobs) == 1 and win._progress_job in win.jobs
    assert win.preview_job is None and win.archive_job is win._progress_job
    pump(app, lambda: not win.jobs, 'Collect and archive did not finish', timeout=60)
    states['archived'] = _state(win)
    assert not errors, errors
    assert len(results) == 1 and len(information) == 1
    result, = results
    assert result.output_path == destination and not result.missing_sources
    assert result.copied_files == 3 and result.total_bytes > 0
    assert str(destination) in information[0]
    assert win.project == before and states['archived'] == states['before']
    assert win._progress_job is None and not win.cancel_button.isVisible()


@pytest.mark.parametrize('as_zip', [False, True], ids=['folder', 'zip'])
def test_archive_relocates_media_and_lut_for_real_preview_and_export(
        app, tmp_path, monkeypatch, record_property, as_zip):
    root = tmp_path.resolve()
    # An optional test-only volume for native non-APFS archive transfers.
    # The video export engine independently requires hard links on macOS.
    external = os.environ.get('CUTCAT_TEST_ARCHIVE_VOLUME')
    volume = Path(tempfile.mkdtemp(dir=external)) if external else root
    source, old, moved = root / 'synthetic', volume / 'first location', volume / '迁移 new location'
    old.mkdir()
    project = _project(source)
    media_hashes = {m.id: _digest(Path(m.path)) for m in project.media}
    lut_hash = _digest(Path(project.clips[0].grade.lut_path))
    engine = RenderEngine(timeout=45)
    try:
        preview_before = _decode(engine.preview(project))
        export_before = _decode(engine.render(project, root / 'before.mp4'))
    finally:
        engine.close()

    errors, information, states = [], [], {}
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: errors.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: information.append(args[2]))
    destination = old / ('archive.zip' if as_zip else 'archive')
    with _window(app, root / 'origin-ui', deepcopy(project)) as win:
        _archive(app, win, destination, as_zip, monkeypatch, information, errors, states)

    if as_zip:
        with zipfile.ZipFile(destination) as bundle:
            assert bundle.testzip() is None
            assert len(bundle.namelist()) == len(set(bundle.namelist()))
            for name in bundle.namelist():
                assert (moved / name).resolve().is_relative_to(moved)
            bundle.extractall(moved)
        destination.unlink()
    else:
        destination.rename(moved)
    # Only these two directories were created for this pytest case. No source,
    # staging path, existing archive, original editor or render cache can be reused.
    shutil.rmtree(source)
    old.rmdir()
    assert not source.exists() and not old.exists()
    manifest = json.loads((moved / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['copied_files'] == len(manifest['files']) == 3 and not manifest['missing_sources']
    assert manifest['total_bytes'] == sum(item['bytes'] for item in manifest['files'])
    assert {item['sha256'] for item in manifest['files']} == {*media_hashes.values(), lut_hash}
    for item in manifest['files']:
        path = (moved / item['relative_path']).resolve(strict=True)
        assert path.is_relative_to(moved)
        assert path.stat().st_size == item['bytes'] and _digest(path) == item['sha256']
    project_path = moved / manifest['project_file']
    assert project_path.resolve(strict=True).is_relative_to(moved) and project_path.suffix == '.lumen'
    data = json.loads(project_path.read_text(encoding='utf-8'))
    for reference in [m['path'] for m in data['media']] + [data['clips'][0]['grade']['lut_path']]:
        assert not Path(reference).is_absolute() and (project_path.parent / reference).resolve().is_relative_to(moved)
    loaded = Project.load(project_path)
    assert not loaded.missing_media()
    assert len({m.path for m in loaded.media}) == 2
    expected = deepcopy(project)
    for media in loaded.media:
        path = Path(media.path)
        assert path.is_relative_to(moved) and _digest(path) == media_hashes[media.id]
        next(m for m in expected.media if m.id == media.id).path = media.path
    lut = Path(loaded.clips[0].grade.lut_path)
    assert lut.is_relative_to(moved) and _digest(lut) == lut_hash
    expected.clips[0].grade.lut_path = str(lut)
    assert loaded == expected

    with _window(app, root / 'destination-ui') as win:
        assert win.open_project_path(project_path)
        states['opened'] = _state(win)
        assert not errors and len(information) == 1, (errors, information)
        assert win.project_path == project_path and win.project == loaded and not win.dirty
        assert win.preview_revision == -1 and not win.preview_paths
        win.build_preview(autoplay=False)
        states['previewing'] = _state(win)
        assert win.preview_job in win.jobs
        pump(app, lambda: not win.jobs, 'Migrated preview did not finish', timeout=60)
        states['previewed'] = _state(win)
        assert not errors and win.preview_revision == win.revision, errors
        assert win.loaded_preview_mode == win.preview_mode == 'graded'
        path = win.preview_paths[win.revision, win.preview_mode]
        assert win.player.source() == QUrl.fromLocalFile(str(path))
        assert _decode(path) == preview_before
        output = root / 'after.mp4'

        def choose(dialog):
            dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData('h264_8bit'))

        start_job = win.start_job

        def observe_export(*args, **kwargs):
            job = start_job(*args, **kwargs)
            if win.export_job is job:
                states['exporting'] = _state(win)
            return job

        with monkeypatch.context() as picker:
            picker.setattr(win, 'start_job', observe_export)
            video, audio, notifications = export(app, win, picker, output, choose)
        states['exported'] = _state(win)
        assert states['exporting']['export_active'] and states['exporting']['progress_active']
        assert notifications and video['codec_name'] == 'h264' and audio['codec_name'] == 'aac'
        assert _decode(output) == export_before
        assert win.project == loaded and win.project_path == project_path
        assert win.revision == states['opened']['revision'] and not win.dirty
        assert not errors and not win.jobs and win._progress_job is None
        assert win.preview_job is win.export_job is None and not win.cancel_button.isVisible()
        assert win.export_button.isEnabled()
    record_property('archive_ui', json.dumps(states, sort_keys=True))


@pytest.mark.parametrize('cancelled', [False, True])
def test_archive_job_does_not_announce_success_on_missing_or_cancelled_source(
        app, tmp_path, monkeypatch, cancelled):
    import threading
    from lumen import project_archive
    from lumen.model import Media
    root = tmp_path.resolve()
    warnings, successes = [], []
    begin, resume = threading.Event(), threading.Event()
    target = root / 'never.zip'
    video = root / 'fixture.mov'
    p = Project(media=[Media('m', str(video), 'synthetic', 1, 160, 90)],
                clips=[Clip('c', 'm', 0, 0, 0, 5)])
    if cancelled:
        video.write_bytes(b'fixture')
        original = project_archive._copy

        def wait_for_cancel(*args, **kwargs):
            begin.set()
            assert resume.wait(10)
            return original(*args, **kwargs)
        monkeypatch.setattr(project_archive, '_copy', wait_for_cancel)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QMessageBox, 'information', lambda *args: successes.append(args[2]))
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(target), ''))
    with _window(app, root / 'window', deepcopy(p)) as win:
        dialog = ui_project_archive.ProjectArchiveDialog(win)
        dialog.findChild(QPushButton, 'primary').click()
        assert win.preview_job is None and win.archive_job is win._progress_job
        if cancelled:
            try:
                pump(app, begin.is_set, 'Archive did not reach copy')
                win.cancel_button.click()
                assert win.archive_job.cancel.is_set()
            finally:
                resume.set()
        pump(app, lambda: not win.jobs, 'Archive task did not close')
        assert win.project == p and not successes
        assert len(warnings) == int(not cancelled)
        assert win.archive_job is win._progress_job is None
        assert not target.exists() and not list(root.glob('.cutcat-archive-*'))
