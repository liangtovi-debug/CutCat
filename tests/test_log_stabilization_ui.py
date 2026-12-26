"""Real explicit camera import, asynchronous inspector and SDR delivery paths."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import threading

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.i18n import set_locale
from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA, ffmpeg_binary
from test_studio_export_resolution import export
from test_studio_playback_integration import app, make_editor
from test_ui import pump_until


def _source(root, *, tagged=True, rate=25):
    video = root / '合成 Log.mov'
    metadata = ['-metadata', f'{APPLE_CUSTOM_GAMMA_TAG}={APPLE_LOG1_GAMMA}'] if tagged else []
    subprocess.run([
        ffmpeg_binary(), '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
        f'testsrc2=size=320x240:rate={rate}', '-frames:v', str(rate), '-an', '-vf',
        'format=yuv422p10le,setsar=1,setparams=range=limited:color_primaries=bt2020:colorspace=bt2020nc:color_trc=unknown',
        '-threads:v', '1', '-c:v', 'prores_ks', '-profile:v', '2', '-pix_fmt', 'yuv422p10le',
        '-color_primaries', 'bt2020', '-colorspace', 'bt2020nc', '-color_range', 'tv',
        *metadata, '-movflags', '+use_metadata_tags+write_colr', str(video)
    ], check=True, timeout=20)
    return video


@pytest.fixture
def studio(app, make_editor, monkeypatch):
    w = make_editor(shortcut_platform='macos')
    w.set_workspace_mode('professional')
    w.test_warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *args: w.test_warnings.append(str(args[2])))
    return w


def _load(w, app, monkeypatch, source):
    w.project.auto_match_first_clip = True
    monkeypatch.setattr(QFileDialog, 'getOpenFileNames', lambda *_: ([str(source)], ''))
    w.import_apple_log_button.click()
    pump_until(app, lambda: not w.jobs, timeout=15)
    assert not w.test_warnings, w.test_warnings
    media, = w.project.media
    assert media.input_encoding == 'apple_log_bt2020'
    w.bin.setCurrentRow(0)
    w.add_media_button.click()
    assert w.selected_clip().grade.input_encoding == 'apple_log_bt2020'
    w.inspector_tabs.setCurrentIndex(0)
    app.processEvents()


def _apply(w, app):
    w.inspector.ensureWidgetVisible(w.apply_stabilization_button)
    app.processEvents()
    assert w.apply_stabilization_button.isEnabled() and w.apply_stabilization_button.isVisible()
    QTest.mouseClick(w.apply_stabilization_button, Qt.MouseButton.LeftButton)
    pump_until(app, lambda: not w.jobs, timeout=30)


@pytest.mark.parametrize('rate', [24, 30, 60])
def test_auto_match_does_not_retime_camera_source(app, studio, tmp_path, monkeypatch, rate):
    w = studio
    _load(w, app, monkeypatch, _source(tmp_path, rate=rate))
    media, = w.project.media
    assert Fraction(media.fps_num, media.fps_den) == rate
    assert w.project.fps == rate


@pytest.mark.parametrize('route', ['preview', 'export', 'range', 'final'])
def test_tagged_log_real_ui_routes(app, studio, tmp_path, monkeypatch, route):
    w = studio
    src = _source(tmp_path)
    _load(w, app, monkeypatch, src)
    assert w.project.fps == 25
    w.stabilization_enabled.click()
    _apply(w, app)
    assert w.selected_clip().stabilization.enabled, w.test_warnings
    if route == 'preview':
        w.preview_button.click()
        pump_until(app, lambda: not w.jobs, timeout=60)
        assert not w.test_warnings, w.test_warnings
        assert w.preview_revision == w.revision
    elif route == 'export':
        video, audio, info = export(app, w, monkeypatch, tmp_path / 'film.mp4', lambda _: None)
        assert video['nb_read_frames'] == '25' and info
    else:
        dialog = w.open_range_preview() if route == 'range' else w.open_final_frame_preview()
        try:
            (dialog.build_button if route == 'range' else dialog.refresh_button).click()
            pump_until(app, lambda: dialog.current() or dialog.state == 'unsupported', timeout=60)
            assert dialog.current(), dialog.status.text()
        finally:
            dialog.reject()
            pump_until(app, lambda: not w.jobs, timeout=15)


@pytest.mark.parametrize('case', ['untagged', 'canvas', 'speed', 'space', 'assignment'])
def test_rejects_unqualified_input_before_edit(app, studio, tmp_path, monkeypatch, case):
    w = studio
    src = _source(tmp_path)
    _load(w, app, monkeypatch, src)
    if case == 'untagged':
        # Missing Log metadata may already fail ordinary camera import.
        # A replacement after successful explicit import must also be rejected.
        other = tmp_path / 'replacement'
        other.mkdir()
        _source(other, tagged=False).replace(src)
    elif case == 'canvas':
        w.edit(lambda: w.editor.set_canvas_size(640, 480))
    elif case == 'speed':
        w.speed_edit.setText('1.5')
        w.apply_speed()
        assert w.selected_clip().speed == Fraction(3, 2)
    elif case == 'space':
        from types import SimpleNamespace
        from lumen import log_stabilization
        set_locale('zh-CN')
        monkeypatch.setattr(log_stabilization, 'shutil', SimpleNamespace(
            disk_usage=lambda _: SimpleNamespace(free=0)))
    else:
        # Legacy/inconsistent file. Never change the input to evade a guard.
        w.selected_clip().grade.input_encoding = 'rec709'
    assert not w.test_warnings
    before = _history(w)
    w.stabilization_enabled.click()
    _apply(w, app)
    assert _history(w) == before
    assert w.test_warnings and 'Apple Log' in w.test_warnings[-1]
    if case == 'space':
        assert '磁盘空间不足' in w.test_warnings[-1]


def _history(w):
    return deepcopy(w.project), w.revision, w.editor.revision, len(w.editor._undo), len(w.editor._redo)


@pytest.mark.parametrize('reason', ['cancel', 'lock', 'draft', 'source', 'selection', 'revision', 'tab'])
def test_delayed_probe_never_commits_stale_settings(app, studio, tmp_path, monkeypatch, reason):
    from lumen import log_stabilization
    w = studio
    src = _source(tmp_path)
    _load(w, app, monkeypatch, src)
    verify = log_stabilization.verify_log_source
    inspected, release = threading.Event(), threading.Event()

    def hold(*args, **kwargs):
        assert threading.current_thread() is not threading.main_thread()
        result = verify(*args, **kwargs)
        inspected.set()
        assert release.wait(15)
        return result

    monkeypatch.setattr(log_stabilization, 'verify_log_source', hold)
    before = _history(w)
    w.stabilization_enabled.click()
    w.apply_stabilization_button.click()
    try:
        pump_until(app, lambda: inspected.is_set() or not w.jobs, timeout=20)
        assert inspected.is_set() and w.log_stabilization_job in w.jobs, w.test_warnings
        assert not w.apply_stabilization_button.isEnabled()
        assert not w.preview_button.isEnabled() and not w.export_button.isEnabled()
        assert _history(w) == before
        if reason == 'cancel':
            assert w.cancel_button.isEnabled()
            w.cancel_button.click()
            assert w.log_stabilization_job.cancel.is_set()
        elif reason == 'lock':
            w.toggle_track_edit_lock(w.selected_clip().track, True)
        elif reason == 'draft':
            w.stabilization_strength.setValue(.3)
        elif reason == 'source':
            new = tmp_path / 'other.mov'
            new.write_bytes(src.read_bytes())
            new.replace(src)
        elif reason == 'selection':
            ident = w.selected_clip().id
            w.select_clip('')
            w.select_clip(ident)
        elif reason == 'tab':
            settings = QSettings(str(tmp_path / 'other.ini'), QSettings.Format.IniFormat)
            page = type(w)(workspace_settings=settings, shortcut_settings=settings,
                           recovery_root=tmp_path / 'second-tab', ui_language='en')
            w._project_tabs.add_draft(page)
            assert not w._preview_tab_is_current()
            w._project_tabs.tabs.setCurrentWidget(w)
            assert w._preview_tab_is_current()
        else:
            w.edit(lambda: w.editor.update_clip(w.selected_clip().id, muted=True))
        expected = _history(w)
    finally:
        release.set()
        pump_until(app, lambda: not w.jobs, timeout=20)
    assert not w.selected_clip().stabilization.enabled
    assert _history(w) == expected
    assert w.log_stabilization_job is None and not w.test_warnings
    assert w.preview_button.isEnabled() and w.export_button.isEnabled()
    if reason == 'lock':
        assert not w.stabilization_enabled.isEnabled()
    elif reason == 'cancel':
        assert w.apply_stabilization_button.isEnabled()
    else:
        assert 'not applied' in w.statusBar().currentMessage()


def _enable_shake(w, app, monkeypatch, tmp_path):
    from test_log_stabilization_media import make_project
    src = Path(make_project(tmp_path, count=24, enabled=False).media[0].path)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    _load(w, app, monkeypatch, src)
    assert w.project.fps == 24 and w.project.duration_frames == 24
    before = _history(w)
    w.stabilization_enabled.click()
    w.stabilization_advanced_toggle.click()
    w.stabilization_smoothing.setValue(5)
    w.stabilization_max_zoom.setValue(1.2)
    assert _history(w) == before
    _apply(w, app)
    assert not w.test_warnings and w.selected_clip().stabilization.enabled, w.test_warnings
    assert len(w.editor._undo) == before[3] + 1
    return before[0], src, digest


@pytest.mark.parametrize('mode,locale', [('simple', 'zh-CN'), ('professional', 'en')])
def test_apply_disable_undo_save_reopen(app, studio, tmp_path, monkeypatch, mode, locale):
    w = studio
    w.set_workspace_mode(mode)
    set_locale(locale)
    before, src, digest = _enable_shake(w, app, monkeypatch, tmp_path)
    assert w.log_stabilization_note.isVisible()
    assert w.inspector.horizontalScrollBar().maximum() == 0
    assert 'ProRes 422' in w.stabilization_enabled.toolTip()
    for language, expected in (('zh-CN', '源文件'), ('en', 'source'), (locale, '源文件' if locale == 'zh-CN' else 'source')):
        set_locale(language)
        assert expected in w.log_stabilization_note.text()
        assert '1 GiB' in w.stabilization_enabled.toolTip()
    active = deepcopy(w.project)
    w.shortcuts.actions['edit.undo'].trigger()
    assert w.project == before
    w.shortcuts.actions['edit.redo'].trigger()
    assert w.project == active
    path = tmp_path / '防抖.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    w.shortcuts.actions['file.save'].trigger()
    assert path.is_file() and not w.dirty
    original = w.project
    saved = path.read_bytes()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    w.shortcuts.actions['file.open'].trigger()
    assert w.project is not original and w.project == active
    assert not w.editor.can_undo
    w.select_clip(active.clips[0].id)
    w.inspector_tabs.setCurrentIndex(0)
    assert w.stabilization_enabled.isChecked()
    assert not w.test_warnings
    w.stabilization_enabled.click()
    _apply(w, app)
    disabled = deepcopy(active)
    disabled.clips[0].stabilization.enabled = False
    assert w.project == disabled and len(w.editor._undo) == 1
    w.undo()
    assert w.project == active
    w.redo()
    assert w.project == disabled
    # Render after disabling, including after save, reopen and history replay.
    # The original jitter and the 1x source clock must both return.
    from lumen.render import RenderEngine
    from test_log_stabilization_media import _check_chart, _delivery, _markers, _raw, _rgb, _shift
    w.build_preview()
    pump_until(app, lambda: not w.jobs, timeout=60)
    assert w.preview_revision == w.revision and not w.test_warnings
    preview = w.preview_paths[(w.revision, 'graded')]
    decoded = _delivery(preview, w.project, 0, 24, 'preview')
    _check_chart(decoded, 0, 'preview')
    # Compare every decoded pixel with a fresh render from the untouched
    # pre-Apply project. No cache, saved settings or Undo snapshots in common.
    engine = RenderEngine(timeout=60)
    try:
        reference = engine.render(before, tmp_path / 'original.mp4', preview=True)
        np.testing.assert_array_equal(decoded, _rgb(reference))
    finally:
        engine.close()
    # The source and proxy subsample chroma. Use the neutral texture rather
    # than a red/blue chroma centroid for absolute integer pixel positions.
    texture = np.frombuffer(next(_raw('still', 2)), '<u2').reshape(240, 320)[24:72, 24:296]
    pattern = texture - texture.mean()
    measured = []
    for image in decoded:
        neutral = image[:, :, 1]
        def score(dx, dy):
            patch = neutral[24+dy:72+dy, 24+dx:296+dx]
            return np.mean(patch * pattern) / patch.std()
        _, x, y = max((score(x, y), x, y) for x in range(-8, 9) for y in range(-8, 9))
        measured.append((x, y))
    np.testing.assert_array_equal(measured, [_shift(i) for i in range(24)])
    _, span = _markers(decoded)
    np.testing.assert_allclose(span, 192, atol=.7, rtol=0)
    assert w.project == disabled
    assert path.read_bytes() == saved and hashlib.sha256(src.read_bytes()).hexdigest() == digest
    assert not w.test_warnings


def test_rendered_monitor_and_delivery_share_stabilized_pixels(app, studio, tmp_path, monkeypatch, record_property):
    from test_log_stabilization_media import _delivery, _check_chart, _markers
    w = studio
    _, src, digest = _enable_shake(w, app, monkeypatch, tmp_path)
    active = _history(w)
    w.audio.setMuted(True)
    accepted = []

    def observe(_):
        stamp = w.video.frame_provenance
        if stamp and not w.video.image.isNull() and w.video.proxy_frame is None:
            accepted.append((stamp.timeline_frame, w.video.image.copy()))

    w.video.frameChanged.connect(observe)
    w.preview_button.click()
    try:
        pump_until(app, lambda: not w.jobs and bool(accepted or w.test_warnings), timeout=60)
    finally:
        w.video.frameChanged.disconnect(observe)
        w.player.pause()
    assert accepted and not w.test_warnings, w.test_warnings
    preview = w.preview_paths[(w.revision, 'graded')]
    rendered = _delivery(preview, w.project, 0, 24, 'preview')
    _check_chart(rendered, 0, 'preview')
    frame, image = accepted[0]
    assert (image.width(), image.height()) == (320, 240)
    for x in (112, 144, 176, 208):
        displayed = np.array(image.pixelColor(x, 120).getRgb()[:3])
        np.testing.assert_allclose(displayed, 255 * rendered[frame, 120, x], atol=4, rtol=0)
    output = tmp_path / 'film.mp4'
    _, _, messages = export(app, w, monkeypatch, output, lambda _: None)
    assert len(messages) == 1
    delivered = _delivery(output, w.project, 0, 24, 'h264')
    _check_chart(delivered, 0, 'h264')
    monitor_xy, _ = _markers(rendered)
    movie_xy, _ = _markers(delivered)
    np.testing.assert_allclose(monitor_xy, movie_xy, atol=.5, rtol=0)
    assert np.std(movie_xy, axis=0).max() < 1.5
    assert _history(w) == active and hashlib.sha256(src.read_bytes()).hexdigest() == digest
    record_property('camera_delivery', json.dumps(dict(
        platform=app.platformName(), monitor_frame=frame, source=digest,
        preview=hashlib.sha256(Path(preview).read_bytes()).hexdigest(),
        delivery=hashlib.sha256(output.read_bytes()).hexdigest(),
        max_marker_error=float(abs(monitor_xy - movie_xy).max()),
        motion_std=movie_xy.std(axis=0).tolist())))


def test_before_after_revalidates_replaced_camera_source(app, studio, tmp_path, monkeypatch):
    w = studio
    _, src, _ = _enable_shake(w, app, monkeypatch, tmp_path)
    before = _history(w)
    w.build_preview()
    pump_until(app, lambda: not w.jobs, timeout=60)
    assert w.preview_revision == w.revision and not w.test_warnings
    w.preview_mode_choice.setCurrentIndex(1)
    pump_until(app, lambda: not w.jobs, timeout=60)
    assert w.loaded_preview_mode == 'bypass' and not w.test_warnings
    replacement = tmp_path / 'untagged'
    replacement.mkdir()
    _source(replacement, tagged=False, rate=24).replace(src)
    w.preview_mode_choice.setCurrentIndex(0)
    pump_until(app, lambda: not w.jobs, timeout=60)
    assert w.test_warnings and 'Apple Log' in w.test_warnings[-1]
    assert w.preview_revision != w.revision and w.video.image.isNull()
    assert _history(w) == before


def test_paused_scrub_final_range_and_grade_only_guard(app, studio, tmp_path, monkeypatch, record_property):
    from test_log_stabilization_media import _delivery, _check_chart, _markers
    from lumen.ui_range_preview import open_range_preview

    w = studio
    _, src, digest = _enable_shake(w, app, monkeypatch, tmp_path)
    baseline = _history(w)
    assert w.video.image.isNull() and w.video.proxy_image.isNull()
    w.seek_frame(5)
    w.set_preview_mark('in')
    w.seek_frame(18)
    w.set_preview_mark('out')
    w.seek_frame(12)
    pump_until(app, lambda: (w.video.proxy_frame == 12 and w.video.proxy_is_crisp)
               or 'unavailable' in w.preview_label.text(), timeout=40)
    assert w.video.proxy_frame == 12 and w.video.proxy_is_crisp, w.preview_label.text()
    image = w.video.proxy_image.convertToFormat(QImage.Format.Format_RGB888)
    assert (image.width(), image.height()) == (320, 240)
    scrub = np.frombuffer(image.constBits(), 'u1').reshape(1, 240, 320, 3) / 255.
    _check_chart(scrub, 12, 'scrub')
    grade = w.open_frame_grade_preview()
    try:
        assert grade.state == 'unsupported' and grade.snapshot is None
        assert 'active stabilization' in grade.status.text()
    finally:
        grade.reject()
    still = w.open_final_frame_preview()
    try:
        still.refresh_button.click()
        pump_until(app, lambda: still.current() or still.state == 'unsupported', timeout=40)
        assert still.current(), still.status.text()
        final = np.frombuffer(still.snapshot.rgb_bytes, 'u1').reshape(1, 240, 320, 3) / 255.
        _check_chart(final, 12, 'final')
        np.testing.assert_array_equal(scrub, final)
    finally:
        still.reject()
        pump_until(app, lambda: not w.jobs, timeout=10)
    dialog = open_range_preview(w, selected=True)
    try:
        dialog.build_button.click()
        pump_until(app, lambda: dialog.current() or dialog.state == 'unsupported', timeout=40)
        assert dialog.current(), dialog.status.text()
        snap = dialog.snapshot
        assert (snap.identity.start_frame, snap.identity.end_frame) == (5, 19)
        frames = _delivery(snap.path, w.project, 5, 19, 'range')
        _check_chart(frames, 5, 'range')
        xy, span = _markers(frames[7:8])
        final_xy, final_span = _markers(final)
        np.testing.assert_allclose(xy, final_xy, atol=.5, rtol=0)
        np.testing.assert_allclose(span, final_span, atol=.7, rtol=0)
        assert float(span[0]) > 192 * 1.015
        record_property('paused_log', json.dumps(dict(
            platform=app.platformName(), frame=12, start=5, end=19,
            rgb8=hashlib.sha256(image.constBits()).hexdigest(),
            bytes=image.sizeInBytes(), marker_center=xy.tolist(), span=span.tolist())))
    finally:
        dialog.reject()
        pump_until(app, lambda: not w.jobs, timeout=15)
    assert _history(w) == baseline and hashlib.sha256(src.read_bytes()).hexdigest() == digest


def test_hd_seek_and_live_refresh_each_analyze_once(app, studio, tmp_path, monkeypatch):
    from lumen import source_playback
    from test_log_stabilization_media import make_project

    w = studio
    src = make_project(tmp_path, count=8, enabled=False, hd=True).media[0].path
    _load(w, app, monkeypatch, src)
    w.stabilization_enabled.click()
    _apply(w, app)
    assert w.selected_clip().stabilization.enabled and not w.test_warnings
    baseline = _history(w)
    # Observe actual native composition passes. Both previous request sizes
    # need a full source analysis, even the proxy that immediately gets retired.
    captured = []
    render = source_playback._composited_still

    def trace(project, frame, span, size, *args, **kwargs):
        captured.append((frame, size))
        return render(project, frame, span, size, *args, **kwargs)

    monkeypatch.setattr(source_playback, '_composited_still', trace)
    for action in ('seek', 'refresh'):
        captured.clear()
        old = w.video.proxy_image.cacheKey()
        if action == 'seek':
            w.seek_frame(4)
        else:
            assert w.quick_monitor.refresh_live_frame(4)
        pump_until(app, lambda: (w.video.proxy_frame == 4 and w.video.proxy_is_crisp
                   and w.video.proxy_image.cacheKey() != old) or 'unavailable' in w.preview_label.text(),
                   timeout=40)
        assert w.video.proxy_frame == 4 and w.video.proxy_is_crisp, w.preview_label.text()
        assert captured == [(4, (1280, 720))]
        assert _history(w) == baseline
