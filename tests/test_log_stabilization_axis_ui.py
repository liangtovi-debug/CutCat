"""Explicit camera import must preserve display axes through the real editor."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QPushButton

from lumen.i18n import set_locale, tr_error
from lumen.media import APPLE_CUSTOM_GAMMA_TAG, APPLE_LOG1_GAMMA
from lumen.ui_project_manager import ProjectSpecDialog
from lumen.ui_range_preview import open_range_preview
from test_log_stabilization_media import (
    _check_chart, _delivery, _ff, _info, _markers, _raw, _sha, _shift, make_project,
)
from test_log_stabilization_ui import (
    app, make_editor, studio, _apply, _history, _load, export, pump_until,
)


def _portrait(root, angle, *, hd=False):
    raw = Path(make_project(root, count=8 if hd else 24, enabled=False, hd=hd).media[0].path)
    source = root / f'axis-{angle}.mov'
    _ff('-display_rotation', angle, '-i', raw, '-map', '0', '-c', 'copy',
        '-movflags', '+write_colr+use_metadata_tags', source)
    probe = _info(source)
    video, _ = probe['streams']
    assert (video['width'], video['height']) == ((1280, 720) if hd else (320, 240))
    assert video['pix_fmt'] == 'yuv422p10le'
    assert video['side_data_list'][0]['rotation'] % 360 == angle
    assert probe['format']['tags'][APPLE_CUSTOM_GAMMA_TAG] == APPLE_LOG1_GAMMA

    def picture_hash(path):
        return _ff('-noautorotate', '-i', path, '-map', '0:v', '-c', 'copy',
                   '-f', 'hash', '-hash', 'sha256', 'pipe:1')

    assert picture_hash(source) == picture_hash(raw)
    return source


def _chart(pixels, angle, start, route):
    # Undo only the authored CCW display rotation, independent of the editor.
    # Red (left in the encoded raster) must be below blue at 90°, above at 270°.
    assert pixels.shape[1:] == (320, 240, 3)
    grid = np.rot90(pixels, -(angle // 90), axes=(1, 2))
    _check_chart(grid, start, route)
    return grid


def _preview(w, app, angle):
    accepted = []

    def observe(_):
        stamp = w.video.frame_provenance
        if stamp and not w.video.image.isNull() and w.video.proxy_frame is None:
            accepted.append((stamp.timeline_frame, w.video.image.copy()))

    w.seek_frame(0)
    w.video.frameChanged.connect(observe)
    try:
        w.preview_button.click()
        pump_until(app, lambda: not w.jobs and bool(accepted or w.test_warnings), timeout=60)
    finally:
        w.video.frameChanged.disconnect(observe)
        w.player.pause()
    assert accepted and not w.test_warnings, w.test_warnings
    preview = w.preview_paths[(w.revision, 'graded')]
    decoded = _chart(_delivery(preview, w.project, 0, 24, 'preview'), angle, 0, 'preview')
    frame, image = accepted[0]
    assert 0 <= frame < 24 and (image.width(), image.height()) == (240, 320)
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    rgb = np.frombuffer(image.constBits(), 'u1').reshape(1, 320, 240, 3)
    displayed = _chart(rgb / 255., angle, frame, 'monitor')[0]
    chips = [112, 144, 176, 208]
    np.testing.assert_allclose(displayed[120, chips] * 255., decoded[frame, 120, chips] * 255.,
                               atol=4, rtol=0)
    return decoded, _sha(preview), frame


def _paused_and_range(w, app, angle):
    w.seek_frame(5)
    w.set_preview_mark('in')
    w.seek_frame(18)
    w.set_preview_mark('out')
    w.seek_frame(12)
    pump_until(app, lambda: (w.video.proxy_frame == 12 and w.video.proxy_is_crisp)
               or 'unavailable' in w.preview_label.text(), timeout=40)
    assert w.video.proxy_frame == 12 and w.video.proxy_is_crisp, w.preview_label.text()
    image = w.video.proxy_image.convertToFormat(QImage.Format.Format_RGB888)
    assert (image.width(), image.height()) == (240, 320)
    scrub = np.frombuffer(image.constBits(), 'u1').reshape(1, 320, 240, 3)
    _chart(scrub / 255., angle, 12, 'scrub')
    still = w.open_final_frame_preview()
    try:
        still.refresh_button.click()
        pump_until(app, lambda: still.current() or still.state == 'unsupported', timeout=40)
        assert still.current(), still.status.text()
        raw = np.frombuffer(still.snapshot.rgb_bytes, 'u1').reshape(1, 320, 240, 3)
        np.testing.assert_array_equal(scrub, raw)
        final = _chart(raw / 255., angle, 12, 'final')
    finally:
        still.reject()
        pump_until(app, lambda: not w.jobs, timeout=15)
    dialog = open_range_preview(w, selected=True)
    try:
        dialog.build_button.click()
        pump_until(app, lambda: dialog.current() or dialog.state == 'unsupported', timeout=40)
        assert dialog.current(), dialog.status.text()
        snap = dialog.snapshot
        assert (snap.identity.start_frame, snap.identity.end_frame) == (5, 19)
        frames = _chart(_delivery(snap.path, w.project, 5, 19, 'range'), angle, 5, 'range')
        xy, span = _markers(frames[7:8])
        final_xy, final_span = _markers(final)
        np.testing.assert_allclose(xy, final_xy, atol=.5, rtol=0)
        np.testing.assert_allclose(span, final_span, atol=.7, rtol=0)
        assert float(span[0]) > 192 * 1.015
        return hashlib.sha256(image.constBits()).hexdigest(), _sha(snap.path), _markers(frames)
    finally:
        dialog.reject()
        pump_until(app, lambda: not w.jobs, timeout=15)
        w.set_preview_mark('clear')


def _unstabilized(w, app, angle):
    w.build_preview()
    pump_until(app, lambda: not w.jobs, timeout=60)
    assert w.preview_revision == w.revision and not w.test_warnings, w.test_warnings
    preview = w.preview_paths[(w.revision, 'graded')]
    frames = _chart(_delivery(preview, w.project, 0, 24, 'preview'), angle, 0, 'preview')
    _, span = _markers(frames)
    np.testing.assert_allclose(span, 192, atol=.7, rtol=0)
    # Neutral texture follows authored jitter exactly even with subsampled chroma.
    pattern = np.frombuffer(next(_raw('still', 2)), '<u2').reshape(240, 320)[24:72, 24:296]
    pattern = pattern - pattern.mean()
    for index, frame in enumerate(frames):
        def score(dx, dy):
            patch = frame[24+dy:72+dy, 24+dx:296+dx, 1]
            return np.mean(patch * pattern) / patch.std()
        _, x, y = max((score(x, y), x, y) for x in range(-8, 9) for y in range(-8, 9))
        assert (x, y) == _shift(index)
    return hashlib.sha256(frames.tobytes()).hexdigest()


@pytest.mark.parametrize('angle', [90, 270])
def test_portrait_camera_workflow(app, studio, tmp_path, monkeypatch, angle, record_property):
    w = studio
    w.audio.setMuted(True)
    source = _portrait(tmp_path, angle)
    digest = _sha(source)
    _load(w, app, monkeypatch, source)
    media, = w.project.media
    record_property('axis_input', json.dumps(dict(
        platform=app.platformName(), angle=angle, source=digest,
        canvas=[w.project.width, w.project.height], media=[media.width, media.height])))
    assert (media.width, media.height) == (w.project.width, w.project.height) == (240, 320)
    assert w.project.fps == 24 and w.project.duration_frames == 24
    original_preview = _unstabilized(w, app, angle)
    before = _history(w)
    w.stabilization_enabled.click()
    w.stabilization_advanced_toggle.click()
    w.stabilization_smoothing.setValue(5)
    w.stabilization_max_zoom.setValue(1.2)
    assert _history(w) == before
    _apply(w, app)
    assert w.selected_clip().stabilization.enabled and not w.test_warnings, w.test_warnings
    assert len(w.editor._undo) == before[3] + 1
    active = deepcopy(w.project)
    w.shortcuts.actions['edit.undo'].trigger()
    assert w.project == before[0]
    w.shortcuts.actions['edit.redo'].trigger()
    assert w.project == active
    path = tmp_path / '竖屏.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_: (str(path), ''))
    w.shortcuts.actions['file.save'].trigger()
    assert path.is_file() and not w.dirty
    saved = _sha(path)
    original = w.project
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
    w.shortcuts.actions['file.open'].trigger()
    assert w.project is not original and w.project == active and not w.editor.can_undo
    w.select_clip(active.clips[0].id)
    w.inspector_tabs.setCurrentIndex(0)
    assert w.stabilization_enabled.isChecked()
    baseline = _history(w)
    paused, range_hash, (range_xy, range_span) = _paused_and_range(w, app, angle)
    rendered, preview, frame = _preview(w, app, angle)
    output = tmp_path / 'portrait.mp4'
    with monkeypatch.context() as dialog_patch:
        video, _, messages = export(app, w, dialog_patch, output, lambda _: None)
        assert len(messages) == 1 and video['nb_read_frames'] == '24'
        assert not any(item.get('rotation') for item in video.get('side_data_list', ()))
    movie = _chart(_delivery(output, w.project, 0, 24, 'h264'), angle, 0, 'h264')
    movie_xy, movie_span = _markers(movie)
    monitor_xy, monitor_span = _markers(rendered)
    np.testing.assert_allclose(monitor_xy, movie_xy, atol=.5, rtol=0)
    np.testing.assert_allclose(monitor_span, movie_span, atol=.7, rtol=0)
    np.testing.assert_allclose(range_xy, movie_xy[5:19], atol=.5, rtol=0)
    np.testing.assert_allclose(range_span, movie_span[5:19], atol=.7, rtol=0)
    assert np.std(movie_xy, axis=0).max() < 1.5 and movie_span.min() > 192 * 1.015
    assert _history(w) == baseline and not w.test_warnings
    w.stabilization_enabled.click()
    _apply(w, app)
    disabled = deepcopy(active)
    disabled.clips[0].stabilization.enabled = False
    assert w.project == disabled and len(w.editor._undo) == 1
    w.undo()
    assert w.project == active
    w.redo()
    assert w.project == disabled
    assert _unstabilized(w, app, angle) == original_preview
    assert w.project == disabled and not w.test_warnings
    assert _sha(path) == saved and _sha(source) == digest
    record_property('axis_delivery', json.dumps(dict(
        platform=app.platformName(), angle=angle, source=digest, preview=preview,
        delivery=_sha(output), paused=paused, range=range_hash, monitor_frame=frame,
        disabled_rgb=original_preview, motion_std=movie_xy.std(axis=0).tolist(),
        max_marker_error=float(abs(monitor_xy - movie_xy).max()),
        max_range_error=float(abs(range_xy - movie_xy[5:19]).max()))))


def test_real_project_format_fits_portrait_and_centers_bars(app, studio, tmp_path,
                                                            monkeypatch, record_property):
    w = studio
    w.audio.setMuted(True)
    src = _portrait(tmp_path, 90, hd=True)
    digest = _sha(src)
    _load(w, app, monkeypatch, src)
    assert (w.project.width, w.project.height) == (720, 1280)
    selected = []

    def choose():
        dialog = app.activeModalWidget()
        try:
            if isinstance(dialog, ProjectSpecDialog):
                dialog.aspect_combo.setCurrentIndex(dialog.aspect_combo.findData('3:4'))
                dialog.resolution_pills['720p'].click()
                selected.append(dialog.values()[1:3])
                dialog.findChild(QPushButton, 'primary').click()
        finally:
            if dialog and dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, choose)
    w.canvas_preset_choice.setCurrentIndex(w.canvas_preset_choice.findData('__custom__'))
    assert selected == [(720, 960)] and (w.project.width, w.project.height) == selected[0]
    w.stabilization_enabled.click()
    _apply(w, app)
    assert w.selected_clip().stabilization.enabled and not w.test_warnings, w.test_warnings
    before = _history(w)
    w.seek_frame(4)
    dialog = w.open_final_frame_preview()
    try:
        dialog.refresh_button.click()
        pump_until(app, lambda: dialog.current() or dialog.state == 'unsupported', timeout=40)
        assert dialog.current(), dialog.status.text()
        pixels = np.frombuffer(dialog.snapshot.rgb_bytes, 'u1').reshape(960, 720, 3)
        active = np.flatnonzero(pixels.any(axis=(0, 2)))
        np.testing.assert_array_equal(active, np.arange(90, 630))
        still = hashlib.sha256(dialog.snapshot.rgb_bytes).hexdigest()
    finally:
        dialog.reject()
        pump_until(app, lambda: not w.jobs, timeout=15)
    output = tmp_path / 'fit.mp4'
    video, _, messages = export(app, w, monkeypatch, output, lambda _: None)
    assert len(messages) == 1 and video['nb_read_frames'] == '8'
    movie = _delivery(output, w.project, 0, 8, '720p')
    assert movie.shape == (8, 960, 720, 3)
    # Leave the edge macroblock out of the black-level measurement.
    assert max(movie[:, :, :72].max(), movie[:, :, -72:].max()) <= 2 / 255.
    # Original 4x3 authored cells now cover 3 x 2.25 pixels after fitting.
    grid = np.rot90(movie[:, :, 90:630], -1, axes=(1, 2))
    rows = ((np.arange(240) + .5) * 2.25).astype(int)
    _check_chart(grid[:, rows, 1::3], 0, '720p')
    assert _history(w) == before and _sha(src) == digest
    record_property('axis_fit', json.dumps(dict(
        platform=app.platformName(), angle=90, source=digest, still=still, delivery=_sha(output),
        canvas=list(selected[0]), active_columns=[int(active[0]), int(active[-1]) + 1])))


@pytest.mark.parametrize('locale, size', [('zh-CN', (242, 160)), ('en', (80, 80))])
def test_inspector_explains_fit_and_rejects_invalid_canvas(app, studio, tmp_path,
                                                           monkeypatch, locale, size):
    from lumen.log_stabilization import LIMIT, validate_log_stabilization
    w = studio
    w.audio.setMuted(True)
    src = _portrait(tmp_path, 270)
    original = _sha(src)
    _load(w, app, monkeypatch, src)
    w.edit(lambda: w.editor.set_canvas_size(*size))
    assert (w.project.width, w.project.height) == size
    before = _history(w)
    try:
        set_locale(locale)
        tip = w.stabilization_enabled.toolTip()
        for term in ('90°', '270°', '64', '1 GiB', '黑边' if locale == 'zh-CN' else 'black bars'):
            assert term in tip
        assert ('运动分析代理' if locale == 'zh-CN' else 'motion proxy') in tip
        w.stabilization_enabled.click()
        _apply(w, app)
        assert w.test_warnings == [tr_error(LIMIT)]
        assert ('画布宽、高' if locale == 'zh-CN' else 'Neither canvas dimension') in w.test_warnings[0]
        assert _history(w) == before and _sha(src) == original
        for prefix in ('', 'Cannot inspect media: ', 'Cannot interpret source color metadata: '):
            message = prefix + 'Unsupported Apple Log display matrix.'
            translated = tr_error(message)
            if locale == 'zh-CN':
                assert '显示矩阵' in translated and 'Unsupported' not in translated
            else:
                assert translated == message
        # The legacy import remains available. A reflected quarter-turn can
        # report the same rounded angle but cannot qualify for stabilization.
        w.undo()
        assert (w.project.width, w.project.height) == (240, 320)
        reflected = tmp_path / 'reflected.mov'
        _ff('-display_rotation', 90, '-display_hflip', '-i', src, '-map', '0', '-c', 'copy',
            '-movflags', '+write_colr+use_metadata_tags', reflected)
        assert abs(_info(reflected)['streams'][0]['side_data_list'][0]['rotation']) == 90
        reflected_hash = _sha(reflected)
        monkeypatch.setattr(QFileDialog, 'getOpenFileNames', lambda *_: ([str(reflected)], ''))
        w.test_warnings.clear()
        w.import_apple_log_button.click()
        pump_until(app, lambda: not w.jobs, timeout=15)
        assert len(w.project.media) == 2 and not w.test_warnings
        w.add_media_button.click()
        current = w.selected_clip()
        media = next(m for m in w.project.media if Path(m.path) == reflected)
        assert current.media_id == media.id
        assert current.grade.input_encoding == 'apple_log_bt2020' and not current.stabilization.enabled
        proposed = deepcopy(current)
        proposed.stabilization.enabled = True
        validate_log_stabilization(w.project, proposed, media)
        w.inspector_tabs.setCurrentIndex(0)
        imported = _history(w)
        w.stabilization_enabled.click()
        _apply(w, app)
        assert w.test_warnings == [tr_error(LIMIT)]
        assert _history(w) == imported and _sha(src) == original and _sha(reflected) == reflected_hash
    finally:
        set_locale('en')
