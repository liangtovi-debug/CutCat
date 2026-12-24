"""Real Qt beauty gestures and decoded RGB888 monitor pixels on synthetic 10-bit sources."""
from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.beauty import BEAUTY_FIELDS, WINK_BEAUTY_PRESETS, BeautySettings, apply_beauty_rgb
from lumen.color import normalize_input
from lumen.face_detect import DetectedFace
from lumen.i18n import tr
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Grade, Project
from lumen.source_playback import (
    capture_crisp_still_frame, capture_scrub_frame, clear_realtime_caches,
)
from lumen.ui import MainWindow


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
LOG, SDR = 'apple_log_bt2020', 'rec709'
WIDTH, HEIGHT = 320, 180
FACES = tuple(
    DetectedFace(i, x - 48, 32, 96, 112, (x - 21, 71), (x + 21, 71),
                 (x, 90), (x - 14, 113), (x + 14, 113), .99)
    for i, x in enumerate((80, 240))
)


@pytest.fixture
def fixed_faces(monkeypatch):
    # Only the landmarks are injected. FFmpeg, beauty, monitor and Qt run normally.
    faces = list(FACES)
    monkeypatch.setattr('lumen.beauty.detect_faces_rgb_u8', lambda *a, **kw: tuple(faces))
    monkeypatch.setattr('lumen.ui_beauty.detect_faces_rgb_u8', lambda *a, **kw: tuple(faces))
    clear_realtime_caches()
    yield faces
    clear_realtime_caches()


def _face_patch(face):
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    return ((xx - face.cx) / (face.w / 2)) ** 2 + ((yy - face.cy) / (face.h / 2)) ** 2 <= 1


def _scene(root, encoding):
    """Two textured skin patches on a neutral field. Index 1 is the only target."""
    skin = _face_patch(FACES[0]) | _face_patch(FACES[1])
    rng = np.random.default_rng(45)
    y = np.where(skin, 500 + rng.integers(-25, 26, skin.shape), 358)
    cb = np.where(skin, 490 if encoding == LOG else 438, 512)
    cr = np.where(skin, 530 if encoding == LOG else 608, 512)
    raw = np.stack((y, cb, cr)).astype('<u2').tobytes()
    tags = (['-colorspace', 'bt2020nc', '-color_primaries', 'bt2020'] if encoding == LOG
            else ['-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709'])
    path = root / (encoding + '.mkv')
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt',
                    'yuv444p10le', '-s', f'{WIDTH}x{HEIGHT}', '-r', '24', *tags,
                    '-color_range', 'tv', '-i', 'pipe:0',
                    '-c:v', 'ffv1', '-level', '3', '-threads', '1', *tags, '-color_range',
                    'tv', str(path)], input=raw * 3, check=True, timeout=15)
    media = probe(path, input_encoding=encoding)
    clip = Clip('pair', media.id, 0, 0, 0, 3, grade=Grade(input_encoding=encoding),
                beauty=BeautySettings(target_face_index=1))
    project = Project(width=WIDTH, height=HEIGHT, fps_num=24, media=[media], clips=[clip])
    return project, (y, cb, cr)


def _check_local_change(before, after, target=1):
    # Every pixel of the other face and the entire neutral field must survive.
    protected = ~_face_patch(FACES[target])
    np.testing.assert_array_equal(after[protected], before[protected])
    delta = np.abs(after.astype(np.int16) - before)
    assert delta[~protected].mean() > .5


@pytest.mark.parametrize('capture', [capture_scrub_frame, capture_crisp_still_frame])
def test_log_monitor_normalizes_before_beauty_and_in_bypass(tmp_path, fixed_faces, capture):
    p, (y, cb, cr) = _scene(tmp_path, LOG)
    # Decode the authored limited-range BT.2020 NCL samples independently.
    y, cb, cr = (y - 64) / 876, (cb - 512) / 896, (cr - 512) / 896
    red, blue = y + 2 * (1 - .2627) * cr, y + 2 * (1 - .0593) * cb
    green = (y - .2627 * red - .0593 * blue) / .678
    normalized = normalize_input(np.stack((red, green, blue), axis=-1), LOG)
    expected = np.rint(255 * normalized).astype(np.int16)

    def frame(**kwargs):
        w, h, rgb = capture(p, 0, **kwargs)
        assert (w, h) == (WIDTH, HEIGHT)
        return np.frombuffer(rgb, np.uint8).reshape(h, w, 3)

    before = frame()
    np.testing.assert_allclose(before, expected, atol=1, rtol=0)
    recipe = BeautySettings(enabled=True, smooth=.4, even_tone=.32, target_face_index=1)
    override = frame(beauty_override=recipe, beauty_clip_id='pair')
    _check_local_change(before, override)
    styled = apply_beauty_rgb(normalized, recipe, faces=FACES)
    np.testing.assert_allclose(override, np.rint(255 * styled), atol=1, rtol=0)
    np.testing.assert_array_equal(frame(), before)
    p.clips[0].beauty = recipe
    np.testing.assert_array_equal(frame(), override)
    recipe.master_strength = 0
    np.testing.assert_array_equal(frame(), before)
    recipe.master_strength = 1
    fixed_faces.pop()  # A disappearing target must not transfer edits to the other face.
    np.testing.assert_array_equal(frame(), before)
    fixed_faces.append(FACES[1])
    p.clips[0].grade.exposure = .4
    assert frame()[0, 0, 0] > before[0, 0, 0] + 5
    np.testing.assert_array_equal(frame(bypass_adjustments=True), before)


def _monitor(window):
    image = window.video.proxy_image.convertToFormat(QImage.Format.Format_RGB888)
    assert (image.width(), image.height()) == (WIDTH, HEIGHT)
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(HEIGHT, image.bytesPerLine())
    return pixels[:, :WIDTH * 3].reshape(HEIGHT, WIDTH, 3).copy()


@contextmanager
def _editor(tmp_path, encoding):
    app = QApplication.instance() or QApplication([])
    project, _ = _scene(tmp_path, encoding)
    settings = QSettings(str(tmp_path / 'workspace.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(initial_project=project, workspace_settings=settings,
                   recovery_root=tmp_path / 'recovery', sound_library_root=tmp_path / 'sounds')
    try:
        w.show()
        w.select_clip('pair')
        w.side_tabs.setCurrentWidget(w.beauty_panel)
        app.processEvents()
        yield w
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


@pytest.mark.parametrize('encoding', [SDR, LOG])
@pytest.mark.parametrize('control', ['even_tone', 'smooth'])
def test_beauty_mouse_drag_undo_and_reopen(tmp_path, fixed_faces, encoding, control):
    with _editor(tmp_path, encoding) as w:
        slider = w.beauty_sliders[control]
        w.beauty_panel.ensureWidgetVisible(slider)
        QApplication.processEvents()
        assert slider.isVisible() and slider.isEnabled()
        capture_scrub_frame(w.project, 0)
        assert w.quick_monitor.refresh_live_frame(0)
        original = _monitor(w)
        previous = deepcopy(w.project)

        def point(value):
            return QPoint(round(slider._pos_for(value)), slider.height() // 2)

        # Cross the application's 35 ms live refresh limit between actual mouse events.
        left = Qt.MouseButton.LeftButton
        QTest.mousePress(slider, left, pos=point(.12))
        first_preview = _monitor(w)
        assert slider.value() == .12 and w.project == previous
        QTest.qWait(45)
        QTest.mouseMove(slider, point(.4))
        assert slider.value() == .4
        assert w.project == previous and not w.editor.can_undo
        staged = _monitor(w)
        assert not np.array_equal(first_preview, staged)
        _check_local_change(original, staged)
        QTest.mouseRelease(slider, left, pos=point(.4))
        committed = deepcopy(previous)
        committed.clips[0].beauty.enabled = True
        setattr(committed.clips[0].beauty, control, .4)
        assert w.project == committed and w.editor.can_undo
        np.testing.assert_array_equal(_monitor(w), staged)

        QTest.mousePress(w.beauty_compare_button, left)
        np.testing.assert_array_equal(_monitor(w), original)
        QTest.mouseRelease(w.beauty_compare_button, left)
        np.testing.assert_array_equal(_monitor(w), staged)
        w.undo()
        assert w.project == previous and not w.editor.can_undo
        np.testing.assert_array_equal(_monitor(w), original)
        w.redo()
        assert w.project == committed and not w.editor.can_redo
        np.testing.assert_array_equal(_monitor(w), staged)

        path = tmp_path / 'retouched.lumen'
        w.project_path = path
        assert w.save_project()
        assert w.open_project_path(path)
        assert w.project == committed and not w.editor.can_undo
        w.select_clip('pair')
        assert slider.value() == .4
        capture_scrub_frame(w.project, 0)
        assert w.quick_monitor.refresh_live_frame(0)
        np.testing.assert_array_equal(_monitor(w), staged)

        # Switch to the left person through the real avatar strip (All, left, right).
        w.beauty_advanced_drawer.set_expanded(True)
        w.refresh_beauty_face_overlay(force=True)
        QApplication.processEvents()
        assert len(w._beauty_face_buttons) == 3
        other = w._beauty_face_buttons[1]
        w.beauty_panel.ensureWidgetVisible(other)
        assert other.isVisible() and other.isEnabled()
        QTest.mouseClick(other, left)
        assert w.selected_clip().beauty.target_face_index == 0
        _check_local_change(original, _monitor(w), target=0)
        w.undo()
        assert w.project == committed and not w.editor.can_undo
        np.testing.assert_array_equal(_monitor(w), staged)

        w.editor.set_track_edit_lock(0, True)
        w.refresh_beauty_controls()
        assert all(not s.isEnabled() for s in w.beauty_sliders.values())
        QTest.mouseClick(slider, left, pos=point(.8))
        assert w.selected_clip().beauty == committed.clips[0].beauty


def test_all_35_beauty_sliders_edit_independently_and_persist(tmp_path, fixed_faces):
    with _editor(tmp_path, SDR) as w:
        assert len(w.beauty_sliders) == 35 and set(w.beauty_sliders) == set(BEAUTY_FIELDS)
        expected = BeautySettings(enabled=True, target_face_index=1)
        for button in w.beauty_sub_buttons.values():
            button.click()
            QApplication.processEvents()
            for index, name in enumerate(BEAUTY_FIELDS, start=1):
                slider = w.beauty_sliders[name]
                if not slider.isVisible():
                    continue
                w.beauty_panel.ensureWidgetVisible(slider)
                value = index / 50
                point = QPoint(round(slider._pos_for(value)), slider.height() // 2)
                QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=point)
                setattr(expected, name, value)
                assert w.selected_clip().beauty == expected, name
        assert all(getattr(expected, name) for name in BEAUTY_FIELDS)
        path = tmp_path / 'all-controls.lumen'
        w.project_path = path
        assert w.save_project() and w.open_project_path(path)
        w.select_clip('pair')
        assert w.selected_clip().beauty == expected
        for name, slider in w.beauty_sliders.items():
            assert slider.value() == getattr(expected, name), name


def test_natural_preset_and_zero_master_keep_normalized_log(tmp_path, fixed_faces):
    with _editor(tmp_path, LOG) as w:
        capture_scrub_frame(w.project, 0)
        assert w.quick_monitor.refresh_live_frame(0)
        original = _monitor(w)
        gallery = w.beauty_preset_gallery
        item = next(gallery.item(i) for i in range(gallery.count())
                    if gallery.item(i).data(Qt.ItemDataRole.UserRole) == 'natural_clear')
        gallery.scrollToItem(item)
        w.beauty_panel.ensureWidgetVisible(gallery)
        QApplication.processEvents()
        left = Qt.MouseButton.LeftButton
        QTest.mouseClick(gallery.viewport(), left, pos=gallery.visualItemRect(item).center())
        expected = BeautySettings(target_face_index=1, **WINK_BEAUTY_PRESETS['natural_clear'])
        assert w.selected_clip().beauty == expected
        styled = _monitor(w)
        master = w.beauty_master_slider
        QTest.mouseClick(master, left, pos=QPoint(1, master.height() // 2))
        assert w.selected_clip().beauty.master_strength == 0
        np.testing.assert_array_equal(_monitor(w), original)
        w.undo()
        assert w.selected_clip().beauty == expected
        np.testing.assert_array_equal(_monitor(w), styled)
        _check_local_change(original, styled)


def _settle_monitor(monitor):
    deadline = monotonic() + 5
    while (monitor.timer.isActive() or monitor.work is not None
           or monitor.pending is not None or monitor.pending_crisp is not None):
        assert monotonic() < deadline, 'Quick monitor did not settle'
        QTest.qWait(5)


@pytest.mark.parametrize('change', ['missing', 'replaced'])
def test_log_drag_failed_current_frame_clears_stale_picture(tmp_path, fixed_faces, change):
    with _editor(tmp_path, LOG) as w:
        monitor = w.quick_monitor
        capture_scrub_frame(w.project, 0)
        assert monitor.refresh_live_frame(0)
        _settle_monitor(monitor)
        assert not w.video.proxy_image.isNull()
        source = Path(w.project.media[0].path)
        if change == 'replaced':
            other, _ = _scene(tmp_path, SDR)
            Path(other.media[0].path).replace(source)
        else:
            offline = source.rename(tmp_path / 'offline.mkv')

        slider = w.beauty_sliders['even_tone']
        w.beauty_panel.ensureWidgetVisible(slider)
        point = QPoint(round(slider._pos_for(.4)), slider.height() // 2)
        QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=point)
        try:
            _settle_monitor(monitor)
            assert w.video.proxy_frame is None and w.video.proxy_image.isNull()
            label = w.preview_label.text()
            assert source.name not in label and str(tmp_path) not in label
            assert label == tr('Frame unavailable · {error}', error=tr('Apple Log 1 / BT.2020 (experimental)'))
            if change == 'missing':
                offline.rename(source)
                monitor.seek(0, moved=True, prefer_scrub=True)
                _settle_monitor(monitor)
                assert w.video.proxy_frame == 0 and not w.video.proxy_image.isNull()
                assert w.preview_label.text() != label
        finally:
            QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=point)


@pytest.mark.parametrize('replacement', ['picture', 'request', 'playhead', 'cancel'])
def test_log_late_failure_cannot_clear_new_preview(tmp_path, fixed_faces, replacement):
    with _editor(tmp_path, LOG) as w:
        monitor = w.quick_monitor
        capture_scrub_frame(w.project, 0)
        assert monitor.refresh_live_frame(0)
        _settle_monitor(monitor)
        Path(w.project.media[0].path).rename(tmp_path / 'offline.mkv')
        monitor.request_crisp_still(0, delay=0)
        monitor._tick_once()
        assert monitor.work.kind == 'crisp_still'
        # Hold UI delivery of a real failed decode until the request is superseded.
        assert monitor.work.future.exception(timeout=5) is not None
        if replacement == 'picture':
            other, _ = _scene(tmp_path, SDR)
            width, height, data = capture_scrub_frame(other, 0)
            image = QImage(data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
            w.video.set_proxy(image, 0)
        elif replacement == 'request':
            monitor.request_crisp_still(0, delay=.5)
        elif replacement == 'playhead':
            w.timeline.playhead = 1
        else:
            monitor.stop(keep_picture=True)
        picture, label = _monitor(w), w.preview_label.text()
        monitor._tick_once()
        np.testing.assert_array_equal(_monitor(w), picture)
        assert w.preview_label.text() == label
