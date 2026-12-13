
import json, os, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest
from PySide6.QtCore import QEvent, QObject, QSettings, QSize, Qt, Signal
from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox
from lumen import ui_quick_monitor as qm
from lumen.model import Media
from lumen.preview_color import preview_frame_image
from lumen.shortcuts import SETTINGS_KEY, default_bindings
from lumen.ui import MainWindow, IconButton
from lumen.ui_project_tabs import project_tab_host


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make_editor(app, monkeypatch, tmp_path):
    pages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args[2])))
    class Editor(MainWindow):
        palette_calls = 0
        def open_command_palette(self):
            self.palette_calls += 1
    def make(profiles=None, *, shortcut_platform="windows"):
        settings = QSettings(str(tmp_path / f"editor-{len(pages)}.ini"), QSettings.Format.IniFormat)
        if profiles is not None:
            settings.setValue(SETTINGS_KEY, json.dumps({"version": 1, "active_profile": shortcut_platform, "profiles": profiles}))
        page = Editor(workspace_settings=settings, shortcut_settings=settings, shortcut_platform=shortcut_platform,
                      ui_language="en", recovery_root=tmp_path / "recovery")
        host = project_tab_host(page)
        pages.append((page, host))
        host.resize(1440, 900)
        host.show()
        QApplication.setActiveWindow(host)
        page.timeline.setFocus()
        app.processEvents()
        return page
    yield make
    for page, host in reversed(pages):
        page.dirty = False
        host.close()
        host.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


class Snapshot:
    def __init__(self, path):
        self.identity = SimpleNamespace(start_frame=0, end_frame=30)
        self.path = path
    def close(self):
        pass


def begin(monitor, path):
    monitor.context = monitor._context()
    monitor.detached = SimpleNamespace(fps=Fraction(30), duration_frames=30)
    monitor.active = monitor.local = True
    monitor.last_frame = -1
    monitor._play(Snapshot(path))


class StubPlayer(QObject):
    MediaStatus = qm.QMediaPlayer.MediaStatus
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal()
    def setAudioOutput(self, audio): pass
    def setVideoOutput(self, widget): self.widget = widget
    def setVideoSink(self, sink): self.sink = sink
    def setSource(self, path): pass
    def play(self): pass
    def pause(self): pass
    def stop(self): pass


def frame(at, width=64, height=48, y=100):
    V = QVideoFrameFormat
    fmt = V(QSize(width, height), V.PixelFormat.Format_YUV420P)
    fmt.setColorSpace(V.ColorSpace.ColorSpace_BT709)
    fmt.setColorRange(V.ColorRange.ColorRange_Video)
    fmt.setColorTransfer(V.ColorTransfer.ColorTransfer_BT709)
    f = QVideoFrame(fmt)
    f.setStartTime(round(at * 1000000 / 30))
    assert f.map(QVideoFrame.MapMode.WriteOnly)
    for i, val in enumerate((y, 128, 128)):
        f.bits(i)[:] = bytes((val,)) * f.mappedBytes(i)
    f.unmap()
    return f


@pytest.mark.parametrize("video_widget", [False, True])
def test_pause_delivers_latest_decoded_frame_before_queued_callback(app, monkeypatch, tmp_path, make_editor, video_widget):
    w = make_editor()
    m = w.quick_monitor
    monkeypatch.setattr(qm, "QMediaPlayer", StubPlayer)
    monkeypatch.setattr(m, "_use_gpu_video_widget", lambda: video_widget)
    times = [10.]
    monkeypatch.setattr(qm, "monotonic", lambda: times[0])
    begin(m, tmp_path / "in.mp4")
    sink = m._video_widget.videoSink() if video_widget else m.sink
    sink.setVideoFrame(frame(1))
    app.sendPostedEvents(None, QEvent.Type.MetaCall)
    assert w.timeline.playhead == 1
    times[0] += .03
    sink.setVideoFrame(frame(2))
    m.toggle()
    assert m.paused and m.last_frame == w.timeline.playhead == 2
    app.sendPostedEvents(None, QEvent.Type.MetaCall)
    assert w.timeline.playhead == 2
    m.stop(keep_picture=True)
    assert not w.video.proxy_image.isNull() and w.video.proxy_frame == 2
    assert w.video._gpu_overlay is None


@pytest.mark.parametrize("keep", [False, True])
def test_stop_destroys_overlay_and_ignores_late_callbacks(app, monkeypatch, tmp_path, make_editor, keep):
    w = make_editor()
    m = w.quick_monitor
    monkeypatch.setattr(qm, "QMediaPlayer", StubPlayer)
    monkeypatch.setattr(m, "_use_gpu_video_widget", lambda: True)
    for _ in range(3):
        begin(m, tmp_path / "in.mp4")
        overlay = m._video_widget
        assert overlay.isVisible()
        overlay.videoSink().setVideoFrame(frame(1))
        app.sendPostedEvents(None, QEvent.Type.MetaCall)
        overlay.videoSink().setVideoFrame(frame(2))  # queued at shutdown
        m.stop(keep_picture=keep)
        assert not overlay.isVisible() and w.video._gpu_overlay is None
        app.sendPostedEvents(None, QEvent.Type.MetaCall)
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not w.video.findChildren(QVideoWidget)
        assert w.timeline.playhead == 1
        assert w.video.proxy_frame == (1 if keep else None)


def test_real_decoder_eof_keeps_last_picture_with_headless_sink(app, tmp_path, make_editor):
    from lumen.media import ffmpeg_binary
    src = tmp_path / "green.mp4"
    subprocess.run([ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=lime:size=320x240:rate=30:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
                    "-color_range", "tv", "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                    "-movflags", "+write_colr", str(src)], check=True)
    w = make_editor()
    m = w.quick_monitor
    # Respect the application's offscreen backend selection for real decoding.
    # The synthetic overlay test below covers handoff and queued callbacks
    # without forcing a native presentation surface into a headless platform.
    assert not m._use_gpu_video_widget()
    begin(m, src)
    assert m.sink is not None and m._video_widget is None
    deadline = time.monotonic() + 8
    while m.active and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.006)
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not m.active and not w.video.findChildren(QVideoWidget)
    assert w.video.proxy_frame == w.timeline.playhead == 29, w.preview_label.text()
    image = w.video.proxy_image
    colour = image.pixelColor(image.width() // 2, image.height() // 2)
    assert colour.green() > 230 and colour.red() < 35


def test_overlay_eof_hands_last_picture_back_to_viewer(app, tmp_path, make_editor, monkeypatch):
    w = make_editor()
    m = w.quick_monitor
    end_status = qm.QMediaPlayer.MediaStatus.EndOfMedia
    monkeypatch.setattr(qm, "QMediaPlayer", StubPlayer)
    monkeypatch.setattr(m, "_use_gpu_video_widget", lambda: True)
    begin(m, tmp_path / "synthetic.mp4")
    overlay = m._video_widget
    overlay.videoSink().setVideoFrame(frame(29))
    m.player.mediaStatusChanged.emit(end_status)
    for _ in range(3):
        app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert not m.active and not w.video.findChildren(QVideoWidget)
    assert w.video.proxy_frame == w.timeline.playhead == 29, w.preview_label.text()
    assert not w.video.proxy_image.isNull()


def qt_primary_modifier(profile):
    # QTest uses Qt's host key flags, not the names printed by the preset.
    # On macOS Qt ControlModifier means physical Command, and Meta means Ctrl.
    command = profile == "macos"
    return (Qt.KeyboardModifier.ControlModifier if command == (sys.platform == "darwin")
            else Qt.KeyboardModifier.MetaModifier)


@pytest.mark.parametrize("profile", ["windows", "macos"])
def test_split_palette_and_timeline_buttons_are_independent(app, tmp_path, make_editor, profile):
    w = make_editor(shortcut_platform=profile)
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"source is not decoded in shortcut regression")
    w.editor.add_media(Media("one", str(src), "Fixture", 10, 640, 360, True, True))
    w.refresh()
    w.bin.setCurrentRow(0)
    w.add_selected_media()
    w.seek_frame(90)
    w.select_clip(w.project.clips[0].id)
    w.timeline.setFocus()
    app.processEvents()
    assert QApplication.focusWidget() is w.timeline
    assert w.shortcuts.actions["edit.split"].isEnabled()
    assert w.can_split_selected()
    opposite = "macos" if profile == "windows" else "windows"
    QTest.keyClick(w.timeline, Qt.Key.Key_K, qt_primary_modifier(opposite))
    assert [c.duration for c in w.project.clips] == [300]
    modifier = qt_primary_modifier(profile)
    QTest.keyClick(w.timeline, Qt.Key.Key_K, modifier)
    assert [c.duration for c in w.project.clips] == [90, 210] and not w.palette_calls
    for name, count in [("Undo", 1), ("Redo", 2)]:
        button, = [b for b in w.findChildren(IconButton) if b.toolTip() == name or b.accessibleName() == name]
        assert button.isVisible() and button.parentWidget().objectName() == "timelineBar"
        button.click()
        assert len(w.project.clips) == count
    QTest.keyClick(w.timeline, Qt.Key.Key_P, modifier | Qt.KeyboardModifier.ShiftModifier)
    primary = "Cmd" if profile == "macos" else "Ctrl"
    assert w.palette_calls == 1 and f"{primary}+Shift+P" in w.palette_button.toolTip()


@pytest.mark.parametrize("occupies,old_unbound", [(True, False), (False, False), (False, True)])
def test_existing_shortcut_profile_is_not_overwritten(make_editor, occupies, old_unbound):
    profiles = {p: default_bindings(p) for p in ("windows", "macos")}
    if not old_unbound:
        for bindings in profiles.values():
            del bindings["app.command_palette"]
    else:
        profiles["windows"]["app.command_palette"] = ()
    if occupies:
        profiles["windows"]["edit.undo"] = ("Ctrl+Shift+P",)
    w = make_editor(profiles)
    assert w.shortcuts.bindings["edit.undo"] == profiles["windows"]["edit.undo"]
    assert w.shortcuts.bindings["app.command_palette"] == (() if occupies or old_unbound else ("Ctrl+Shift+P",))
    assert not w.shortcuts.load_warning


def test_large_cpu_narrow_preview_uses_same_rounding():
    f = frame(0, 1920, 1080, y=20)
    full = preview_frame_image(f)
    half = preview_frame_image(f, max_preview_width=640)
    assert (half.width(), half.height()) == (960, 540)
    assert half.pixelColor(0, 0).getRgb() == full.pixelColor(0, 0).getRgb() == (5, 5, 5, 255)



@pytest.mark.skipif(os.name != "nt", reason="Windows-native publication path")
def test_windows_export_preserves_a_destination_created_mid_render(monkeypatch, tmp_path):
    from lumen import render
    from test_quick_movie import test_render_and_decode_frame_order_and_distinct_source_audio
    original_rename = os.rename
    sentinel = b"Another export finished first."
    attempts = []
    def collide(source, destination, *args, **kwargs):
        destination = Path(destination)
        if destination == tmp_path / "draft.mp4":
            assert Path(source).parent == destination.parent and Path(source).stat().st_size > 0
            destination.write_bytes(sentinel)
            attempts.append(destination)
        return original_rename(source, destination, *args, **kwargs)
    monkeypatch.setattr(render.os, "rename", collide)
    with pytest.raises(render.RenderError, match="Output already exists"):
        test_render_and_decode_frame_order_and_distinct_source_audio(tmp_path)
    assert attempts == [tmp_path / "draft.mp4"]
    assert attempts[0].read_bytes() == sentinel
    assert not list(tmp_path.glob(".lumen-render-*"))
