"""Regression tests for R89 full codebase audit P0/P1/P2 fixes."""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess

from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication
import pytest

from lumen.color_media import source_rgb_filters
from lumen.color_source import source_color_from_stream
from lumen.color_widgets import ResolveSliderBar
from lumen.cutcat_agent import plan_with_builtin_agent
from lumen.i18n import set_locale
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Editor, Grade, Media, Project
from lumen.project_manager import ProjectLibraryStore
from lumen.render import RenderEngine
from lumen.source_viewer import SourcePreviewBackend, SourceViewerSession
from lumen.ui import MainWindow


@pytest.fixture
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _close_win(win):
    win.cancel_jobs()
    for job in list(getattr(win, 'jobs', ())):
        job.wait(3000)
    QApplication.processEvents()
    win.dirty = False
    win.closing = True
    win.close()
    QApplication.processEvents()


def test_agent_intent_safety_and_edge_cases():
    state = {'media_count': 2, 'clip_count': 2}
    # Never wipe timeline on "create a compound clip" or "make a blur effect"
    c1 = plan_with_builtin_agent('Create a compound clip', state)
    assert all(c.name != 'assemble_movie_draft' for c in c1)
    assert any(c.name == 'create_compound_clip' for c in c1)

    # Decimal opacity 0.5 must be 0.5, NOT 0.0
    c2 = plan_with_builtin_agent('Set opacity 0.5', state)
    mk = next(c for c in c2 if c.name == 'apply_mask_and_key')
    assert mk.arguments['opacity'] == pytest.approx(0.5)

    # Directionality: portrait to landscape -> landscape
    c3 = plan_with_builtin_agent('竖屏转横屏', state)
    cv = next(c for c in c3 if c.name == 'set_canvas_size')
    assert (cv.arguments['width'], cv.arguments['height']) == (1920, 1080)

    # Disable beauty must pick preset='off', not enable beauty
    c4 = plan_with_builtin_agent('disable beauty', state)
    bt = next(c for c in c4 if c.name == 'apply_beauty')
    assert bt.arguments['preset'] == 'off'

    # Case-insensitive slow motion
    c5 = plan_with_builtin_agent('Slow Motion', state)
    sp = next(c for c in c5 if c.name == 'set_clip_speed')
    assert sp.arguments['speed'] == pytest.approx(0.5)


def test_slider_spacebar_does_not_reset_value(qapp):
    slider = ResolveSliderBar(-2.0, 2.0, 0.0, step=0.1)
    slider.set_value(1.25)
    committed = []
    slider.committed.connect(committed.append)
    ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, ' ')
    slider.keyPressEvent(ev)
    assert slider.value() == pytest.approx(1.25)
    assert not committed
    assert not ev.isAccepted()


def test_closing_secondary_window_does_not_crash_on_locale_switch(qapp, tmp_path):
    set_locale('zh-CN')
    ws = QSettings(str(tmp_path / 'loc.ini'), QSettings.Format.IniFormat)
    w1 = MainWindow(workspace_settings=ws)
    w2 = MainWindow(workspace_settings=ws)
    w2.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    _close_win(w2)
    QApplication.processEvents()
    # Switching locale after w2 is closed & deleted must never raise RuntimeError!
    set_locale('en')
    QApplication.processEvents()
    set_locale('zh-CN')
    QApplication.processEvents()
    _close_win(w1)


def test_mcp_strict_clip_id_and_csrf_origin_rejection(qapp, tmp_path):
    set_locale('zh-CN')
    ws = QSettings(str(tmp_path / 'mcp-sec.ini'), QSettings.Format.IniFormat)
    win = MainWindow(workspace_settings=ws)
    try:
        win.editor.add_media(Media('m1', str(tmp_path / 'a.mp4'), 'a.mp4', 5.0, width=1280, height=720, has_video=True))
        win.editor.add_clip('m1', 0)

        # Explicit nonexistent clip_id must raise, NOT wildcard-mutate all clips
        with pytest.raises(ValueError, match='not found'):
            win.mcp_handler.call_tool('apply_color_grade', {'clip_id': 'nonexistent-id', 'preset': 'kodak_2383'})
        assert win.project.clips[0].grade == Grade()

        # Cross-origin browser request must be rejected with HTTP 403!
        win.mcp_http_server.port = 0
        port = win.mcp_http_server.start()
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request(
                'POST', '/mcp',
                body=json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'ping'}),
                headers={'Content-Type': 'application/json', 'Origin': 'https://evil.example'},
            )
            resp = conn.getresponse()
            assert resp.status == 403
        finally:
            conn.close()
    finally:
        _close_win(win)


def test_project_library_windows_reserved_name_and_rename_preserves_recent(tmp_path):
    store = ProjectLibraryStore(tmp_path / 'cfg')
    entry = store.create_project('CON', width=1920, height=1080)
    assert Path(entry.path).stem.lower() != 'con'
    assert Path(entry.path).is_file()
    renamed = store.rename_project(entry.path, 'SafeProject')
    assert renamed.last_opened_at > 0


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_hdr_zscale_enums_compound_preview_saveload_and_rotated_source_viewer(tmp_path):
    # 1. Verify valid zscale enums for BT.470BG, BT.470M, SMPTE 240M, and untagged HLG/PQ on real FFmpeg!
    for meta in (
        {'color_transfer': 'arib-std-b67', 'color_primaries': 'unknown', 'color_space': 'unknown'},
        {'color_transfer': 'smpte2084', 'color_primaries': 'bt2020', 'color_space': 'bt2020nc'},
        {'color_transfer': 'bt470bg', 'color_primaries': 'bt470bg', 'color_space': 'bt470bg'},
        {'color_transfer': 'gamma22', 'color_primaries': 'bt470m', 'color_space': 'smpte170m'},
        {'color_transfer': 'smpte240m', 'color_primaries': 'smpte240m', 'color_space': 'smpte240m'},
    ):
        sc = source_color_from_stream({'pix_fmt': 'yuv420p', 'color_range': 'tv', **meta})
        vf = ','.join(source_rgb_filters('unused', 10, RuntimeError, sc))
        res = subprocess.run(
            [ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=24:duration=0.1',
             '-vf', vf, '-f', 'null', '-'],
            capture_output=True, timeout=15,
        )
        assert res.returncode == 0, f'{meta} failed: {res.stderr.decode(errors="replace")}'

    # 2. Compound clip: Save/Load preserves compound:// URI, preview() works, shortening clamps outer clip!
    clip_path = tmp_path / 'src.mp4'
    subprocess.run(
        [ffmpeg_binary(), '-y', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=128x72:rate=30:duration=1',
         '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
         '-c:a', 'aac', '-shortest', str(clip_path)],
        check=True, capture_output=True, timeout=30,
    )
    m = probe(clip_path)
    ed = Editor(Project(width=128, height=72, media=[m], clips=[Clip('c1', m.id, 0, 0, 0, 20)]))
    outer = ed.create_compound_clip(['c1'], name='Nested1')
    saved_path = tmp_path / 'compound_test.lumen'
    ed.project.save(saved_path)
    reloaded = Project.load(saved_path)
    comp_media = next(item for item in reloaded.media if item.compound_id)
    assert comp_media.path.startswith('compound://')
    assert not reloaded.missing_media()

    # Shorten compound sub-project and ensure outer clip clamps cleanly without validate() error!
    ed2 = Editor(reloaded)
    sub = Project.from_dict(ed2.project.compounds[0].sub_project)
    sub.clips[0].duration = 8
    ed2.update_compound_project(comp_media.compound_id, sub)
    assert ed2.project.clips[0].duration == 8

    # Preview a project containing a Compound Clip!
    engine = RenderEngine(timeout=30)
    try:
        prev = engine.preview(ed2.project)
        assert prev.is_file() and prev.stat().st_size > 500
    finally:
        engine.close()

    # 3. 90-degree rotated vertical clip opens cleanly in Source Viewer!
    rot_path = tmp_path / 'rot90.mp4'
    subprocess.run(
        [ffmpeg_binary(), '-y', '-v', 'error', '-display_rotation', '90', '-i', str(clip_path), '-c', 'copy', str(rot_path)],
        check=True, capture_output=True, timeout=20,
    )
    m_rot = probe(rot_path)
    assert (m_rot.width, m_rot.height) == (72, 128)
    sv_proj = Project(width=72, height=128, media=[m_rot])
    backend = SourcePreviewBackend(timeout=20)
    try:
        frame = backend.inspect_frame(SourceViewerSession(sv_proj, m_rot.id))
        assert frame.width > 0 and frame.height > 0
    finally:
        backend.close()
