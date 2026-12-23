"""End-to-end R87 tests: Local AI auto-save, MCP JSON-RPC/HTTP server,
unified Built-in CutCat Agent + AI Cut, Portrait 9:16 & Dual-Screen layouts,
unnumbered headings & top-bar alignment, and DaVinci-grade HDR/rotation compatibility.
"""
from __future__ import annotations

import http.client
import json
import subprocess
import time

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QLabel, QScrollArea
import pytest

from lumen.ai_config_store import (
    load_api_session,
    load_mcp_preferences,
    load_movie_engine,
    save_api_session,
    save_mcp_preferences,
    save_movie_engine,
)
from lumen.api_settings import validated_session
from lumen.i18n import set_locale
from lumen.local_ai import ModelRegistry, inspect_model_files
from lumen.mcp_server import MCP_TOOLS
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import Clip, Media, Project
from lumen.render import RenderEngine
from lumen.ui import MainWindow
from lumen.ui_media_bins import _expand_import_candidates, _is_os_junk_file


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


def _make_window(tmp_path, name='settings.ini', locale='zh-CN'):
    set_locale(locale)
    ws = QSettings(str(tmp_path / name), QSettings.Format.IniFormat)
    win = MainWindow(workspace_settings=ws)
    win.resize(1280, 800)
    win.show()
    QApplication.processEvents()
    return win


def _make_synthetic_clip(tmp_path, filename='sample.mp4', *, hlg=False, rotate90=False):
    path = tmp_path / filename
    cmd = [
        ffmpeg_binary(), '-y', '-v', 'error', '-nostdin',
        '-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=30:duration=1',
        '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1',
    ]
    if hlg:
        cmd += [
            '-vf', 'setparams=color_primaries=bt2020:colorspace=bt2020nc:color_trc=arib-std-b67:range=tv',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
            '-colorspace', 'bt2020nc', '-color_primaries', 'bt2020',
            '-color_trc', 'arib-std-b67', '-color_range', 'tv',
            '-movflags', '+write_colr',
        ]
    else:
        cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p']
    raw_out = tmp_path / (f'_raw_{filename}') if rotate90 else path
    cmd += ['-c:a', 'aac', '-shortest', str(raw_out)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    if rotate90:
        subprocess.run(
            [ffmpeg_binary(), '-y', '-v', 'error', '-nostdin',
             '-display_rotation', '90', '-i', str(raw_out), '-c', 'copy', str(path)],
            check=True, capture_output=True, timeout=30,
        )
        raw_out.unlink(missing_ok=True)
    return path


def test_local_ai_config_autosaves_and_restores_without_project_key_leak(qapp, tmp_path):
    cfg_dir = tmp_path / 'cfg'
    cfg_dir.mkdir()
    ws_path = cfg_dir / 'workspace.ini'
    cfg_json = cfg_dir / 'cutcat-ai-config.json'

    # Persist API session (Windows DPAPI protected), engine choice, MCP prefs & local model record.
    secret_key = 'sk-cutcat-r87-super-secret-test-key'
    sess = validated_session('DeepSeek', 'https://api.deepseek.com/v1', 'deepseek-chat', secret_key)
    save_api_session(sess, cfg_json)
    save_movie_engine('api', cfg_json)
    save_mcp_preferences(False, 18765, cfg_json)

    # Confirm API key is NOT stored in plaintext on disk.
    raw_disk = cfg_json.read_text(encoding='utf-8')
    assert secret_key not in raw_disk

    # Register a real intact local model file in local-models.json.
    runtime_file = cfg_dir / 'llama-fake.exe'
    model_file = cfg_dir / 'qwen-fake.gguf'
    runtime_file.write_bytes(b'MZ' + b'0' * 128)
    model_file.write_bytes(b'GGUF' + b'1' * 256)
    reg = ModelRegistry(cfg_dir / 'local-models.json')
    rec = inspect_model_files(
        'subtitle-assistant',
        {'runtime': str(runtime_file), 'model': str(model_file)},
        label='subtitle-assistant',
    )
    reg.register(rec)

    # Launch brand-new MainWindow pointing to the same config directory — zero reconfig needed!
    win = _make_window(cfg_dir, name='workspace.ini', locale='zh-CN')
    try:
        assert win.api_settings_session.base_url == 'https://api.deepseek.com/v1'
        assert win.api_settings_session.model == 'deepseek-chat'
        assert win.api_settings_session.api_key == secret_key
        assert win.movie_engine_choice.currentData() == 'api'
        assert 'subtitle-assistant' in win.ai_records
        assert win.ai_fields['subtitle-assistant']['model'].text() == str(model_file)

        # Project file must NEVER leak the saved API key.
        proj_path = tmp_path / 'safe.lumen'
        win.project.save(proj_path)
        assert secret_key not in proj_path.read_text(encoding='utf-8')
    finally:
        _close_win(win)

    # Roundtrip direct helpers too.
    assert load_api_session(cfg_json).api_key == secret_key
    assert load_movie_engine(cfg_json) == 'api'
    assert load_mcp_preferences(cfg_json) == (False, 18765)


def test_mcp_jsonrpc_and_live_localhost_http_server(qapp, tmp_path):
    win = _make_window(tmp_path, locale='zh-CN')
    try:
        # Seed one clip in project so MCP editing tools act on a real clip.
        media = Media('m1', str(tmp_path / 'fake.mp4'), 'Clip1.mp4', 10.0,
                      width=1920, height=1080, has_video=True, has_audio=True)
        win.editor.add_media(media)
        win.editor.add_clip('m1', 0)
        win.changed()

        # Verify JSON-RPC initialize, ping, tools/list, resources/list, resources/read.
        init_res = win.mcp_handler.handle_jsonrpc({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize'})
        assert init_res['result']['serverInfo']['name'] == 'cutcat-studio-mcp'
        tools_res = win.mcp_handler.handle_jsonrpc({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
        assert len(tools_res['result']['tools']) == len(MCP_TOOLS) == 21
        res_read = win.mcp_handler.handle_jsonrpc({
            'jsonrpc': '2.0', 'id': 3, 'method': 'resources/read',
            'params': {'uri': 'cutcat://project/state'},
        })
        state_obj = json.loads(res_read['result']['contents'][0]['text'])
        assert state_obj['clip_count'] == 1

        # Start live localhost HTTP MCP server on an ephemeral free port.
        win.mcp_http_server.port = 0
        port = win.mcp_http_server.start()
        assert port > 0 and win.mcp_http_server.running
        win._refresh_agent_and_mcp_status()

        # Verify Copy MCP JSON clipboard payload.
        win.copy_mcp_config_json()
        clip_json = json.loads(QApplication.clipboard().text())
        assert 'cutcat' in clip_json['mcpServers']
        assert str(port) in clip_json['mcpServers']['cutcat']['url']

        # Real HTTP GET /health & POST /mcp (http.client bypasses any Windows system proxy on 127.0.0.1).
        import concurrent.futures

        def _http_call(payload):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            try:
                conn.request(
                    'POST', '/mcp',
                    body=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                )
                resp = conn.getresponse()
                return json.loads(resp.read().decode('utf-8'))
            finally:
                conn.close()

        def _health():
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            try:
                conn.request('GET', '/health')
                resp = conn.getresponse()
                return json.loads(resp.read().decode('utf-8'))
            finally:
                conn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            health = pool.submit(_health).result(timeout=5)
            assert health['ok'] is True and health['tools'] == 21

            # Pump Qt events while worker thread makes QueuedConnection MCP edits!
            def _call_pumped(tool_name, arguments):
                fut = pool.submit(_http_call, {
                    'jsonrpc': '2.0', 'id': 10, 'method': 'tools/call',
                    'params': {'name': tool_name, 'arguments': arguments},
                })
                while not fut.done():
                    QApplication.processEvents()
                    time.sleep(0.005)
                return fut.result(timeout=5)

            r1 = _call_pumped('set_canvas_size', {'width': 1080, 'height': 1920})
            assert r1['result']['isError'] is False
            assert (win.project.width, win.project.height) == (1080, 1920)

            r2 = _call_pumped('apply_color_grade', {'preset': 'cinematic_teal_orange'})
            assert r2['result']['isError'] is False
            assert win.project.clips[0].grade.enabled is True
            assert win.project.clips[0].grade.contrast == pytest.approx(1.18)

            r3 = _call_pumped('apply_beauty', {'preset': 'natural_clear'})
            assert r3['result']['isError'] is False
            assert win.project.clips[0].beauty.enabled is True

            r4 = _call_pumped('add_fx_track_clip', {'kind': 'dream_glow', 'start_seconds': 0, 'duration_seconds': 3.0})
            assert r4['result']['isError'] is False
            assert len(win.project.effect_clips) == 1

            r5 = _call_pumped('add_caption', {'text': 'MCP 实时字幕', 'start_seconds': 0.5, 'duration_seconds': 2.0})
            assert r5['result']['isError'] is False
            assert any(c.text == 'MCP 实时字幕' for c in win.project.captions)

            r6 = _call_pumped('undo', {})
            assert r6['result']['isError'] is False
            assert not any(c.text == 'MCP 实时字幕' for c in win.project.captions)
    finally:
        _close_win(win)


def test_unified_builtin_cutcat_agent_and_ai_cut_share_engine(qapp, tmp_path):
    win = _make_window(tmp_path, locale='zh-CN')
    try:
        media = Media('m1', str(tmp_path / 'v1.mp4'), 'Nini.mp4', 8.0,
                      width=2160, height=3840, has_video=True, has_audio=True)
        win.editor.add_media(media)
        win.editor.add_clip('m1', 0)
        win.changed()

        # Execute a multi-step Chinese editing instruction directly in CutCat Built-in Agent!
        res = win.send_agent_chat_prompt(
            '改成9:16竖屏，应用青橙电影调色，加自然清透美颜和柔光特效轨道，开启光流补帧，添加字幕“剪辑猫Agent”'
        )
        assert res is not None and res.changed is True
        tool_names = [call.name for call in res.calls]
        assert 'set_canvas_size' in tool_names
        assert 'apply_color_grade' in tool_names
        assert 'apply_beauty' in tool_names
        assert 'add_fx_track_clip' in tool_names
        assert 'set_clip_speed' in tool_names
        assert 'add_caption' in tool_names
        assert (win.project.width, win.project.height) == (1080, 1920)
        assert win._layout_mode == 'portrait'
        assert win.project.clips[0].grade.enabled is True
        assert win.project.clips[0].beauty.enabled is True
        assert win.project.clips[0].frame_interpolation == 'optical_flow'
        assert len(win.project.effect_clips) == 1
        assert any(c.text == '剪辑猫Agent' for c in win.project.captions)
        assert '剪辑猫Agent' in win.agent_chat_log.toPlainText()
    finally:
        _close_win(win)


def test_layouts_portrait_dual_screen_unnumbered_headings_and_topbar_alignment(qapp, tmp_path):
    for locale in ('zh-CN', 'en'):
        win = _make_window(tmp_path, name=f'layout-{locale}.ini', locale=locale)
        try:
            # 1. Verify NO numbered panel headings (no "1   MEDIA", "3   TIMELINE", "4   INSPECTOR", "1 · ")!
            all_labels = [lbl.text() for lbl in win.findChildren(QLabel)]
            forbidden = ('1   MEDIA', '3   TIMELINE', '4   INSPECTOR', '1   媒体', '3   时间线', '4   检查器')
            for bad in forbidden:
                assert not any(bad in t for t in all_labels), f'Found numbered heading {bad!r} in {locale}'

            # 2. Verify top bar fits cleanly at 1000px width with aligned vertical centers.
            win.resize(1000, 720)
            QApplication.processEvents()
            assert win.top_bar_left.width() + win.top_bar_right.width() <= 1020
            bar_h = win.menuBar().height()
            assert 26 <= bar_h <= 48

            # 3. Switch through all 5 layouts cleanly: portrait, timeline_focus, color_studio, dual_screen, standard.
            win.apply_layout_mode('portrait', persist=True, auto_canvas=True)
            QApplication.processEvents()
            assert win._layout_mode == 'portrait'
            assert win._portrait_outer_split is not None
            assert (win.project.width, win.project.height) == (1080, 1920)

            win.apply_layout_mode('timeline_focus')
            QApplication.processEvents()
            assert win._portrait_outer_split is None

            win.apply_layout_mode('color_studio')
            QApplication.processEvents()
            assert win.side_tabs.currentWidget() is win.color_panel

            win.apply_layout_mode('dual_screen')
            QApplication.processEvents()
            assert win.secondary_monitor is not None and win.secondary_monitor.isVisible()
            assert not win.viewer_card.isVisible()

            # Feed a live proxy frame and confirm SecondaryMonitorWindow mirrors it!
            img = QImage(360, 640, QImage.Format.Format_RGBA8888)
            img.fill(QColor('#7c5cff'))
            win.video.set_proxy(img, 0, rendered=True)
            QApplication.processEvents()
            assert not win.secondary_monitor.canvas._image.isNull()
            assert win.secondary_monitor.canvas._image.width() == 360

            # Return to standard layout and confirm secondary monitor closes cleanly.
            win.apply_layout_mode('standard')
            QApplication.processEvents()
            assert win.secondary_monitor is None
            assert win.viewer_card.isVisible()

            # 4. Narrow 320px Local AI panel inside Left Asset Hub must have 0px horizontal overflow!
            win.open_asset_panel(win.ai_panel)
            win.left_asset_stack.setFixedWidth(320)
            QApplication.processEvents()
            ai_scroll = win.ai_panel if isinstance(win.ai_panel, QScrollArea) else win.ai_panel.findChild(QScrollArea)
            assert ai_scroll is not None
            assert ai_scroll.horizontalScrollBar().maximum() == 0, (
                f'Horizontal overflow in Local AI ({locale}): {ai_scroll.horizontalScrollBar().maximum()}px'
            )
            win.left_asset_stack.setMaximumWidth(16777215)
            win.left_asset_stack.setMinimumWidth(142)
        finally:
            _close_win(win)


@pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg required')
def test_davinci_hdr_hlg_rotated_portrait_import_appledouble_skip_and_render(tmp_path):
    # Create an HLG HDR BT.2020 video, a 90-deg rotated vertical video, and macOS AppleDouble junk files.
    folder = tmp_path / 'camera_roll'
    folder.mkdir()
    hlg_path = _make_synthetic_clip(folder, 'sony_hlg.mp4', hlg=True, rotate90=False)
    rot_path = _make_synthetic_clip(folder, 'sony_vertical.mp4', hlg=True, rotate90=True)
    junk1 = folder / '._sony_hlg.mp4'
    junk2 = folder / '.DS_Store'
    junk1.write_bytes(b'\x00\x05\x16\x07junk')
    junk2.write_bytes(b'Bud1')

    assert _is_os_junk_file(junk1) and _is_os_junk_file(junk2)
    assert not _is_os_junk_file(hlg_path)

    expanded = _expand_import_candidates([str(folder)])
    assert len(expanded) == 2
    assert str(junk1) not in expanded and str(junk2) not in expanded

    m_hlg = probe(hlg_path)
    assert m_hlg.color_transfer == 'arib-std-b67' and m_hlg.color_primaries == 'bt2020'
    assert (m_hlg.width, m_hlg.height) == (160, 90)

    m_rot = probe(rot_path)
    # 90-degree rotation flips 160x90 coded pixels into 90x160 portrait display dimensions!
    assert (m_rot.width, m_rot.height) == (90, 160)

    # Render both clips into a real 9:16 Rec.709 SDR portrait MP4 via RenderEngine!
    proj = Project(
        name='Portrait HDR Test',
        width=180,
        height=320,
        media=[m_hlg, m_rot],
        clips=[
            Clip('c1', m_hlg.id, 0, 0, 0, 15),
            Clip('c2', m_rot.id, 0, 15, 0, 15),
        ],
    )
    proj.validate()
    out_mp4 = tmp_path / 'portrait_hdr_out.mp4'
    engine = RenderEngine(timeout=45)
    try:
        rendered = engine.render(proj, out_mp4)
        assert rendered.is_file() and rendered.stat().st_size > 1000
    finally:
        engine.close()
