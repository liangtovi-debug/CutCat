"""Full-control MCP tool suite, HTTP session lifecycle, receipts, and policy verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from lumen.media import ffmpeg_binary, ffprobe_binary
from lumen.mcp_server import (
    CutCatMCPHandler,
    LocalMCPHttpServer,
    MCP_SESSION_HEADER,
    MCP_TOOLS,
    SERVER_INFO,
)
from lumen.model import Editor, Project


def _make_sample_mp4(path: Path, *, duration: float = 1.2) -> Path:
    cmd = [
        ffmpeg_binary(),
        '-y',
        '-f', 'lavfi', '-i', f'testsrc=size=320x180:rate=24:duration={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-b:a', '128k',
        '-shortest',
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f'ffmpeg sample generation failed: {res.stderr}'
    assert path.is_file() and path.stat().st_size > 0
    return path


def _http_json(url: str, payload: dict | None = None, *, method: str = 'POST', headers: dict | None = None):
    req_headers = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        req_headers.setdefault('Content-Type', 'application/json')
    req = Request(url, data=data, headers=req_headers, method=method)
    with urlopen(req, timeout=10) as resp:
        raw = resp.read().decode('utf-8') if resp.length != 0 else ''
        parsed = json.loads(raw) if raw.strip() else None
        return resp.status, dict(resp.headers.items()), parsed


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_capabilities_manifest_and_resource():
    ed = Editor(Project())
    handler = CutCatMCPHandler(lambda: ed)

    res = handler.handle_jsonrpc({
        'jsonrpc': '2.0', 'id': 'cap-1', 'method': 'tools/call',
        'params': {'name': 'get_mcp_capabilities', 'arguments': {}},
    })
    assert res is not None and not res['result']['isError']
    manifest = res['result']['structuredContent']
    assert manifest['ok'] is True
    assert manifest['server']['version'] == SERVER_INFO['version'] == '1.1.0'
    assert manifest['session_header'] == MCP_SESSION_HEADER
    assert manifest['tool_count'] == len(MCP_TOOLS) == 34
    for expected in (
        'get_mcp_capabilities',
        'import_media',
        'list_sound_library',
        'insert_builtin_sound',
        'save_project',
        'open_project',
        'export_video',
        'list_programmable_templates',
        'apply_programmable_template',
        'apply_canvas_background',
        'apply_clip_animation',
        'apply_voice_changer',
        'auto_remove_silences',
    ):
        assert expected in manifest['tools']
    assert res['result']['_meta']['cutcatReceipt'] == {
        'requestId': 'cap-1',
        'sessionId': None,
        'tool': 'get_mcp_capabilities',
        'ok': True,
        'revision': None,
    }

    rlist = handler.handle_jsonrpc({'jsonrpc': '2.0', 'id': 'res-1', 'method': 'resources/list'})
    uris = {r['uri'] for r in rlist['result']['resources']}
    assert {'cutcat://project/state', 'cutcat://capabilities'} <= uris

    rread = handler.handle_jsonrpc({
        'jsonrpc': '2.0', 'id': 'res-2', 'method': 'resources/read',
        'params': {'uri': 'cutcat://capabilities'},
    })
    payload = json.loads(rread['result']['contents'][0]['text'])
    assert payload['tool_count'] == len(MCP_TOOLS)
    assert payload['capabilities']['video_export'] is True
    assert payload['capabilities']['media_import'] is True


def test_http_session_lifecycle_receipts_and_claude_isolation():
    ed = Editor(Project())
    handler = CutCatMCPHandler(lambda: ed)
    srv = LocalMCPHttpServer(handler, port=0)
    srv.start()
    try:
        base = f'http://127.0.0.1:{srv.port}'
        status, _hdrs, health = _http_json(f'{base}/health', method='GET')
        assert status == 200
        assert health['ok'] is True
        assert health['tools'] == len(MCP_TOOLS) == 34
        assert health['sessionHeader'] == MCP_SESSION_HEADER

        # Initialize creates session and returns Mcp-Session-Id response header
        status, hdrs, init_body = _http_json(
            f'{base}/mcp',
            {
                'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
                'params': {'clientInfo': {'name': 'Antigravity', 'version': '2.0'}},
            },
            headers={'User-Agent': 'Antigravity-MCP/2.0'},
        )
        assert status == 200
        sid = init_body['result']['sessionId']
        assert sid and hdrs.get(MCP_SESSION_HEADER) == sid

        # Session-scoped tools/call returns receipt + structuredContent
        status, hdrs, state_body = _http_json(
            f'{base}/mcp',
            {
                'jsonrpc': '2.0', 'id': 'state-1', 'method': 'tools/call',
                'params': {'name': 'get_project_state', 'arguments': {}},
            },
            headers={MCP_SESSION_HEADER: sid},
        )
        assert status == 200
        assert hdrs.get(MCP_SESSION_HEADER) == sid
        assert state_body['result']['isError'] is False
        assert state_body['result']['structuredContent']['width'] == ed.project.width
        assert state_body['result']['_meta']['cutcatReceipt']['sessionId'] == sid
        assert state_body['result']['_meta']['cutcatReceipt']['ok'] is True

        # Structured error payload on tool failure
        status, _hdrs, err_body = _http_json(
            f'{base}/mcp',
            {
                'jsonrpc': '2.0', 'id': 'bad-tool', 'method': 'tools/call',
                'params': {'name': 'nonexistent_tool', 'arguments': {}},
            },
            headers={MCP_SESSION_HEADER: sid},
        )
        assert status == 200
        assert err_body['result']['isError'] is True
        assert err_body['result']['structuredContent']['ok'] is False
        assert err_body['result']['structuredContent']['error']['code'] == 'ValueError'
        assert err_body['result']['_meta']['cutcatReceipt']['ok'] is False

        # Claude / Anthropic HTTP client is strictly blocked (HTTP 403 / -32003)
        with pytest.raises(HTTPError) as claude_http:
            _http_json(
                f'{base}/mcp',
                {'jsonrpc': '2.0', 'id': 10, 'method': 'ping'},
                headers={'User-Agent': 'Claude-Desktop/1.5', MCP_SESSION_HEADER: sid},
            )
        assert claude_http.value.code == 403
        assert json.loads(claude_http.value.read().decode('utf-8'))['error']['code'] == -32003

        # Stateless Claude initialize is rejected (-32003) WITHOUT poisoning the active legitimate session!
        status, _hdrs, claude_init = _http_json(
            f'{base}/mcp',
            {
                'jsonrpc': '2.0', 'id': 11, 'method': 'initialize',
                'params': {'clientInfo': {'name': 'claude-code', 'version': '1.0'}},
            },
        )
        assert status == 200 and claude_init['error']['code'] == -32003

        status, _hdrs, still_ok = _http_json(
            f'{base}/mcp',
            {'jsonrpc': '2.0', 'id': 12, 'method': 'ping'},
            headers={MCP_SESSION_HEADER: sid},
        )
        assert status == 200 and still_ok['result'] == {}

        # Origin CSRF and Host DNS-rebinding guards
        with pytest.raises(HTTPError) as origin_err:
            _http_json(
                f'{base}/mcp',
                {'jsonrpc': '2.0', 'id': 13, 'method': 'ping'},
                headers={'Origin': 'https://evil.example'},
            )
        assert origin_err.value.code == 403

        with pytest.raises(HTTPError) as host_err:
            _http_json(
                f'{base}/mcp',
                {'jsonrpc': '2.0', 'id': 14, 'method': 'ping'},
                headers={'Host': 'evil.example:18765'},
            )
        assert host_err.value.code == 403

        # Unknown session returns -32001
        status, _hdrs, bad_sess = _http_json(
            f'{base}/mcp',
            {'jsonrpc': '2.0', 'id': 15, 'method': 'ping'},
            headers={MCP_SESSION_HEADER: 'unknown-session-id'},
        )
        assert status == 200 and bad_sess['error']['code'] == -32001

        # DELETE /other returns 404; DELETE /mcp closes active session (204)
        with pytest.raises(HTTPError) as del_wrong_path:
            _http_json(f'{base}/other', method='DELETE', headers={MCP_SESSION_HEADER: sid})
        assert del_wrong_path.value.code == 404

        status, _hdrs, _body = _http_json(f'{base}/mcp', method='DELETE', headers={MCP_SESSION_HEADER: sid})
        assert status == 204

        # Closed session is rejected (-32001), second delete returns 404
        status, _hdrs, closed_body = _http_json(
            f'{base}/mcp',
            {'jsonrpc': '2.0', 'id': 16, 'method': 'ping'},
            headers={MCP_SESSION_HEADER: sid},
        )
        assert status == 200 and closed_body['error']['code'] == -32001

        with pytest.raises(HTTPError) as second_del:
            _http_json(f'{base}/mcp', method='DELETE', headers={MCP_SESSION_HEADER: sid})
        assert second_del.value.code == 404
    finally:
        srv.stop()


def test_import_media_sound_library_and_zero_dialog_pipeline(tmp_path: Path):
    sample = _make_sample_mp4(tmp_path / 'sample.mp4')
    ed = Editor(Project())
    handler = CutCatMCPHandler(lambda: ed)

    # Reject remote URLs and UNC network shares
    with pytest.raises(ValueError):
        handler.call_tool('import_media', {'paths': ['https://example.com/clip.mp4']})
    with pytest.raises(ValueError):
        handler.call_tool('import_media', {'paths': [r'\\server\share\clip.mp4']})

    # dry_run inspects without mutating project
    preview = handler.call_tool('import_media', {'paths': [str(sample)], 'dry_run': True})
    assert preview['ok'] is True and preview['dry_run'] is True
    assert len(preview['would_import']) == 1
    assert len(ed.project.media) == 0

    # Real import + duplicate skip
    imported = handler.call_tool('import_media', {'paths': [str(sample)]})
    assert imported['ok'] is True
    assert imported['imported_count'] == 1
    media_id = imported['imported_media'][0]['id']
    assert imported['imported_media'][0]['has_video'] is True
    assert imported['imported_media'][0]['has_audio'] is True
    assert len(ed.project.media) == 1

    dup = handler.call_tool('import_media', {'paths': [str(sample)]})
    assert dup['imported_count'] == 0 and dup['skipped_existing_count'] == 1

    # Sound library discovery & direct audio track placement
    lib = handler.call_tool('list_sound_library', {'limit': 20})
    assert lib['ok'] is True and lib['total_matching'] >= 100
    sound_id = lib['sounds'][0]['id']

    with pytest.raises(ValueError, match='not an audio track'):
        handler.call_tool('insert_builtin_sound', {'sound_id': sound_id, 'track': 0})

    placed = handler.call_tool('insert_builtin_sound', {
        'sound_id': sound_id, 'track': 2, 'start_seconds': 0.1, 'gain_db': -6.0,
    })
    assert placed['ok'] is True
    assert placed['track'] == 2
    assert placed['sound_id'] == sound_id
    audio_clip = next(c for c in ed.project.clips if c.id == placed['clip_id'])
    assert audio_clip.gain_db == pytest.approx(-6.0)
    assert any(m.id == placed['media_id'] and m.sound_provenance is not None for m in ed.project.media)


def test_save_open_project_and_real_export_video(tmp_path: Path):
    sample = _make_sample_mp4(tmp_path / 'source_clip.mp4', duration=1.0)
    ed = Editor(Project())
    handler = CutCatMCPHandler(lambda: ed)

    imp = handler.call_tool('import_media', {'paths': [str(sample)]})
    mid = imp['imported_media'][0]['id']
    handler.call_tool('set_canvas_size', {'width': 320, 'height': 180})
    handler.call_tool('add_clip', {'media_id': mid, 'track': 0})
    lib = handler.call_tool('list_sound_library', {'limit': 5})
    handler.call_tool('insert_builtin_sound', {'sound_id': lib['sounds'][0]['id'], 'track': 2, 'start_seconds': 0.0})
    handler.call_tool('apply_color_grade', {'preset': 'cinematic_teal_orange'})
    handler.call_tool('add_caption', {'text': 'MCP Full Control Test', 'start_seconds': 0.0, 'duration_seconds': 0.8})

    proj_path = tmp_path / 'out' / 'mcp_test.lumen'

    # save_project dry_run does not create file
    dry_save = handler.call_tool('save_project', {'path': str(proj_path), 'dry_run': True})
    assert dry_save['ok'] is True and dry_save['dry_run'] is True
    assert not proj_path.exists()

    # save_project writes atomically with SHA-256 receipt
    saved = handler.call_tool('save_project', {'path': str(proj_path)})
    assert saved['ok'] is True
    assert proj_path.is_file()
    assert saved['bytes'] == proj_path.stat().st_size
    assert saved['sha256'] == _sha256(proj_path)

    # Non-overwrite guard without overwrite=True
    with pytest.raises(ValueError, match='already exists'):
        handler.call_tool('save_project', {'path': str(proj_path)})

    # Explicit overwrite=True succeeds cleanly (verifies Project.save require_new/allow_verified_create contract)
    saved2 = handler.call_tool('save_project', {'path': str(proj_path), 'overwrite': True})
    assert saved2['ok'] is True and saved2['sha256'] == _sha256(proj_path)

    # Never overwrite source media file with a .lumen save (even if suffix matches)
    with pytest.raises(ValueError):
        handler.call_tool('save_project', {'path': str(sample), 'overwrite': True})

    # open_project dry_run + real reload into a fresh editor
    fresh_ed = Editor(Project())
    fresh_handler = CutCatMCPHandler(lambda: fresh_ed)
    dry_open = fresh_handler.call_tool('open_project', {'path': str(proj_path), 'dry_run': True})
    assert dry_open['ok'] is True and dry_open['dry_run'] is True
    assert dry_open['would_open']['clip_count'] == len(ed.project.clips)
    assert len(fresh_ed.project.clips) == 0

    opened = fresh_handler.call_tool('open_project', {'path': str(proj_path)})
    assert opened['ok'] is True
    assert opened['clip_count'] == len(ed.project.clips)
    assert opened['caption_count'] == 1
    assert fresh_ed.project.width == 320 and fresh_ed.project.height == 180

    # export_video dry_run + real H.264/AAC render + ffprobe verification + non-overwrite guard
    export_mp4 = tmp_path / 'render' / 'mcp_export.mp4'
    dry_exp = fresh_handler.call_tool('export_video', {
        'output_path': str(export_mp4),
        'profile': 'h264_8bit',
        'bitrate_tier': 'recommended',
        'dry_run': True,
    })
    assert dry_exp['ok'] is True and dry_exp['dry_run'] is True
    assert not export_mp4.exists()

    exported = fresh_handler.call_tool('export_video', {
        'output_path': str(export_mp4),
        'profile': 'h264_8bit',
        'bitrate_tier': 'recommended',
    })
    assert exported['ok'] is True
    assert export_mp4.is_file()
    assert exported['bytes'] == export_mp4.stat().st_size
    assert exported['sha256'] == _sha256(export_mp4)
    assert exported['frames'] > 0

    probe = subprocess.run(
        [ffprobe_binary(), '-v', 'error', '-show_streams', '-print_format', 'json', str(export_mp4)],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(probe.stdout)['streams']
    v_streams = [s for s in streams if s.get('codec_type') == 'video']
    a_streams = [s for s in streams if s.get('codec_type') == 'audio']
    assert len(v_streams) == 1 and v_streams[0]['codec_name'] == 'h264'
    assert v_streams[0]['width'] == 320 and v_streams[0]['height'] == 180
    assert len(a_streams) == 1 and a_streams[0]['codec_name'] == 'aac'

    # Export must NEVER overwrite existing files
    with pytest.raises(ValueError, match='never overwrites'):
        fresh_handler.call_tool('export_video', {'output_path': str(export_mp4)})
