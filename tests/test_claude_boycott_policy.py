"""End-to-end verification of CutCat Studio's Claude / Anthropic removal and active blocking policy."""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QFrame

from lumen import ai_config_store
from lumen import movie_plan_api as transport
from lumen.api_model_list import ModelListError, parse_model_page, plan_model_list
from lumen.api_settings import (
    ApiSettingsSession, ApiSettingsValidationError, normalize_base_url, validated_session,
)
from lumen.cutcat_agent import CutCatAgent, FREEFALL_PROVIDER_PRESETS
from lumen.i18n import get_locale, set_locale
from lumen.mcp_server import CutCatMCPHandler, LocalMCPHttpServer
from lumen.model import Editor, Project
from lumen.ui_api_settings import ApiSettingsDialog
from lumen.voice_capture import VoiceCaptureError, transcribe_voice_command


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('blocked_url', [
    'https://api.anthropic.com/v1',
    'https://api.anthropic.com',
    'https://claude.ai/api/v1',
    'https://api.claude.com/v1',
    'https://gateway.example/claude',
    'https://gateway.example/v1/anthropic',
])
def test_api_settings_blocks_anthropic_hosts_and_paths(blocked_url):
    with pytest.raises(ApiSettingsValidationError) as exc:
        normalize_base_url(blocked_url)
    assert exc.value.field_name == 'base_url'
    assert exc.value.code == 'provider_blocked'


@pytest.mark.parametrize('blocked_model', [
    'claude-sonnet-4-5',
    'claude-3-5-sonnet-20241022',
    'CLAUDE-OPUS-4',
    'anthropic/claude-3.7-sonnet',
    'bedrock/anthropic.claude-v2',
])
def test_api_settings_blocks_claude_models_and_protocol(blocked_model):
    with pytest.raises(ApiSettingsValidationError) as exc:
        validated_session('OpenRouter', 'https://openrouter.ai/api/v1', blocked_model, 'sk-test')
    assert exc.value.field_name == 'model'
    assert exc.value.code == 'model_blocked'

    with pytest.raises(ApiSettingsValidationError) as exc2:
        validated_session('Provider', 'https://gateway.example/v1', 'gpt-4o-mini', 'sk-test', protocol='anthropic')
    assert exc2.value.code == 'provider_blocked'

    with pytest.raises(ApiSettingsValidationError) as exc3:
        validated_session('Anthropic Claude', 'https://gateway.example/v1', 'gpt-4o-mini', 'sk-test')
    assert exc3.value.field_name == 'provider_name'
    assert exc3.value.code == 'provider_blocked'


def test_model_discovery_blocks_anthropic_and_filters_gateway_claude_models():
    with pytest.raises(ModelListError, match='blocked'):
        plan_model_list('https://gateway.example/v1', 'sk-test', protocol='anthropic')
    with pytest.raises(ApiSettingsValidationError) as exc:
        plan_model_list('https://api.anthropic.com/v1', 'sk-test', protocol='auto')
    assert exc.value.code == 'provider_blocked'
    with pytest.raises(ModelListError, match='blocked'):
        parse_model_page(b'{"data":[]}', 'anthropic', 'https://gateway.example/v1')

    # Multi-model aggregator (e.g. OpenRouter) response must strip all Claude/Anthropic models automatically!
    payload = json.dumps({
        'data': [
            {'id': 'openai/gpt-4o-mini'},
            {'id': 'google/gemini-2.5-flash'},
            {'id': 'deepseek/deepseek-chat'},
            {'id': 'anthropic/claude-3.7-sonnet'},
            {'id': 'claude-sonnet-4-5'},
            {'id': 'anthropic/claude-opus-4'},
        ]
    }).encode('utf-8')
    ids, next_q = parse_model_page(payload, 'openai', 'https://openrouter.ai/api/v1')
    assert next_q == ''
    assert ids == {'openai/gpt-4o-mini', 'google/gemini-2.5-flash', 'deepseek/deepseek-chat'}


def test_movie_planner_agent_voice_and_legacy_config_store_enforce_block(tmp_path):
    blocked_sess = ApiSettingsSession('Legacy', 'https://api.anthropic.com/v1', 'claude-sonnet-4-5', 'sk-x', 'anthropic')
    with pytest.raises(transport.MoviePlanApiError) as exc:
        transport._prepare(blocked_sess, 'Make a 10s highlight reel')
    assert exc.value.code == 'provider_blocked'

    # OpenRouter gateway carrying a claude model is also blocked before any network call
    ro_blocked = ApiSettingsSession('OpenRouter', 'https://openrouter.ai/api/v1', 'anthropic/claude-sonnet-4', 'sk-x', 'openai')
    with pytest.raises(transport.MoviePlanApiError) as exc2:
        transport._prepare(ro_blocked, 'Make a 10s highlight reel')
    assert exc2.value.code == 'provider_blocked'

    # CutCatAgent refuses blocked sessions cleanly with zero timeline mutations
    editor = Editor(Project())
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    res = agent.run_prompt('改成竖屏', api_session=ro_blocked, prefer_api=True)
    assert res.backend == 'api-error' and not res.changed and not editor.can_undo
    assert 'blocked' in res.reply.lower() or '拦截' in res.reply

    # Legacy persisted Anthropic config on disk is discarded on startup load
    cfg_path = tmp_path / 'ai_config.json'
    ai_config_store.save_api_session(blocked_sess, path=cfg_path)
    loaded = ai_config_store.load_api_session(path=cfg_path)
    assert loaded == ApiSettingsSession()

    # Voice transcription API also rejects blocked endpoints
    wav = tmp_path / 'voice.wav'
    wav.write_bytes(b'RIFF' + b'\x00' * 256)
    with pytest.raises(VoiceCaptureError, match='blocked'):
        transcribe_voice_command(wav, api_session=blocked_sess)


def test_mcp_server_blocks_claude_clients_over_jsonrpc_and_http():
    editor = Editor(Project())
    handler = CutCatMCPHandler(lambda: editor)

    # Valid client initializes and lists tools normally
    ok_init = handler.handle_jsonrpc({
        'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
        'params': {'clientInfo': {'name': 'Antigravity', 'version': '1.0'}},
    })
    assert 'result' in ok_init and ok_init['result']['serverInfo']['name'] == 'cutcat-studio-mcp'

    # Claude Desktop / Claude Code initialize is rejected and locks the session
    bad_init = handler.handle_jsonrpc({
        'jsonrpc': '2.0', 'id': 2, 'method': 'initialize',
        'params': {'clientInfo': {'name': 'claude-desktop', 'version': '0.9'}},
    })
    assert bad_init['error']['code'] == -32003
    assert 'Blocked' in bad_init['error']['message']

    follow_up = handler.handle_jsonrpc({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/list'})
    assert follow_up['error']['code'] == -32003

    # HTTP transport also blocks Claude/Anthropic User-Agent / X-Client-Name with HTTP 403
    http_handler = CutCatMCPHandler(lambda: editor)
    srv = LocalMCPHttpServer(http_handler, port=0)
    srv.start()
    try:
        # Allowed client succeeds
        req_ok = Request(
            srv.endpoint_url,
            data=json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'ping'}).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'User-Agent': 'Cursor-MCP/1.0'},
            method='POST',
        )
        with urlopen(req_ok, timeout=5) as resp:
            assert resp.status == 200
            assert json.loads(resp.read().decode('utf-8'))['result'] == {}

        # Blocked Claude User-Agent gets HTTP 403 + JSON-RPC -32003
        req_bad = Request(
            srv.endpoint_url,
            data=json.dumps({'jsonrpc': '2.0', 'id': 2, 'method': 'ping'}).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'User-Agent': 'Claude-Desktop/1.2'},
            method='POST',
        )
        with pytest.raises(HTTPError) as err:
            urlopen(req_bad, timeout=5)
        assert err.value.code == 403
        body = json.loads(err.value.read().decode('utf-8'))
        assert body['error']['code'] == -32003
    finally:
        srv.stop()


def test_ui_presets_protocol_dropdown_and_policy_banner(app):
    assert all('anthropic' not in p['id'].lower() and 'claude' not in p['label'].lower()
               for p in FREEFALL_PROVIDER_PRESETS)
    assert any(p['id'] == 'deepseek' for p in FREEFALL_PROVIDER_PRESETS)

    prev_locale = get_locale()
    try:
        set_locale('zh-CN')
        dlg = ApiSettingsDialog()
        try:
            proto_keys = [dlg.protocol.itemData(i) for i in range(dlg.protocol.count())]
            assert 'anthropic' not in proto_keys
            assert proto_keys == ['auto', 'openai', 'gemini']
            preset_labels = [dlg.provider_preset_combo.itemText(i) for i in range(dlg.provider_preset_combo.count())]
            assert all('claude' not in lbl.lower() and 'anthropic' not in lbl.lower() for lbl in preset_labels)

            # Policy notice banner exists and renders cleanly
            card = dlg.findChild(QFrame, 'aiPolicyNoticeCard')
            assert card is not None

            # Typing api.anthropic.com immediately blocks Next & Apply with Chinese policy notice
            dlg.fields['base_url'].setText('https://api.anthropic.com/v1')
            dlg.next_step()
            assert not dlg.apply_button.isEnabled()
            assert '拦截' in dlg.status.text()

            # Typing a claude model on OpenRouter blocks Apply too
            dlg.fields['base_url'].setText('https://openrouter.ai/api/v1')
            dlg.fields['model'].setText('anthropic/claude-sonnet-4')
            assert not dlg.check_fields()
            assert '拦截' in dlg.status.text()
        finally:
            dlg.reject()
            dlg.deleteLater()
    finally:
        set_locale(prev_locale)
