"""Offline GUI, synthetic loopback provider and API execution guards."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
import numpy as np
import pytest
from lumen.api_settings import ApiSettingsValidationError, validated_session
from lumen import cutcat_agent as agent_module
from lumen.cutcat_agent import CutCatAgent, PlannedToolCall
from lumen.mcp_server import CutCatMCPHandler
from lumen.model import Editor, Project
from test_movie_plan_api import tls_pair, server, session, KEY, openai_output
from test_ui import app, window, pump_until


def _fixture():
    return validated_session('Fixture', 'https://gateway.example/v1', 'fixture-model', 'fixture-key')


@pytest.mark.parametrize('failure', ['timeout', 'empty', 'network'])
def test_rejected_api_never_falls_back_to_local_edits(monkeypatch, failure):
    editor = Editor(Project())
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    calls = []
    def planner(prompt, state, session, **kwargs):
        calls.append(prompt)
        if failure == 'empty':
            return []
        raise (TimeoutError if failure == 'timeout' else RuntimeError)('fixture-key SECRET')
    monkeypatch.setattr(agent_module, '_plan_with_openai_api', planner)
    before = editor.project.to_dict()
    result = agent.run_prompt('改成竖屏', api_session=_fixture(), prefer_api=True)
    assert calls == ['改成竖屏'] and result.backend == 'api-error'
    assert result.reply and 'SECRET' not in result.reply and 'fixture-key' not in result.reply
    assert not result.changed and not editor.can_undo and editor.project.to_dict() == before


@pytest.mark.parametrize('protocol,base_suffix,path,header', [
    ('openai', '/gateway', '/gateway/chat/completions', 'authorization'),
    ('gemini', '/v1beta', '/v1beta/models/fixture-model:generateContent', 'x-goog-api-key'),
    ('gemini', '/v1beta/openai', '/v1beta/openai/chat/completions', 'authorization'),
])
def test_agent_uses_selected_protocol_and_redacts_project_name(server, protocol, base_suffix, path, header):
    base, requests, outcomes, _, _ = server
    args = {'width': 1080, 'height': 1920}
    if header == 'x-goog-api-key':
        reply = {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [
            {'functionCall': {'name': 'set_canvas_size', 'args': args}}]}}]}
    else:
        reply = openai_output(None, tool_calls=[{'function': {'name': 'set_canvas_size', 'arguments': json.dumps(args)}}])
    outcomes.append((200, reply))
    editor = Editor(Project(name='PRIVATE_PROJECT'))
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    res = agent.run_prompt('portrait', api_session=session(base + base_suffix, protocol), prefer_api=True)
    assert res.changed and editor.project.height == 1920
    (target, headers, body), = requests
    assert target == path and KEY in headers[header] and KEY.encode() not in body
    assert b'PRIVATE_PROJECT' not in body and b'image/jpeg' not in body


@pytest.mark.parametrize('response', [
    openai_output('The timeline has no clips.'),
    openai_output(KEY),
    openai_output(None, tool_calls=[
        {'function': {'name': 'set_canvas_size', 'arguments': '{"width":1080,"height":1920}'}},
        {'function': {'name': 'undo', 'arguments': 'invalid'}}]),
])
def test_text_response_or_malformed_tool_cannot_mutate(server, response):
    base, requests, outcomes, _, _ = server
    outcomes.append((200, response))
    editor = Editor(Project())
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    res = agent.run_prompt('改成竖屏', api_session=session(base), prefer_api=True)
    assert len(requests) == 1 and not res.changed and not editor.can_undo and KEY not in res.reply
    if response['choices'][0]['message']['content'] == 'The timeline has no clips.':
        assert res.reply == 'The timeline has no clips.'
    else:
        assert res.backend == 'api-error'


@pytest.mark.parametrize('addr', ['127.0.0.1:11434', '[::1]:1234'])
def test_loopback_only_http_without_credentials(addr):
    local = 'http://' + addr + '/v1'
    config = validated_session('Local', local, 'model')
    request = agent_module.transport._prepare(config, 'Hello')
    assert request.local_http and request.path == '/v1/chat/completions'
    with pytest.raises(ApiSettingsValidationError):
        validated_session('Local', local, 'model', KEY)
    for wrong in ['127.0.0.1', '127.0.0.1.example:81', '192.168.0.10:1234', 'localhost:11434', '[::ffff:127.0.0.1]:11434']:
        with pytest.raises(ApiSettingsValidationError):
            validated_session('Local', 'http://' + wrong, 'model')


def test_button_local_and_api_are_separate_and_attachment_is_opt_in(window, app, monkeypatch):
    w = window
    w.api_settings_session = _fixture()
    entered, release = threading.Event(), threading.Event()
    received = []
    owner = threading.get_ident()
    def planner(prompt, state, session, **kwargs):
        received.append((threading.get_ident(), kwargs['frame_data_url']))
        entered.set()
        release.wait(3)
        return [PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1920})]
    monkeypatch.setattr(agent_module, '_plan_with_openai_api', planner)
    monkeypatch.setattr(w, '_capture_current_agent_frame_rgb', lambda: None)
    assert w.agent_engine_choice.currentData() == 'local' and w.agent_vision_toggle.isChecked()
    w.agent_prompt_input.setText('改成横屏')
    w.agent_send_button.click()
    assert w.project.width == 1920 and not received
    w.agent_engine_choice.setCurrentIndex(w.agent_engine_choice.findData('api'))
    assert not w.agent_attach_frame.isChecked() and not w.agent_voice_upload.isChecked()
    monkeypatch.setattr(w, '_capture_current_agent_frame_rgb', lambda: np.ones((96, 96, 3), dtype=np.uint8))
    w.agent_prompt_input.setText('改成竖屏')
    w.agent_send_button.click()
    try:
        assert entered.wait(2) and w.jobs and w.project.width == 1920
        assert received[0][0] != owner and received[0][1] is None
    finally:
        release.set()
    pump_until(app, lambda: not w.jobs)
    assert w.project.height == 1920
    w.agent_attach_frame.setChecked(True)
    w.agent_prompt_input.setText('改成竖屏')
    w.agent_prompt_input.returnPressed.emit()
    pump_until(app, lambda: not w.jobs)
    assert received[-1][1].startswith('data:image/jpeg;base64,')
    w.agent_engine_choice.setCurrentIndex(0)
    assert not w.agent_attach_frame.isChecked()


@pytest.mark.parametrize('action', ['cancel', 'selection', 'provider', 'edit'])
def test_stale_or_canceled_agent_cannot_apply(window, app, monkeypatch, action):
    w = window
    w.api_settings_session = _fixture()
    w.agent_engine_choice.setCurrentIndex(w.agent_engine_choice.findData('api'))
    go = threading.Event()
    def planner(*a, **kw):
        go.wait(3)
        return [PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1920})]
    monkeypatch.setattr(agent_module, '_plan_with_openai_api', planner)
    w.send_agent_chat_prompt('edit')
    if action == 'cancel':
        w.cancel_jobs()
    if action == 'selection':
        w.selection_generation += 1
    if action == 'provider':
        w.api_settings_session = _fixture()
    if action == 'edit':
        w.editor.set_canvas_size(640, 480)
    before = w.project.to_dict()
    go.set()
    pump_until(app, lambda: not w.jobs)
    assert w.project.to_dict() == before


def test_voice_command_uses_real_job_and_does_not_upload_by_default(window, app, tmp_path, monkeypatch):
    w = window
    w.api_settings_session = _fixture()
    w._voice_start_context = w._agent_context()
    path = tmp_path / 'test.wav'
    path.write_bytes(b'fixture')
    sessions = []
    def transcript(path, *, api_session):
        sessions.append(api_session)
        return '改成竖屏', 'local-whisper'
    w._voice_recorder = SimpleNamespace(is_recording=lambda: True, stop_to_wav=lambda: path)
    monkeypatch.setattr('lumen.voice_capture.transcribe_voice_command', transcript)
    w._finish_agent_voice_recording()
    pump_until(app, lambda: not w.jobs)
    assert w.project.height == 1920 and not path.exists() and sessions == [None]


def test_local_http_api_requires_no_secret_and_refuses_redirects():
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            seen.append((self.path, self.headers.get('Authorization')))
            self.send_response(307)
            self.send_header('Location', '/do-not-follow')
            self.end_headers()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        svc = threading.Thread(target=http.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
        svc.start()
        try:
            conf = validated_session('Local', f'http://127.0.0.1:{http.server_port}/v1', 'fixture')
            editor = Editor(Project())
            result = CutCatAgent(CutCatMCPHandler(lambda: editor)).run_prompt(
                '改成竖屏', api_session=conf, prefer_api=True)
            assert result.backend == 'api-error' and not editor.can_undo
            assert seen == [('/v1/chat/completions', None)]
        finally:
            http.shutdown()
            svc.join(timeout=2)


def test_agent_sends_ultra_mapped_to_max_and_executes_parallel_edits_atomically(server):
    base, requests, outcomes, _, _ = server
    reply = openai_output(None, tool_calls=[
        {'type': 'function', 'function': {'name': 'set_canvas_size', 'arguments': json.dumps({'width': 1080, 'height': 1920})}},
        {'type': 'function', 'function': {'name': 'add_caption', 'arguments': json.dumps({'text': 'Ultra 测试字幕', 'start_seconds': 0.0, 'duration_seconds': 2.0})}},
    ])
    outcomes.append((200, reply))
    editor = Editor(Project())
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    ultra_session = session(base + '/v1', 'openai', 'gpt-6.3-astra', 'ultra')
    res = agent.run_prompt('改成竖屏并加字幕', api_session=ultra_session, prefer_api=True)
    assert res.changed and res.backend == 'api:gpt-6.3-astra'
    assert editor.project.width == 1080 and editor.project.height == 1920
    assert len(editor.project.captions) == 1 and editor.project.captions[0].text == 'Ultra 测试字幕'
    # Both edits committed in a single undo step.
    assert editor.can_undo
    editor.undo()
    assert editor.project.width == 1280 and editor.project.height == 720 and not editor.project.captions
    (_, _, body), = requests
    wire = json.loads(body)
    assert wire['model'] == 'gpt-6.3-astra'
    assert wire['reasoning_effort'] == 'max'
    assert wire['max_tokens'] == 16384
