"""No provider/key required: queries target an ephemeral loopback TLS fixture."""
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lumen.api_settings import ApiSettingsSession
from lumen import movie_plan_api as api

KEY = 'movie-plan-fixture-key'
PLAN = '{"segments":[1,2],"seconds":30,"orientation":"keep","captions":false}'
PROMPT = '{"request":"剪成30秒的短片","segments":[1,2]}'


@pytest.fixture(scope='module')
def tls_pair(tmp_path_factory):
    openssl = shutil.which('openssl')
    if not openssl and os.name == 'nt':
        candidate = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Git/usr/bin/openssl.exe'
        if candidate.is_file():
            openssl = str(candidate)
    if not openssl:
        pytest.skip('disposable TLS fixture needs OpenSSL CLI')
    root = tmp_path_factory.mktemp('movie-plan-cert')
    cert, key = root/'localhost.pem', root/'localhost-key.pem'
    subprocess.run([openssl, 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-sha256',
                    '-days', '1', '-subj', '/CN=localhost', '-addext', 'subjectAltName=DNS:localhost,IP:127.0.0.1',
                    '-keyout', str(key), '-out', str(cert)], capture_output=True, check=True, timeout=15)
    return cert, key


@pytest.fixture
def server(tls_pair, monkeypatch):
    requests, outcomes = [], []
    reached = threading.Event()
    respond = threading.Event()
    respond.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            requests.append((self.path, dict((k.lower(), v) for k, v in self.headers.items()), body))
            reached.set()
            if not respond.wait(3):
                return
            status, payload = outcomes.pop(0) if outcomes else (500, b'')
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            if status == 307:
                self.send_header('Location', f'https://localhost:{self.server.server_port}/redirect-target')
            try:
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass
    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    cert, key = tls_pair
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    http.socket = context.wrap_socket(http.socket, server_side=True)
    monkeypatch.setattr(api, '_tls_context', lambda: ssl.create_default_context(cafile=str(cert)))
    thread = threading.Thread(target=http.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
    thread.start()
    try:
        yield f'https://127.0.0.1:{http.server_port}', requests, outcomes, reached, respond
    finally:
        respond.set()
        http.shutdown()
        http.server_close()
        thread.join(timeout=2)


def session(base, protocol='auto', model='fixture-model', reasoning_effort=''):
    return ApiSettingsSession('Loopback test', base, model, KEY, protocol, reasoning_effort)


def openai_output(text=PLAN, **extras):
    return {'choices': [{'finish_reason': 'stop', 'message': {'content': text, **extras}}]}


@pytest.mark.parametrize('protocol,prefix,expected_path,header,response', [
    ('auto', '/some/prefix/v1', '/some/prefix/v1/chat/completions', ('authorization', 'Bearer ' + KEY),
     openai_output()),
    ('gemini', '', '/v1beta/models/fixture-model:generateContent', ('x-goog-api-key', KEY),
     {'candidates': [{'finishReason': 'STOP', 'content': {'parts': [{'thought': True, 'text': 'ignore'},
                                                                   {'text': PLAN}]}}]}),
], ids=['openai-proxy', 'gemini-native'])
def test_real_text_post_single_provider_request(server, protocol, prefix, expected_path, header, response):
    base, requests, outcomes, _, _ = server
    outcomes.append((200, response))
    assert api.generate_movie_plan(session(base + prefix, protocol), PROMPT) == PLAN
    assert len(requests) == 1
    path, headers, body = requests[0]
    assert path == expected_path and KEY not in path
    assert headers[header[0]] == header[1] and KEY.encode() not in body
    data = json.loads(body)
    if protocol == 'gemini':
        assert set(data) == {'contents', 'generationConfig'}
        assert data['contents'] == [{'role': 'user', 'parts': [{'text': PROMPT}]}]
        assert data['generationConfig'] == {'maxOutputTokens': 2048}
    else:
        assert data['messages'] == [{'role': 'user', 'content': PROMPT}]
        assert data['model'] == 'fixture-model' and data['max_tokens'] == 2048
        assert 'tools' not in data and not data.get('stream')


@pytest.mark.parametrize('status,code', [(307, 'redirect'), (401, 'auth'), (403, 'forbidden'),
                                         (404, 'http'), (429, 'rate_limited'), (500, 'http')])
def test_real_http_error_never_redirects_retries_or_echoes_body(server, status, code):
    base, requests, outcomes, _, _ = server
    outcomes.append((status, {'error': {'key': KEY, 'message': PROMPT}}))
    with pytest.raises(api.MoviePlanApiError) as failure:
        api.generate_movie_plan(session(base), PROMPT)
    assert failure.value.code == code and str(failure.value) == code
    assert len(requests) == 1


@pytest.mark.parametrize('payload,code', [
    (b'not json', 'bad_response'),
    (openai_output(KEY), 'bad_response'),
    (openai_output(tool_calls=[{'name': 'ignored'}]), 'bad_response'),
    (b'x' * (512 * 1024 + 1), 'too_large'),
], ids=['invalid-json', 'secret-echo', 'tool-call', 'response-limit'])
def test_reject_unsafe_response(server, payload, code):
    base, requests, outcomes, _, _ = server
    outcomes.append((200, payload))
    with pytest.raises(api.MoviePlanApiError) as failure:
        api.generate_movie_plan(session(base), PROMPT)
    assert failure.value.code == code and len(requests) == 1


def test_cancel_before_sending(server):
    base, requests, _, _, _ = server
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(api.MoviePlanApiError, match='^cancelled$'):
        api.generate_movie_plan(session(base), PROMPT, cancel=cancel)
    assert requests == []


def test_cancel_in_flight_returns_promptly(server):
    base, requests, outcomes, reached, respond = server
    respond.clear()
    outcomes.append((200, openai_output()))
    start = time.monotonic()
    with pytest.raises(api.MoviePlanApiError, match='^cancelled$'):
        api.generate_movie_plan(session(base), PROMPT, cancel=reached.is_set)
    assert len(requests) == 1 and time.monotonic() - start < 2


def test_wall_timeout_does_not_retry(server, monkeypatch):
    base, requests, outcomes, _, respond = server
    respond.clear()
    monkeypatch.setattr(api, '_TIMEOUT_SECONDS', .7)
    outcomes.append((200, openai_output()))
    with pytest.raises(api.MoviePlanApiError, match='^timeout$'):
        api.generate_movie_plan(session(base), PROMPT)
    assert len(requests) == 1


def test_invalid_configuration_and_prompt_perform_no_post(server):
    base, requests, _, _, _ = server
    cases = [(session(base.replace('https:', 'http:')), PROMPT, 'invalid_configuration'),
             (session(base, 'gemini', 'some/path'), PROMPT, 'invalid_configuration'),
             (session(base), 'a' * (48 * 1024 + 1), 'invalid_prompt'),
             (session(base), KEY, 'invalid_prompt')]
    for config, text, code in cases:
        with pytest.raises(api.MoviePlanApiError) as failure:
            api.generate_movie_plan(config, text)
        assert failure.value.code == code
    assert requests == []


def test_native_openai_plan_uses_current_token_budget_field():
    request = api._prepare(session('https://api.openai.com'), PROMPT)
    data = json.loads(request.body)
    assert data['max_completion_tokens'] == 2048 and 'max_tokens' not in data
    assert 'reasoning_effort' not in data
    assert request.path == '/v1/chat/completions' and KEY not in repr(request)


@pytest.mark.parametrize('effort,wire_effort,expected_tokens,expected_timeout', [
    ('', None, 2048, float(api._TIMEOUT_SECONDS)),
    ('medium', 'medium', 4096, 60.0),
    ('high', 'high', 8192, 120.0),
    ('xhigh', 'xhigh', 16384, 120.0),
    ('max', 'max', 16384, 120.0),
    ('ultra', 'max', 16384, 120.0),
])
def test_reasoning_effort_scales_budget_timeout_and_maps_ultra_to_max(
        effort, wire_effort, expected_tokens, expected_timeout):
    req = api._prepare(session('https://gateway.example/v1', 'openai', 'gpt-6.3-astra', effort), PROMPT)
    data = json.loads(req.body)
    assert data['max_tokens'] == expected_tokens
    assert req.timeout_seconds == expected_timeout
    if wire_effort is None:
        assert 'reasoning_effort' not in data
    else:
        assert data['reasoning_effort'] == wire_effort
    openai_req = api._prepare(session('https://api.openai.com', 'openai', 'gpt-6.3-astra', effort), PROMPT)
    openai_data = json.loads(openai_req.body)
    assert openai_data['max_completion_tokens'] == expected_tokens
    assert openai_data.get('reasoning_effort') == wire_effort



def test_default_trust_never_enables_tls_key_logging(tmp_path, monkeypatch):
    keylog = tmp_path / 'forbidden.log'
    monkeypatch.setenv('SSLKEYLOGFILE', str(keylog))
    ctx = api._tls_context()
    assert ctx.check_hostname
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.keylog_filename is None and not keylog.exists()

def test_real_visual_post_only_approved_picture(server):
    from base64 import b64decode
    base, requests, outcomes, _, _ = server
    image = bytes.fromhex('ffd8000102ffd9')
    outcomes.append((200, openai_output()))
    assert api.generate_movie_plan(session(base), PROMPT, images=(image,)) == PLAN
    assert len(requests)==1
    contents=json.loads(requests[0][2])['messages'][0]['content']
    assert contents[0]=={'type':'text','text':PROMPT}
    url=contents[1]['image_url']['url']
    assert b64decode(url.split(',',1)[1])==image and KEY.encode() not in requests[0][2]

@pytest.mark.parametrize('stage',('route','visual','speech'))
@pytest.mark.parametrize('protocol',('auto','gemini'))
def test_real_cutcat_tool_request_keeps_user_message_exact(server,stage,protocol):
    from lumen.movie_tools import MovieToolSpec
    base,requests,outcomes,_,_=server
    raw='  从平静到心碎。\n最后留一点空镜。  '
    args={} if stage=='route' else {'segments':[1],'seconds':4,'orientation':'keep','captions':False}
    name='plan_visual_edit' if stage=='route' else 'create_edit_draft'
    context='' if stage=='route' else '{"candidates":[[1,1,0,120]]}'
    spec=MovieToolSpec(stage,context)
    if protocol=='gemini':
        response={'candidates':[{'finishReason':'STOP','content':{'parts':[{'functionCall':{'name':name,'args':args}}]}}]}
    else:
        response={'choices':[{'finish_reason':'tool_calls','message':{'tool_calls':[
            {'type':'function','function':{'name':name,'arguments':json.dumps(args)}}]}}]}
    outcomes.append((200,response))
    images=(bytes.fromhex('ffd800ffd9'),) if stage=='visual' else ()
    reply=json.loads(api.generate_movie_plan(session(base,protocol),raw,images=images,tool=spec))
    assert reply==({'route':'visual'} if stage=='route' else args)
    assert len(requests)==1
    data=json.loads(requests[0][2])
    if protocol=='gemini':
        user=data['contents'][0]['parts'][0]['text']
        metadata=data.get('systemInstruction',{}).get('parts',[{}])[0].get('text','')
        tools=data['tools'][0]['functionDeclarations']
    else:
        msg=[m for m in data['messages'] if m['role']=='user']
        assert len(msg)==1
        user=msg[0]['content']
        if stage=='visual':
            user=user[0]['text']
        metadata=next((x['content'] for x in data['messages'] if x['role']=='system'),'')
        tools=[x.get('function',x) for x in data['tools']]
    assert user==raw and metadata==context
    assert name in {t['name'] for t in tools}
    assert '访谈里最尖锐' not in requests[0][2].decode('utf-8')


@pytest.mark.parametrize('message',[
    {'content':'{"route":"visual"}'},
    {'tool_calls':[{'type':'function','function':{'name':'shell','arguments':'{}'}}]},
    {'tool_calls':[{'type':'function','function':{'name':'plan_visual_edit','arguments':'{"file":"x"}'}}]},
    {'tool_calls':[{'type':'function','function':{'name':'plan_visual_edit','arguments':'{}'}}]*2},
])
def test_cutcat_tools_reject_unauthorized_or_text_responses(server,message):
    from lumen.movie_tools import MovieToolSpec
    base,requests,outcomes,_,_=server
    outcomes.append((200,{'choices':[{'finish_reason':'stop','message':message}]}))
    with pytest.raises(api.MoviePlanApiError) as err:
        api.generate_movie_plan(session(base),'原话',tool=MovieToolSpec('route'))
    assert err.value.code=='tool_response' and len(requests)==1
