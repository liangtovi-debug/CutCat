"""Real loopback exchanges using a tiny synthetic image service, never a user server."""
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import socket
import threading
import time

from PIL import Image
import pytest

from lumen.movie_tools import MovieToolSpec


def _read_chart(payload):
    # Read the pixels. No production helper, expected answer or random seed.
    (message,) = payload['messages']
    instruction, picture = message['content']
    assert message['role'] == 'user' and instruction['type'] == 'text'
    prefix, data = picture['image_url']['url'].split(',', 1)
    assert prefix == 'data:image/jpeg;base64'
    rgb = Image.open(BytesIO(base64.b64decode(data, validate=True))).convert('RGB')
    colors = {(1,0,0):'red', (0,1,0):'green', (0,0,1):'blue',
              (1,1,0):'yellow', (0,1,1):'cyan', (1,0,1):'magenta'}
    names = []
    for y in range(3):
        for x in range(3):
            sample = rgb.getpixel(((2*x+1)*rgb.width//6, (2*y+1)*rgb.height//6))
            names.append(colors[tuple(int(n>127) for n in sample)])
    return json.dumps({'colors':names})


@contextmanager
def vision_server(handler, *, challenge=_read_chart, intercept=None, ipv6=False):
    """handler(payload) -> (function_name, arguments_dict) for the plan only."""
    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ipv6 else socket.AF_INET
        daemon_threads = True

        def server_bind(self):  # No reverse lookup, even for the fixture.
            from socketserver import TCPServer
            TCPServer.server_bind(self)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                server.requests.append(data)
                server.headers_seen.append(dict(self.headers))
                server.peers.append(self.client_address)
                assert self.path == '/v1/chat/completions'
                reply = {'model':server.model,'choices':[{'index':0}]}
                choice = reply['choices'][0]
                msg = choice['message'] = {'role':'assistant'}
                if 'tools' in data:
                    name, args = handler(data)
                    msg.update(content=None, tool_calls=[{'type':'function','id':'call_fixture',
                               'function':{'name':name,'arguments':json.dumps(args)}}])
                    choice['finish_reason'] = 'tool_calls'
                else:
                    msg['content'] = challenge(data)
                    choice['finish_reason'] = 'stop'
                if intercept and intercept(self, data, reply):
                    return
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as exc:
                self.close_connection = True
                server.errors.append(exc)

    with Server(('::1' if ipv6 else '127.0.0.1', 0), Handler) as server:
        server.requests, server.errors, server.peers, server.headers_seen = [], [], [], []
        server.model = 'offline-vision'
        host = '[::1]' if ipv6 else '127.0.0.1'
        server.url = f'http://{host}:{server.server_address[1]}/v1'
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(2)
        assert not server.errors, server.errors


_REQUEST = '  情绪剪辑，先蓝后红\n keep the original prompt  '
_TABLE = dict(fps=[30,1], candidates=[[1,1,0,90],[2,2,0,90]],
              candidate_fields=['id','source','start_frame','end_frame_exclusive'],
              images_per_candidate=1,sample_frames=[30,45])
_TOOL = MovieToolSpec('visual', json.dumps(_TABLE))
_PLAN = dict(segments=[2,1],seconds=4,orientation='portrait',captions=False,anchor_frames=[45,30])


def _jpeg(color):
    out = BytesIO()
    Image.new('RGB',(96,54),color).save(out,'JPEG')
    return out.getvalue()


def _plan(_):
    return 'create_edit_draft', _PLAN


def _run(server, **kwargs):
    from lumen import movie_local_vision as lv
    config = lv.validated_local_vision(server.url, server.model)
    opts = dict(cancel=threading.Event(), images=(_jpeg('red'),_jpeg('blue')), tool=_TOOL)
    opts.update(kwargs)
    return lv.generate_local_visual_plan(config, _REQUEST, **opts)


@pytest.mark.parametrize('ipv6', [False, True])
def test_real_approved_pair_no_dns_proxy_key_or_unreviewed_metadata(ipv6, monkeypatch):
    from lumen import movie_local_vision as lv
    with vision_server(_plan, ipv6=ipv6) as server:
        def reject_dns(*args, **kwargs):
            pytest.fail('No DNS or implicit reconnect')
        monkeypatch.setattr(socket,'getaddrinfo',reject_dns)
        for key in ('HTTP_PROXY','http_proxy','ALL_PROXY','all_proxy'):
            monkeypatch.setenv(key,'http://127.0.0.1:1')
        monkeypatch.setenv('NO_PROXY','')
        monkeypatch.setenv('no_proxy','')
        called = []
        answer = _run(server, before_send=lambda: called.append(len(server.requests)))
        assert json.loads(answer)==_PLAN and called==[1]
        assert server.peers[0]==server.peers[1]
        probe, plan = server.requests
        assert probe['model']==plan['model']==server.model
        assert 'tools' not in probe and len(probe['messages'])==1
        assert _REQUEST not in json.dumps(probe,ensure_ascii=False)
        assert _TABLE['candidate_fields'][0] not in probe
        system, user = plan['messages']
        assert system=={'role':'system','content':_TOOL.context}
        assert user['role']=='user' and user['content'][0]=={'type':'text','text':_REQUEST}
        assert plan['tool_choice']=='required' and plan['stream'] is False
        assert [t['function']['name'] for t in plan['tools']]==['create_edit_draft','unsupported_edit']
        assert len(user['content'])==3
        for i, image in enumerate((_jpeg('red'),_jpeg('blue')), 1):
            assert base64.b64encode(image).decode() not in str(probe)
            assert user['content'][i]=={'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode()}}
        for headers in server.headers_seen:
            assert not set(map(str.lower,headers)) & {'authorization','x-api-key','proxy-authorization','cookie'}
        assert server.model not in repr(lv.validated_local_vision(server.url,server.model))


@pytest.mark.parametrize('url', [
    'http://localhost:8888/v1', 'https://127.0.0.1:88/v1', 'http://127.0.0.1/v1',
    'http://127.0.0.1:0/v1','http://127.0.0.1:65536/v1','http://127.0.0.1:8080/',
    'http://[::ffff:127.0.0.1]:8/v1','http://[::1%25eth0]:8/v1','http://127.0.0.2:9/v1',
    'http://127.1:8/v1','http://2130706433:8/v1','http://127.0.0.1:8/v1/',
    'http://x@127.0.0.1:8/v1','http://127.0.0.1:8/v1?key=PRIVATE','http://127.0.0.1:8/v1#abc',
    'http://127.0.0.1:8/../v1','http://127.0.0.1:8/v1\r\n','http://127.0.0.1:8/v1/chat/completions',
    'http://127.0.0.1:8/%76%31','http://[::]:8/v1','http://127.0.0.1:８０/v1', None])
def test_only_explicit_literal_endpoint(url):
    from lumen import movie_local_vision as lv
    with pytest.raises(lv.LocalVisionError):
        lv.validated_local_vision(url,'model')


@pytest.mark.parametrize('model', [None,'','x '*3,'x'*129,'../x','a/../../b','a#b','/home/me','a:b',
                                   'a@b','x\x00y','x\ny','a?key=PRIVATE','https://other.invalid/v1','x//a'])
def test_invalid_model_stays_private(model):
    from lumen import movie_local_vision as lv
    with pytest.raises(lv.LocalVisionError) as exc:
        lv.validated_local_vision('http://[::1]:8080/v1',model)
    assert 'PRIVATE' not in str(exc.value)


def test_no_implicit_provider_even_for_forged_config(monkeypatch):
    from lumen import movie_local_vision as lv
    from lumen.api_settings import ApiSettingsSession
    monkeypatch.setattr(socket,'socket',lambda *a,**k:pytest.fail('No socket'))
    for bad in (lv.LocalVisionSession('http://127.0.0.2:18/v1','model'),
                ApiSettingsSession('api','https://example.invalid/v1','model','PRIVATE')):
        with pytest.raises(lv.LocalVisionError) as exc:
            lv.generate_local_visual_plan(bad,_REQUEST,cancel=None,images=(_jpeg('red'),)*2,tool=_TOOL)
        assert 'PRIVATE' not in str(exc.value)


def test_decline_unusable_unbound_or_unreviewed_samples_before_contact():
    from lumen import movie_local_vision as lv
    with vision_server(_plan) as server:
        for options in (dict(images=()),dict(images=(_jpeg('red'),)),dict(images=(b'\xff\xd8\xff\xd9',)*2),
                        dict(tool=MovieToolSpec('route')),dict(images=(_jpeg('green'),)*41),
                        dict(tool=MovieToolSpec('visual',json.dumps(dict(_TABLE,path='PRIVATE')))),
                        dict(tool=MovieToolSpec('visual',json.dumps(dict(_TABLE,sample_frames=[99,45]))))):
            with pytest.raises(lv.LocalVisionError):
                _run(server,**options)
        assert not server.requests


@pytest.mark.parametrize('answer', ['{}','{"colors":[]}',None,'red green', '{"colors":["red"],"extra":1}'])
def test_no_image_ability_means_no_upload(answer):
    from lumen import movie_local_vision as lv
    with vision_server(_plan,challenge=lambda _:answer) as server:
        with pytest.raises(lv.LocalVisionError,match='image check'):
            _run(server)
        assert len(server.requests)==1 and 'tools' not in server.requests[0]


def test_randomized_challenge_per_invocation(monkeypatch):
    from lumen import movie_local_vision as lv
    counter = iter(range(72))
    monkeypatch.setattr(lv.secrets,'choice',lambda values: values[next(counter)//9])
    with vision_server(_plan) as server:
        for _ in range(2):
            assert json.loads(_run(server))==_PLAN
        a,_,b,_ = server.requests
        assert _read_chart(a)!=_read_chart(b)


@pytest.mark.parametrize('stage',['probe','plan'])
@pytest.mark.parametrize('kind',['redirect','model','role','invalid','duplicate','truncated','long','sse','stop','no_length','compression'])
def test_bad_wire_reply_stops_at_each_stage_without_leaking_errors(stage,kind):
    from lumen import movie_local_vision as lv
    def alter(h,data,reply):
        if ('tools' in data)!=(stage=='plan'):
            return
        if kind=='model':
            reply['model']='PRIVATE'
            return
        if kind=='role':
            reply['choices'][0]['message']['role']='user'
            return
        if kind=='stop':
            reply['choices'][0]['finish_reason']='length'
            return
        body = json.dumps(reply).encode()
        if kind=='duplicate':
            body = b'{"model":"PRIVATE",'+body[1:]
        if kind=='invalid':
            body = b'not JSON PRIVATE'
        h.send_response(307 if kind=='redirect' else 200)
        h.send_header('Content-Type','text/event-stream' if kind=='sse' else 'application/json')
        if kind!='no_length':
            h.send_header('Content-Length',str(len(body)+int(kind=='truncated')+int(kind=='long')*999999))
        if kind=='redirect':
            h.send_header('Location','/never')
        if kind=='compression':
            h.send_header('Content-Encoding','gzip')
        h.end_headers()
        h.wfile.write(body)
        h.close_connection=True
        return True
    with vision_server(_plan,intercept=alter) as server:
        with pytest.raises(lv.LocalVisionError) as exc:
            _run(server)
        assert 'PRIVATE' not in str(exc.value) and _REQUEST not in str(exc.value)
        assert len(server.requests)==(1 if stage=='probe' else 2)


@pytest.mark.parametrize('close_header',[True,False])
def test_never_reconnect_to_a_different_process_after_challenge(close_header):
    from lumen import movie_local_vision as lv
    def close(h,data,reply):
        if 'tools' not in data:
            body = json.dumps(reply).encode()
            h.send_response(200)
            h.send_header('Content-Type','application/json')
            h.send_header('Content-Length',str(len(body)))
            if close_header:
                h.send_header('Connection','close')
            h.end_headers()
            h.wfile.write(body)
            h.close_connection=True
            return True
    with vision_server(_plan,intercept=close) as server:
        with pytest.raises(lv.LocalVisionError):
            _run(server)
        assert len(server.requests)==1


@pytest.mark.parametrize('name,plan', [
    ('sh',{}),('plan_spoken_edit',{}),('create_edit_draft',dict(_PLAN,segments=[3],anchor_frames=[-1])),
    ('create_edit_draft',dict(segments=[3],seconds=1,captions=False,orientation='keep')),
    ('create_edit_draft',dict(_PLAN,captions=True)),('create_edit_draft',dict(_PLAN,command='PRIVATE')),
    ('create_edit_draft',dict(_PLAN,segments=[1,1])),('create_edit_draft',dict(_PLAN,anchor_frames=[45,99])),
    ('unsupported_edit',{'path':'PRIVATE'})])
def test_only_reviewed_ids_and_tools(name,plan):
    from lumen import movie_local_vision as lv
    with vision_server(lambda _:(name,plan)) as server:
        with pytest.raises(lv.LocalVisionError,match='invalid editing plan'):
            _run(server)


def test_unsupported_edit_is_not_speech():
    with vision_server(lambda _:('unsupported_edit',{})) as server:
        assert json.loads(_run(server))=={'unsupported':True}


def test_cancelled_before_contact_between_calls_and_during_transfer():
    from lumen import movie_local_vision as lv
    with vision_server(_plan) as server:
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(lv.LocalVisionError,match='cancelled'):
            _run(server,cancel=cancel)
        assert server.requests==[]
        cancel.clear()
        with pytest.raises(lv.LocalVisionError,match='cancelled'):
            _run(server,cancel=cancel,before_send=cancel.set)
        assert len(server.requests)==1
        def changed():
            raise ValueError('A video changed or is unavailable. Import it again.')
        with pytest.raises(ValueError,match='video changed'):
            _run(server,before_send=changed)
        assert len(server.requests)==2
    for plan_only in (False,True):
        cancel.clear()
        stopped = threading.Event()
        def stall(h,data,reply):
            if ('tools' in data)==plan_only:
                cancel.set()
                stopped.wait(3)
                return True
        with vision_server(_plan,intercept=stall) as server:
            try:
                started=time.monotonic()
                with pytest.raises(lv.LocalVisionError,match='cancelled'):
                    _run(server,cancel=cancel)
                assert time.monotonic()-started<1
                assert len(server.requests)==1+plan_only
            finally:
                stopped.set()


def test_absolute_timeout_covers_both_replies(monkeypatch):
    from lumen import movie_local_vision as lv
    monkeypatch.setattr(lv,'_TIMEOUT_SECONDS',.5)
    def pause(h,data,reply):
        time.sleep(.30)
    with vision_server(_plan, intercept=pause) as server:
        with pytest.raises(lv.LocalVisionError,match='timed out'):
            _run(server)
        assert len(server.requests)==2


def test_no_wait_past_deadline_when_response_trickles_and_server_closes(monkeypatch):
    from lumen import movie_local_vision as lv
    monkeypatch.setattr(lv, '_TIMEOUT_SECONDS', .35)
    def slow(h,data,reply):
        if 'tools' not in data:
            return
        body = json.dumps(reply).encode()
        h.send_response(200)
        h.send_header('Content-Type','application/json')
        h.send_header('Content-Length',str(len(body)))
        h.send_header('Connection','close')
        h.end_headers()
        for i in range(0,len(body),8):
            h.wfile.write(body[i:i+8])
            time.sleep(.04)
        return True
    with vision_server(_plan,intercept=slow) as server:
        start=time.monotonic()
        with pytest.raises(lv.LocalVisionError,match='timed out'):
            _run(server)
        assert time.monotonic()-start < .85
        assert len(server.requests)==2


@pytest.mark.parametrize('variant', ['duplicates','nan','multiple','content','refusal','unstructured','double-json'])
def test_fail_closed_on_malformed_or_mixed_tool_responses(variant):
    from lumen import movie_local_vision as lv
    def change(h, data, reply):
        if 'tools' not in data:
            return
        msg = reply['choices'][0]['message']
        call = msg['tool_calls'][0]['function']
        if variant=='double-json':
            call['arguments']=json.dumps(call['arguments'])
        elif variant=='duplicates':
            call['arguments']='{"seconds":1,'+call['arguments'][1:]
        elif variant=='nan':
            call['arguments']=json.dumps(dict(_PLAN,seconds=float('nan')))
        elif variant=='multiple':
            msg['tool_calls']*=2
        elif variant=='content':
            msg['content']='PRIVATE'
        elif variant=='refusal':
            msg['refusal']='PRIVATE'
        elif variant=='unstructured':
            del msg['tool_calls']
            msg['content']=json.dumps(_PLAN)
    with vision_server(_plan,intercept=change) as server:
        with pytest.raises(lv.LocalVisionError,match='invalid editing plan') as exc:
            _run(server)
        assert len(server.requests)==2 and 'PRIVATE' not in str(exc.value)


@pytest.mark.parametrize('variant', ['exif','comment','trailing','pacing','sync','limits'])
def test_reject_unreviewed_text_or_extra_payloads_before_contact(variant):
    from lumen import movie_local_vision as lv
    buffer = BytesIO()
    kwargs = {}
    context = dict(_TABLE)
    if variant=='exif':
        exif = Image.Exif()
        exif[270]='PRIVATE'
        kwargs['exif']=exif
    elif variant=='comment':
        kwargs['comment']=b'PRIVATE'
    elif variant=='pacing':
        context['pacing']='PRIVATE'
    elif variant=='sync':
        context['music_sync']='PRIVATE'
    elif variant=='limits':
        context['music_shot_limits']={'PRIVATE':[]}
    Image.new('RGB',(96,54),'blue').save(buffer,'JPEG',**kwargs)
    image = buffer.getvalue()
    if variant=='trailing':
        image+=b'PRIVATE\xff\xd9'
    with vision_server(_plan) as server:
        with pytest.raises(lv.LocalVisionError,match='sampled pictures'):
            _run(server,images=(_jpeg('red'),image),tool=MovieToolSpec('visual',json.dumps(context)))
        assert not server.requests


def test_exact_ffmpeg_jpeg_and_reviewed_pacing_reach_same_connection(record_property):
    import hashlib
    import subprocess

    from lumen.media import ffmpeg_binary
    from lumen.movie_visual_plan import MUSIC_SYNC, VISUAL_PACING

    # Exercise the real sampler's JPEG format, including the installed encoder tag.
    raw = subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-f', 'lavfi',
                          '-i', 'color=red:size=320x192', '-an', '-frames:v', '1',
                          '-threads', '1', '-c:v', 'mjpeg', '-q:v', '6', '-f', 'image2pipe', 'pipe:1'],
                         timeout=12, check=True, capture_output=True).stdout
    context = dict(_TABLE, pacing=VISUAL_PACING, music_sync=MUSIC_SYNC, music_shot_limits=[[1,2]])
    tool = MovieToolSpec('visual', json.dumps(context, separators=(',',':')))
    def inspect(data):
        system, user = data['messages']
        assert json.loads(system['content']) == context
        assert user['content'][0]['text'] == _REQUEST
        for image in user['content'][1:]:
            assert base64.b64decode(image['image_url']['url'].split(',',1)[1],validate=True)==raw
        return 'create_paced_edit_draft',dict(_PLAN, pace='build')
    with vision_server(inspect) as server:
        assert json.loads(_run(server,images=(raw,raw),tool=tool))==dict(_PLAN, pace='build')
        assert server.peers[0]==server.peers[1] and len(server.requests)==2
    record_property('local_vision_transfer',json.dumps(dict(ffmpeg_jpeg=hashlib.sha256(raw).hexdigest(),
                                                             challenge='3x3',requests=2, connections=1)))
