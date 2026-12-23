"""Synthetic public-track fixtures. No browser, remote fetch or personal links."""
from email.message import Message
import http.client
import io
import json
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
from urllib.request import ProxyHandler, build_opener
from urllib.response import addinfourl
import wave

import pytest

from lumen import audio_douyin as music, audio_media_import as backend, audio_music_worker as worker
from lumen import media_process
from lumen.audio_links import AudioImportError
from lumen.media import ffmpeg_available


ID = '0' * 21 + '1'
OTHER = '0' * 21 + '2'
TOKEN = 'SYNTHETIC_PRIVATE_MARKER'
SHORT = 'https://v.douyin.com/fixture-only-no-network/?t=' + TOKEN
PAGE = 'https://www.douyin.com/music/' + ID
FIRST = 'https://first-fixture.douyin.com/track.wav?sig=' + TOKEN
SECOND = 'https://second-fixture.douyin.com/next.wav?sig=' + TOKEN
RECOMMENDED = 'https://fixture.douyinstatic.com/recommended.mp4'
requires_decoder = pytest.mark.skipif(not ffmpeg_available(), reason='Local FFprobe needed')


def track(**edits):
    return dict({
        'id_str':ID, 'mid':ID, 'title':'  测试节拍  ', 'author':' 合成演示 ',
        'status':1, 'music_status':1, 'duration':1, 'audition_duration':1,
        'prevent_download':False, 'is_restricted':False, 'is_audio_url_with_cookie':False,
        'prevent_item_download_status':0, 'mute_share':False, 'is_video_self_see':False,
        'offline_desc':'', 'urls':[FIRST, SECOND],
    }, **edits)


def wav():
    data = io.BytesIO()
    with wave.open(data, 'wb') as out:
        out.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
        out.writeframes(b'\x00\x01\x00\xff' * 24000)
    return data.getvalue()


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail('The synthetic test must not contact a server or start a browser')

    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.setattr(socket, 'getaddrinfo', reject)
    monkeypatch.setattr(worker, '_render', reject)
    monkeypatch.setattr(worker, '_respond', reject)
    real = media_process.run_cancellable

    def no_browser(cmd, **options):
        if 'lumen.audio_music_worker' in cmd or '--lumen-public-music' in cmd:
            reject()
        return real(cmd, **options)

    monkeypatch.setattr(media_process, 'run_cancellable', no_browser)


@pytest.mark.parametrize('prefix', [
    'https://www.douyin.com/music/', 'https://www.iesdouyin.com/share/music/',
    'https://douyin.com/music/', 'https://WWW.DOUYIN.COM:443/music/',
])
def test_music_id_preserves_string_precision_and_ignores_query(prefix):
    assert music.music_id(prefix + ID + '/?music_id=' + OTHER + '#fragment') == ID
    assert music.music_id(prefix + '0'*10) == '0'*10


@pytest.mark.parametrize('url', [
    SHORT, 'https://www.douyin.com/video/' + ID + '?music_id=' + ID,
    'https://www.douyin.com/music/' + ID + '/related', 'https://www.douyin.com/music/' + '0'*9,
    'https://www.douyin.com/music/' + '0'*23, 'https://www.douyin.com/music/' + '１'*12,
    'https://www.douyin.com/media/music/' + ID, 'https://www.douyin.com/music/%2F' + ID,
    'http://www.douyin.com/music/' + ID, 'https://www.douyin.com:444/music/' + ID,
    'https://www.douyin.com.example.org/music/' + ID, 'https://notdouyin.com/music/' + ID,
    'https://www.douyin.com@elsewhere.example/music/' + ID, 'https://sub.douyin.com/music/' + ID,
    'https://fixture@www.douyin.com/music/' + ID, 'https://user:pw@www.douyin.com/music/' + ID,
    'https://www.douyin.com:not-a-port/music/' + ID, 'https://www.douyin.com:70000/music/' + ID,
    'https://www.douyin.com:/music/' + ID, 'https://[www.douyin.com/music/' + ID,
])
def test_unrelated_paths_and_lookalike_hosts_have_no_music_id(url):
    assert music.music_id(url) is None


def test_matching_public_song_has_only_published_fields_and_deduplicated_hosts():
    third = 'https://files.douyincdn.com/music.m4a'
    item = track(urls=[FIRST,FIRST,SECOND,third,'https://files.douyinstatic.com/extra.mp3'],
                 recommendation={'music':track(id_str=OTHER,mid=OTHER)}, extra_private=TOKEN)
    assert music.public_track(item,ID) == ('测试节拍','合成演示',1,[FIRST,SECOND,third])
    del item['id_str']
    assert music.public_track(item,ID)[2] == 1
    item['title'],item['author'] = FIRST, SECOND
    assert music.public_track(item,ID)[:2] == ('','')


@pytest.mark.parametrize('payload', [
    None, [], {}, {'aweme_list':[{'music':track()}]}, {'data':{'music_info':track()}},
    track(mid=OTHER), track(id_str=OTHER), track(id_str=int(ID), mid=int(ID)),
    track(id_str=OTHER,mid=OTHER,recommendations=[track()]),
])
def test_never_substitute_a_recommended_track_or_coerce_an_identifier(payload):
    assert music.public_track(payload, ID) is None


@pytest.mark.parametrize('identity',[None,True,int(ID),b'1234567890','0'*9,'0'*23])
def test_requested_track_id_is_a_bounded_ascii_string(identity):
    assert music.public_track(track(),identity) is None


@pytest.mark.parametrize('field,value', [
    ('status',0), ('music_status',2), ('prevent_download',True), ('is_restricted',True),
    ('is_audio_url_with_cookie',True), ('prevent_item_download_status',1),
    ('mute_share',True), ('is_video_self_see',True), ('offline_desc','offline '+TOKEN),
    ('audition_duration',.25), ('audition_duration',0), ('audition_duration',2),
    ('audition_duration',True), ('audition_duration','1'),
    ('status',True), ('status',1.0), ('status','1'),
    ('music_status',True), ('music_status',1.0), ('music_status','1'),
    ('prevent_item_download_status',False), ('prevent_item_download_status',0.0),
    ('prevent_item_download_status','0'), ('prevent_download',0), ('is_audio_url_with_cookie',0),
    ('is_restricted',0),
])
def test_denied_offline_cookie_and_preview_only_payloads_are_not_downloadable(field, value):
    with pytest.raises(AudioImportError, match='permission') as err:
        music.public_track(track(**{field:value}),ID)
    assert TOKEN not in str(err.value)


@pytest.mark.parametrize('field', ['status','music_status','prevent_download','is_restricted',
                                   'is_audio_url_with_cookie','prevent_item_download_status'])
def test_missing_explicit_public_permission_fails_closed(field):
    item = track()
    del item[field]
    with pytest.raises(AudioImportError, match='permission'):
        music.public_track(item,ID)


@pytest.mark.parametrize('duration', [0, -1, 86401, True, '1', None, float('inf'), float('nan')])
def test_duration_must_be_finite_positive_and_bounded(duration):
    assert music.public_track(track(duration=duration),ID) is None


@pytest.mark.parametrize('url', [
    'https://douyin.com.example.org/a.mp3', 'https://notdouyinstatic.com/music.mp3',
    'https://cdn.douyincdn.com.other.example/x', 'https://cdn.douyin.com@public.example.org/song',
    'https://foo:bar@cdn.douyin.com/token', 'https://cdn.douyin.com:8443/song',
    'http://cdn.douyincdn.com/song.wav', 'file:///local.wav', 'https://127.0.0.1/a',
    'https://cdn.douyin.com/live.M3U8?sig=x', 'https://cdn.douyin.com/video.mpd',
    'https://cdn.douyin.com/view.html', '//fixture.douyinstatic.com/test', None,
])
def test_non_cdn_or_non_file_entries_never_pass_through(url):
    assert music.public_track(track(urls=[url]), ID) is None
    assert music.public_track(track(urls=[url,FIRST]), ID)[3] == [FIRST]


@pytest.mark.parametrize('frozen',[False, True])
def test_lookup_launches_only_numeric_id_and_isolates_sensitive_worker_data(monkeypatch,capsys,frozen):
    unsafe = ('QTWEBENGINE_REMOTE_DEBUGGING', 'QTWEBENGINE_CHROMIUM_FLAGS',
              'QTWEBENGINE_DISABLE_SANDBOX','QTWEBENGINEPROCESS_PATH')
    for name in unsafe:
        monkeypatch.setenv(name, TOKEN)
    monkeypatch.setattr(sys, 'frozen', frozen, raising=False)
    commands = []

    def fake(command, **options):
        commands.append(command)
        assert all(name not in options['env'] for name in unsafe)
        assert options['stdout'] == media_process.PIPE and options['stderr'] == media_process.DEVNULL
        assert 0 < options['timeout'] < 60
        options['check_cancel']()
        return SimpleNamespace(returncode=0, stdout=json.dumps(track()).encode())

    monkeypatch.setattr(media_process, 'run_cancellable', fake)
    assert music.lookup(ID, lambda: None) == ('测试节拍','合成演示',1,[FIRST,SECOND])
    launch = ['--lumen-public-music'] if frozen else ['-B','-m','lumen.audio_music_worker']
    assert commands == [[sys.executable,*launch,ID]]
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err


@pytest.mark.parametrize('code,payload', [
    (3, TOKEN.encode()), (1, TOKEN.encode()), (0,b''), (0,b'{' + TOKEN.encode()),
    (0,b'x'*65537), (0,b'\xff'), (0,json.dumps(track(mid=OTHER)).encode()),
    (0,json.dumps({'recommendations':[track()]}).encode()),
], ids=['denied','error','empty','malformed','oversized','encoding','mismatch','recommendations'])
def test_corrupt_or_restricted_worker_reply_is_redacted(monkeypatch,capsys,code,payload):
    monkeypatch.setattr(media_process, 'run_cancellable',
                        lambda *a, **kw: SimpleNamespace(returncode=code,stdout=payload))
    with pytest.raises(AudioImportError) as err:
        music.lookup(ID, lambda: None)
    assert ('permission' if code==3 else 'public audio file') in str(err.value)
    captured = capsys.readouterr()
    assert TOKEN not in str(err.value) + captured.out + captured.err


@pytest.mark.parametrize('failure', [OSError(TOKEN), media_process.TimeoutExpired(TOKEN, 48)])
def test_worker_launch_failure_or_timeout_is_redacted(monkeypatch,failure):
    def fail(*args, **kwargs):
        raise failure
    monkeypatch.setattr(media_process, 'run_cancellable', fail)
    with pytest.raises(AudioImportError, match='public audio file') as err:
        music.lookup(ID, lambda: None)
    assert TOKEN not in str(err.value) and err.value.__suppress_context__


@pytest.mark.parametrize('when', ['before', 'running', 'during-error'])
def test_lookup_cancellation_is_not_replaced_by_a_generic_error(monkeypatch, when):
    cancelled = threading.Event()
    started = []
    if when == 'before':
        cancelled.set()

    def fake(cmd, **kwargs):
        started.append(cmd)
        cancelled.set()
        if when == 'during-error':
            raise OSError(TOKEN)
        kwargs['check_cancel']()
        pytest.fail('A cancelled lookup returned')

    monkeypatch.setattr(media_process,'run_cancellable',fake)
    with pytest.raises(AudioImportError, match='cancelled'):
        music.lookup(ID, lambda: backend._check_cancel(cancelled))
    assert len(started)==int(when!='before')


def test_worker_entry_rejects_non_id_and_swallows_render_errors(monkeypatch,capsys):
    calls = []
    def render(identity):
        calls.append(identity)
        raise RuntimeError(TOKEN)
    monkeypatch.setattr(worker,'_render',render)
    assert worker.main([])==2 and worker.main([ID,'more'])==2 and worker.main(['bad-id'])==2
    assert worker.main([ID])==1 and calls==[ID]
    with pytest.raises(AudioImportError, match='Invalid audio link'):
        music.lookup('bad-id', lambda: None)
    captured = capsys.readouterr()
    assert TOKEN not in captured.out+captured.err


@pytest.fixture
def offline(monkeypatch, isolation):
    """Exercise urllib's real 302/cookie logic with all HTTPS responses in memory."""
    server = SimpleNamespace(seen=[], commands=[], payload=track(), status=0, peers={},
                             responses={FIRST:403, SECOND:('audio/wav',wav())})
    hosts = ('v.douyin.com','www.douyin.com','first-fixture.douyin.com','second-fixture.douyin.com')
    def resolve(host, port, **kwargs):
        assert host in hosts and port == 443
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('8.8.8.8',443))]
    monkeypatch.setattr(socket,'getaddrinfo',resolve)

    class SyntheticHTTPS(http.client.HTTPSConnection):
        """Mock only the transport below the application's actual LinkHTTPSHandler."""

        def __init__(self,host,**kw):
            self.host = host
            self.sock = None

        def set_debuglevel(self, value):
            pass

        def connect(self):
            peer = server.peers.get(self.host,'8.8.8.8')
            self.sock = SimpleNamespace(getpeername=lambda: (peer,443),close=lambda: None)

        def close(self):
            self.sock = None

        def request(self, method, path, body=None, headers=None, **kw):
            self.connect()
            assert method == 'GET'
            url = 'https://' + self.host + path
            server.seen.append((url, (headers or {}).get('Cookie')))
            headers = Message()
            if url == SHORT:
                code, body = 302, b''
                headers['Location'] = PAGE
                headers['Set-Cookie'] = 'fixture='+TOKEN+'; Domain=.douyin.com; Path=/; Secure'
            elif url == PAGE:
                code, body = 200, f'<html><video src="{RECOMMENDED}"></video></html>'.encode()
                headers['Content-Type'] = 'text/html'
            else:
                assert url in server.responses, 'Unexpected candidate or related video'
                route = server.responses[url]
                if isinstance(route, int):
                    code, body = route, TOKEN.encode()
                else:
                    code = 200
                    headers['Content-Type'], body = route
            headers['Content-Length'] = str(len(body))
            reply = addinfourl(io.BytesIO(body),headers,url,code)
            reply.reason = 'simulated '+TOKEN
            self.response = reply

        def getresponse(self):
            return self.response

    monkeypatch.setattr(http.client, 'HTTPSConnection', SyntheticHTTPS)
    monkeypatch.setattr(backend, 'build_opener',
                        lambda *handlers: build_opener(ProxyHandler({}), *handlers))
    previous = media_process.run_cancellable
    def run(cmd, **options):
        if 'lumen.audio_music_worker' not in cmd and '--lumen-public-music' not in cmd:
            return previous(cmd, **options)
        server.commands.append(cmd)
        assert cmd[-1] == ID and TOKEN not in ' '.join(cmd)
        options['check_cancel']()
        return SimpleNamespace(returncode=server.status,stdout=json.dumps(server.payload).encode())
    monkeypatch.setattr(media_process,'run_cancellable',run)
    return server


@requires_decoder
def test_short_share_redirect_selects_correct_music_and_second_audio_only(offline,tmp_path,capsys):
    progress = []
    result, kind = backend.prepare_audio_media(SHORT+' X@1.K 01/01', tmp_path, progress=progress.append)
    assert [url for url,_ in offline.seen] == [SHORT,PAGE,FIRST,SECOND]
    assert TOKEN in (offline.seen[1][1] or '')  # synthetic page session was real
    assert all(cookie is None for _,cookie in offline.seen[2:])
    assert len(offline.commands)==1 and offline.commands[0][-1]==ID
    assert kind=='url-audio' and result.has_audio and not result.has_video
    assert Path(result.path).read_bytes()==wav() and len(list(tmp_path.iterdir()))==1
    assert result.duration==pytest.approx(1.) and result.name=='测试节拍 - 合成演示.wav'
    assert progress[-1]==1 and all(0<=value<=1 for value in progress)
    captured = capsys.readouterr()
    description = str(result)+captured.out+captured.err
    assert TOKEN not in description and ID not in description and 'douyin.com' not in description


@requires_decoder
def test_public_track_duration_mismatch_rejected_without_publishing(offline,tmp_path):
    offline.payload=track(duration=10,audition_duration=10,urls=[SECOND])
    with pytest.raises(AudioImportError, match='does not match') as err:
        backend.prepare_audio_media(PAGE, tmp_path)
    assert [url for url,_ in offline.seen] == [SECOND]
    assert TOKEN not in str(err.value) and not list(tmp_path.iterdir())


@pytest.mark.parametrize('peer', ['127.0.0.1', '192.168.0.6', '::ffff:127.0.0.1'])
def test_cdn_peer_must_still_be_public_after_dns_lookup(offline,tmp_path,peer):
    offline.payload = track(urls=[FIRST])
    offline.peers['first-fixture.douyin.com'] = peer
    with pytest.raises(AudioImportError, match='unsupported') as err:
        backend.prepare_audio_media(SHORT,tmp_path)
    assert [url for url,_ in offline.seen]==[SHORT,PAGE]
    assert TOKEN not in str(err.value) and not list(tmp_path.iterdir())


def test_video_candidate_cannot_be_extracted_as_an_unrelated_recommendation(offline,tmp_path,monkeypatch):
    offline.payload=track(urls=[SECOND])
    monkeypatch.setattr(backend,'_contains_video',lambda *_:True)
    monkeypatch.setattr(backend,'_extract_audio',lambda *_:pytest.fail('Wrong video selected'))
    with pytest.raises(AudioImportError, match='does not match'):
        backend.prepare_audio_media(SHORT,tmp_path)
    assert [url for url,_ in offline.seen]==[SHORT,PAGE,SECOND]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('case',['wrong-id','recommendation','restricted','sample-only','worker-error'])
def test_failed_music_lookup_never_falls_back_to_html_video(offline,tmp_path,case):
    if case=='wrong-id':
        offline.payload=track(id_str=OTHER,mid=OTHER)
    elif case=='recommendation':
        offline.payload={'aweme_list':[{'music':track()}]}
    elif case=='restricted':
        offline.payload=track(prevent_download=True)
    elif case=='sample-only':
        offline.payload=track(duration=10,audition_duration=1)
    else:
        offline.status=1
    with pytest.raises(AudioImportError) as err:
        backend.prepare_audio_media(SHORT,tmp_path)
    assert TOKEN not in str(err.value)
    assert [url for url,_ in offline.seen]==[SHORT,PAGE]
    assert len(offline.commands)==1 and not list(tmp_path.iterdir())


def test_cancel_after_worker_does_not_fetch_any_candidate(offline,tmp_path):
    cancel = threading.Event()
    def progress(value):
        if value >= .25:
            cancel.set()
    with pytest.raises(AudioImportError,match='cancelled'):
        backend.prepare_audio_media(SHORT,tmp_path,cancel,progress)
    assert [url for url,_ in offline.seen] == [SHORT,PAGE]
    assert len(offline.commands)==1 and not list(tmp_path.iterdir())


def test_missing_optional_webengine_reports_clear_local_import_guidance(monkeypatch):
    def missing_webengine(identity):
        raise ImportError('No module named PySide6.QtWebEngineCore ' + TOKEN)
    monkeypatch.setattr(worker, '_render', missing_webengine)
    assert worker.main([ID]) == 4
    monkeypatch.setattr(media_process, 'run_cancellable',
                        lambda *a, **kw: SimpleNamespace(returncode=4, stdout=TOKEN.encode()))
    with pytest.raises(AudioImportError, match='QtWebEngine') as err:
        music.lookup(ID, lambda: None)
    assert TOKEN not in str(err.value)
