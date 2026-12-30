"""Exercise the real API wizard and GET transport against a disposable TLS fixture."""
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
from PySide6.QtCore import QUrl
from PySide6.QtNetwork import (QNetworkAccessManager, QNetworkProxy,
                               QSslCertificate, QSslConfiguration, QSslSocket)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.api_model_list import ModelListError, parse_model_page, plan_model_list
from lumen.i18n import get_locale, set_locale
from lumen import ui_api_settings as ui
from lumen.ui_api_model_list import ModelListFetch

KEY = 'fixture-secret-key'
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


@pytest.mark.parametrize('base,protocol,path,header', [
    ('https://api.openai.com', 'auto', '/v1/models', ('Authorization', f'Bearer {KEY}')),
    ('https://openrouter.ai/api/v1', 'auto', '/api/v1/models', ('Authorization', f'Bearer {KEY}')),
    ('https://api.deepseek.com', 'auto', '/v1/models', ('Authorization', f'Bearer {KEY}')),
    ('https://custom.example:8443/prefix', 'auto', '/prefix/models', ('Authorization', f'Bearer {KEY}')),
    ('https://generativelanguage.googleapis.com', 'auto', '/v1beta/models', ('x-goog-api-key', KEY)),
    ('https://generativelanguage.googleapis.com/v1beta/openai/', 'auto', '/v1beta/openai/models',
     ('Authorization', f'Bearer {KEY}')),
])
def test_provider_protocol_plan(base, protocol, path, header):
    plan = plan_model_list(base, KEY, protocol)
    assert QUrl(plan.urls[0]).path() == path
    assert plan.headers[header[0]] == header[1]
    assert all(QUrl(url).host() == QUrl(base).host() for url in plan.urls)
    assert KEY not in repr(plan)
    if plan.protocol != 'openai':
        assert 'Authorization' not in plan.headers


def test_untrusted_catalog_and_cursor():
    url = 'https://example.invalid'
    rows = {'models': [{'slug': 'good'}, {'id': '\u202Ebad'}, {'id': KEY},
                       {'name': 'models/foo'}, {'name': 'display only'}]}
    assert parse_model_page(json.dumps(rows).encode(), 'openai', url, KEY) == ({'foo', 'good'}, '')
    assert parse_model_page(b'{"models":[],"nextPageToken":"https://other/?x=hello"}',
                            'gemini', url)[1] == 'pageToken=https%3A%2F%2Fother%2F%3Fx%3Dhello'
    with pytest.raises(ModelListError, match='format'):
        parse_model_page(b'{"data":[],"has_more":true}', 'openai', url)


def test_local_ollama_embedding_models_are_not_chat_selectable():
    payload = {'data': [
        {'id': 'nomic-embed-text:latest'},
        {'id': 'mxbai-embed-large'},
        {'id': 'qwen2.5vl:7b'},
        {'id': 'llama3.2:3b'},
    ]}
    models, cursor = parse_model_page(
        json.dumps(payload).encode(), 'openai', 'http://127.0.0.1:11434/v1')
    assert models == {'qwen2.5vl:7b', 'llama3.2:3b'}
    assert cursor == ''


def test_generic_openai_gateway_keeps_provider_defined_embedding_ids():
    payload = {'data': [{'id': 'custom-embed-chat'}, {'id': 'custom-chat'}]}
    models, _ = parse_model_page(
        json.dumps(payload).encode(), 'openai', 'https://gateway.example/v1')
    assert models == {'custom-embed-chat', 'custom-chat'}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope='module')
def tls_pair(tmp_path_factory, request):
    openssl = shutil.which('openssl')
    if not openssl and os.name == 'nt':
        candidate = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Git/usr/bin/openssl.exe'
        if candidate.is_file():
            openssl = str(candidate)
    if not openssl or not QSslSocket.supportsSsl():
        pytest.skip('disposable TLS fixture needs OpenSSL CLI and Qt TLS support')
    # Use an IP SAN matching the IPv4 listener. localhost can resolve to ::1
    # first on macOS and fail before the IPv4 server accepts a connection.
    fault = getattr(request, 'param', None)
    address = '127.0.0.2' if fault == 'wrong-host' else '127.0.0.1'
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=tmp_path_factory.mktemp('catalog-cert')) as folder:
        root = Path(folder)
        ca, ca_key = root/'ca.pem', root/'ca-key.pem'
        csr, ext = root/'localhost.csr', root/'server.cnf'
        cert, key = root/'localhost.pem', root/'localhost-key.pem'

        def issue(*args):
            subprocess.run([openssl, *map(str, args)], capture_output=True, check=True, timeout=15)

        issue('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-sha256', '-days', '1',
              '-subj', '/CN=CutCat fixture CA', '-keyout', ca_key, '-out', ca,
              '-addext', 'basicConstraints=critical,CA:TRUE,pathlen:0',
              '-addext', 'keyUsage=critical,keyCertSign,cRLSign',
              '-addext', 'subjectKeyIdentifier=hash')
        issue('req', '-new', '-newkey', 'rsa:2048', '-nodes', '-sha256',
              '-subj', '/CN=localhost', '-keyout', key, '-out', csr)
        ext.write_text('basicConstraints=critical,CA:FALSE\n'
                       'keyUsage=critical,digitalSignature,keyEncipherment\n'
                       f'subjectAltName=IP:{address}\n'
                       'extendedKeyUsage=serverAuth\n'
                       'subjectKeyIdentifier=hash\n'
                       'authorityKeyIdentifier=keyid,issuer\n', encoding='ascii')
        issue('x509', '-req', '-in', csr, '-CA', ca, '-CAkey', ca_key, '-CAcreateserial',
              '-days', '1', '-sha256', '-extfile', ext, '-out', cert)
        issue('verify', '-CAfile', ca, '-purpose', 'sslserver', cert)
        if fault == 'untrusted':
            ca = root/'unrelated-ca.pem'
            issue('req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-sha256', '-days', '1',
                  '-subj', '/CN=Unrelated CA', '-keyout', root/'unrelated-key.pem', '-out', ca,
                  '-addext', 'basicConstraints=critical,CA:TRUE',
                  '-addext', 'keyUsage=critical,keyCertSign,cRLSign')
        yield ca, cert, key


@pytest.fixture
def fixture(app, tls_pair, monkeypatch):
    seen, steps = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            seen.append((self.path, dict((k.lower(), v) for k, v in self.headers.items())))
            if not steps:
                self.send_error(500)
                return
            status, payload = steps.pop(0)
            if status == 302:
                self.send_response(302)
                self.send_header('Location', f'https://127.0.0.1:{self.server.server_port}/must-not-follow')
                body = b''
            else:
                self.send_response(status)
                body = json.dumps(payload).encode()
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Loopback(ThreadingHTTPServer):
        def server_bind(self):
            from socketserver import TCPServer
            TCPServer.server_bind(self)  # no reverse lookup
            self.server_port = self.server_address[1]

    server = Loopback(('127.0.0.1', 0), Handler)
    ca, cert, key = tls_pair
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(str(cert), str(key))
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .05}, daemon=True)
    thread.start()

    class TestManager(QNetworkAccessManager):
        def get(self, request):
            ssl_config = QSslConfiguration.defaultConfiguration()
            assert request.url().scheme() == 'https'
            assert request.url().host() == '127.0.0.1'
            assert request.url().port() == server.server_port
            anchor = QSslCertificate(ca.read_bytes())
            assert not anchor.isNull()
            ssl_config.setCaCertificates([anchor])
            ssl_config.setPeerVerifyMode(QSslSocket.PeerVerifyMode.VerifyPeer)
            request.setSslConfiguration(ssl_config)
            return super().get(request)

    def worker(plan, base, secret, parent):
        mgr = TestManager(parent)
        mgr.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        job = ModelListFetch(plan, base, secret, parent, manager=mgr)
        mgr.setParent(job)
        return job

    monkeypatch.setattr(ui, 'ModelListFetch', worker)
    yield f'https://127.0.0.1:{server.server_port}', steps, seen
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def wait_done(dialog):
    deadline = time.monotonic() + 5
    while dialog._fetch is not None and time.monotonic() < deadline:
        QTest.qWait(10)
    assert dialog._fetch is None, dialog.status.text()


def setup_dialog(base, protocol='auto'):
    d = ui.ApiSettingsDialog()
    d.fields['base_url'].setText(base)
    d.fields['api_key'].setText(KEY)
    d.protocol.setCurrentIndex(d.protocol.findData(protocol))
    d.next_button.click()
    return d


def test_real_fetch_click_and_select_with_prefix_fallback(fixture):
    base, steps, seen = fixture
    previous = get_locale()
    set_locale('zh-CN')
    d = setup_dialog(base + '/prefix')
    try:
        steps.extend([(404, {}), (200, {'data': [{'id': 'z-test'}, {'id': 'org/alpha'},
                                                {'id': 'org/alpha'}, {'id': KEY}]})])
        assert not seen and d.fetch_button.text() == '拉取模型列表'
        d.fetch_button.click()
        assert not d.fetch_button.isEnabled()
        wait_done(d)
        assert [p for p, _ in seen] == ['/prefix/models', '/prefix/v1/models']
        assert all(h['authorization'] == f'Bearer {KEY}' for _, h in seen)
        assert [d.model_picker.itemText(i) for i in range(d.model_picker.count())] == ['org/alpha', 'z-test']
        assert not d.fields['model'].text()
        d.model_picker.setCurrentIndex(0)
        d.model_picker.activated.emit(0)
        assert d.fields['model'].text() == 'org/alpha'
        assert d.session.model == ''
        d.apply_button.click()
        assert d.session.model == 'org/alpha'
    finally:
        d.reject(); d.deleteLater()
        set_locale(previous)


@pytest.mark.parametrize('protocol,first,second,expected_paths,header', [
    ('gemini', {'models': [{'name': 'models/gemini-a'}], 'nextPageToken': 'next+2'},
     {'models': [{'name': 'models/gemini-b'}]}, ['/v1beta/models', '/v1beta/models?pageToken=next%2B2'],
     'x-goog-api-key'),
])
def test_real_native_auth_and_safe_pagination(fixture, protocol, first, second, expected_paths, header):
    base, steps, seen = fixture
    d = setup_dialog(base, protocol)
    try:
        steps.extend([(200, first), (200, second)])
        d.fetch_button.click()
        wait_done(d)
        assert [p for p, _ in seen] == expected_paths
        assert d.model_picker.count() == 2
        assert all(h[header] == KEY and 'authorization' not in h for _, h in seen)
        assert all(KEY not in p for p, _ in seen)
        d.fields['api_key'].setText('different-key')
        assert not d.model_picker.count()
    finally:
        d.reject(); d.deleteLater()


@pytest.mark.parametrize('status,expected', [(302, 'redirect'), (403, '403')])
def test_no_redirect_or_auth_retry_and_safe_manual_fallback(fixture, status, expected):
    base, steps, seen = fixture
    previous = get_locale()
    set_locale('en')
    d = setup_dialog(base)
    try:
        steps.append((status, {'needle': KEY}))
        d.fields['model'].setText('my/manual-model')
        d.fetch_button.click()
        wait_done(d)
        assert len(seen) == 1 and d.model_picker.count() == 0
        assert expected in d.status.text().lower() and KEY not in d.status.text()
        assert d.fields['model'].text() == 'my/manual-model' and d.apply_button.isEnabled()
    finally:
        d.reject(); d.deleteLater()
        set_locale(previous)



def test_real_gemini_picker_omits_explicitly_non_generation_models(fixture):
    base, steps, seen = fixture
    d = setup_dialog(base, 'gemini')
    try:
        steps.extend([
            (200, {'models': [{'name': 'models/embedding-only',
                               'supportedGenerationMethods': ['embedContent', 'countTokens']}],
                   'nextPageToken': 'second'}),
            (200, {'models': [{'name': 'models/edit-candidate',
                               'supportedGenerationMethods': ['generateContent', 'countTokens']},
                              {'name': 'models/metadata-unknown'},
                              {'name': 'models/metadata-malformed',
                               'supportedGenerationMethods': ['embedContent', None]}]})])
        d.fetch_button.click()
        wait_done(d)
        assert [path for path, _ in seen] == ['/v1beta/models', '/v1beta/models?pageToken=second']
        assert all(h['x-goog-api-key'] == KEY for _, h in seen)
        assert [d.model_picker.itemText(i) for i in range(d.model_picker.count())] == [
            'edit-candidate', 'metadata-malformed', 'metadata-unknown']
        assert not d.fields['model'].text() and not d.session.model
        d.model_picker.activated.emit(0)
        assert d.fields['model'].text() == 'edit-candidate'
        d.apply_button.click()
        assert d.session.model == 'edit-candidate' and len(seen) == 2
    finally:
        d.reject(); d.deleteLater()


def test_real_gemini_picker_manual_fallback_when_all_incompatible(fixture):
    base, steps, seen = fixture
    previous = get_locale()
    set_locale('en')
    d = setup_dialog(base, 'gemini')
    try:
        d.fields['model'].setText('my-manual-alias')
        steps.append((200, {'models': [{'name': 'models/embedding-only',
                                       'supportedGenerationMethods': ['embedContent']}]}))
        d.fetch_button.click()
        wait_done(d)
        assert d.model_picker.count() == 0 and 'no selectable models' in d.status.text()
        assert d.fields['model'].text() == 'my-manual-alias'
        d.apply_button.click()
        assert d.session.model == 'my-manual-alias' and len(seen) == 1
    finally:
        d.reject(); d.deleteLater()


def test_generation_method_filter_does_not_guess_for_compatible_gateways():
    base = 'https://gateway.example'
    legacy_like = {'data': [{'id': 'vendor/model',
                             'supportedGenerationMethods': ['embedContent']}]}
    assert parse_model_page(json.dumps(legacy_like).encode(), 'gemini', base) == (
        {'vendor/model'}, '')
    native_like = {'models': [{'name': 'models/unclassified',
                               'supportedGenerationMethods': ['embedContent']}]}
    assert parse_model_page(json.dumps(native_like).encode(), 'openai', base) == (
        {'unclassified'}, '')


def test_provider_origin_change_clears_cached_key_before_discovery():
    app = QApplication.instance() or QApplication([])
    session = ui.validated_session('', 'https://one.example/v1', 'model', KEY)
    dialog = ui.ApiSettingsDialog(session)
    try:
        address, key = dialog.fields['base_url'], dialog.fields['api_key']
        address.setText('https://ONE.example:443/compatible')
        assert key.text() == KEY
        address.setText('https://one.example:8443/v1')
        assert not key.text()
        key.setText('new-session-credential')
        address.setText('https://two.example/v1')
        assert not key.text()
        assert 'Authorization' not in plan_model_list(address.text(), key.text()).headers
        address.setText('https://three.example/' + KEY)
        assert not dialog.fetch_button.isEnabled() and not dialog.apply_button.isEnabled()
        dialog.fetch_models()
        assert dialog._fetch is None
        address.setText('https://three.example/new-session-credential')
        assert not dialog.fetch_button.isEnabled()
        address.setText('https://three.example/v1')
        assert dialog.fetch_button.isEnabled()
        assert session.api_key == KEY
    finally:
        dialog.reject()


def test_key_cannot_enter_discovery_url_or_repr():
    with pytest.raises(ui.ApiSettingsValidationError, match='base_url_secret'):
        plan_model_list('https://fixture.invalid/' + KEY, KEY)
    plan = plan_model_list('https://fixture.invalid/private-route', KEY)
    assert KEY not in repr(plan) and 'private-route' not in repr(plan)

@pytest.mark.parametrize("change", ["same-host-route", "protocol", "origin"])
def test_model_selected_from_catalog_must_be_rechosen_after_route_change(fixture, change):
    base, steps, seen = fixture
    d = setup_dialog(base + "/gateway")
    try:
        steps.append((200, {"data": [{"id": "vendor/old-model"}]}))
        d.fetch_button.click()
        wait_done(d)
        assert d.model_picker.count() == 1
        d.model_picker.setCurrentIndex(0)
        d.model_picker.activated.emit(0)
        assert d.fields["model"].text() == "vendor/old-model" and d.apply_button.isEnabled()

        # Equivalent URL spelling and a key rotation do not change the route.
        d.fields["base_url"].setText(base + "/gateway/")
        d.fields["api_key"].setText("fixture-rotated-key")
        assert d.fields["model"].text() == "vendor/old-model" and d.apply_button.isEnabled()

        if change == "same-host-route":
            d.fields["base_url"].setText(base + "/different-gateway")
        elif change == "protocol":
            d.protocol.setCurrentIndex(d.protocol.findData("gemini"))
        else:
            d.fields["base_url"].setText(base.replace("127.0.0.1", "localhost") + "/gateway")
            assert not d.fields["api_key"].text()
        assert not d.model_picker.count() and not d.fields["model"].text()
        assert d.status.text() == ui.tr(
            "API address or protocol changed. Fetch the model list again or enter a model ID.")
        assert not d.apply_button.isEnabled()
        assert len(seen) == 1 and not d.session.model
        if change == "origin":
            # The certificate is deliberately issued only for 127.0.0.1.
            return

        if change == "protocol":
            steps.append((200, {"models": [{"name": "models/new-model",
                                           "supportedGenerationMethods": ["generateContent"]}]}))
            path, header = "/gateway/models", "x-goog-api-key"
        else:
            steps.append((200, {"data": [{"id": "new-model"}]}))
            path, header = "/different-gateway/models", "authorization"
        d.fetch_button.click()
        wait_done(d)
        assert len(seen) == 2 and seen[-1][0] == path and header in seen[-1][1]
        assert d.model_picker.count() == 1 and d.model_picker.itemText(0) == "new-model"
        assert not d.apply_button.isEnabled()
        d.model_picker.activated.emit(0)
        d.apply_button.click()
        assert d.session.model == "new-model" and len(seen) == 2
    finally:
        d.reject()
        d.deleteLater()


def test_manual_model_override_survives_route_change_without_showing_old_selection(fixture):
    base, steps, seen = fixture
    d = setup_dialog(base + "/gateway")
    try:
        steps.append((200, {"data": [{"id": "vendor/fetched"}]}))
        d.fetch_button.click()
        wait_done(d)
        d.model_picker.setCurrentIndex(0)
        d.model_picker.activated.emit(0)
        d.fields["model"].setText("vendor/manual")
        assert d.model_picker.currentIndex() == -1
        d.fields["base_url"].setText(base + "/different-gateway")
        assert d.fields["model"].text() == "vendor/manual" and d.apply_button.isEnabled()
        assert len(seen) == 1 and not d.session.model
    finally:
        d.reject()
        d.deleteLater()


@pytest.mark.parametrize('tls_pair', ['wrong-host', 'untrusted'], indirect=True)
def test_discovery_rejects_bad_tls_before_sending_key(fixture, tls_pair, monkeypatch):
    from PySide6.QtNetwork import QNetworkReply
    base, steps, seen = fixture
    failures = []
    worker = ui.ModelListFetch

    def observe(*args):
        job = worker(*args)
        job._manager.finished.connect(lambda reply: failures.append(reply.error()))
        return job

    monkeypatch.setattr(ui, 'ModelListFetch', observe)
    d = setup_dialog(base)
    try:
        steps.append((200, {'data': [{'id': 'untrusted'}]}))
        d.fetch_button.click()
        wait_done(d)
        assert failures == [QNetworkReply.NetworkError.SslHandshakeFailedError]
        assert seen == [] and len(steps) == 1
        assert not d.model_picker.count() and not d.fields['model'].text()
        assert KEY not in d.status.text() and not d.apply_button.isEnabled()
    finally:
        d.reject()
        d.deleteLater()


@pytest.mark.parametrize('protocol', ['gemini'])
def test_authenticated_partial_list_does_not_cross_key_versions(fixture, protocol):
    base, steps, seen = fixture
    dialog = setup_dialog(base, protocol)
    replacement = 'fixture-new-credential'
    header = 'x-goog-api-key'

    def page(name):
        return {'models': [{'name': 'models/' + name}], 'nextPageToken': 'same'}

    try:
        steps.extend([(200, page('one')), (200, page('two'))])
        dialog.fetch_button.click()
        wait_done(dialog)
        assert [dialog.model_picker.itemText(i) for i in range(2)] == ['one', 'two']
        assert 'pagination loop' in dialog.model_picker.accessibleDescription().lower()
        dialog.model_picker.activated.emit(1)
        assert dialog.fields['model'].text() == 'two'
        dialog.fields['api_key'].setText(replacement)
        assert dialog.model_picker.isHidden() and not dialog.model_picker.count()
        assert not dialog.model_picker.accessibleDescription() and dialog.catalog_notice.isHidden()
        assert 'unverified' in dialog.status.text() and dialog.fields['model'].text() == 'two'
        assert not dialog.session.model
        steps.extend([(200, page('other')), (401, {'error': replacement})])
        dialog.fetch_button.click()
        wait_done(dialog)
        assert '401' in dialog.status.text() and replacement not in dialog.status.text()
        assert not dialog.model_picker.count() and dialog.catalog_notice.isHidden()
        assert len(seen) == 4
        assert all(headers.get(header) == (KEY if i < 2 else replacement)
                   and 'authorization' not in headers and 'cookie' not in headers
                   and KEY not in path and replacement not in path
                   for i, (path, headers) in enumerate(seen))
        dialog.fields['provider_name'].setText('different')
        assert not dialog.fields['model'].text() and not dialog.apply_button.isEnabled()
    finally:
        dialog.reject()
        dialog.deleteLater()
