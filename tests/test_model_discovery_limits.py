"""Discovery limits with Qt requests and deterministic in-memory network replies."""
import json

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QApplication

from lumen import ui_api_model_list as transport
from lumen.api_model_list import MAX_BYTES, MAX_MODELS, MAX_PAGES, plan_model_list

BASE = 'https://catalog.invalid:8644/front'
KEY = 'catalog-unit-fixture'
PROTOCOLS = ('anthropic', 'gemini')


@pytest.fixture(scope='module', autouse=True)
def _app():
    return QApplication.instance() or QApplication([])


def _page(protocol, names=(), cursor=None):
    if protocol == 'gemini':
        body = {'models': [{'name': 'models/' + n} for n in names]}
        if cursor is not None:
            body['nextPageToken'] = cursor
    else:
        body = {'data': [{'id': n} for n in names], 'has_more': cursor is not None}
        if cursor is not None:
            body['last_id'] = cursor
    return body


class _Reply(QObject):
    readyRead = Signal()
    finished = Signal()

    def __init__(self, request):
        super().__init__()
        self.request = request
        self.pending = bytearray()
        self.status = 200
        self.failure = QNetworkReply.NetworkError.NoError
        self.aborted = False

    def setReadBufferSize(self, size):
        self.buffer_size = size

    def attribute(self, attr):
        if attr == QNetworkRequest.Attribute.HttpStatusCodeAttribute:
            return self.status
        return self.request.attribute(attr)

    def error(self):
        return self.failure

    def read(self, count):
        chunk = bytes(self.pending[:count])
        del self.pending[:count]
        return chunk

    def abort(self):
        self.aborted = True
        self.finished.emit()  # Qt may notify synchronously during cancellation.

    def send(self, payload, status=200, *, network_error=QNetworkReply.NetworkError.NoError):
        self.status, self.failure = status, network_error
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        for start in range(0, len(raw), self.buffer_size):
            self.pending.extend(raw[start:start + self.buffer_size])
            self.readyRead.emit()
            if self.aborted:
                break
        self.finished.emit()


class _Fetch:
    """No QNetworkAccessManager is constructed. Only this GET sink is injected."""
    def __init__(self, protocol):
        self.replies, self.results = [], []
        self.protocol = protocol
        plan = plan_model_list(BASE, KEY, protocol)
        self.worker = transport.ModelListFetch(plan, BASE, KEY, manager=self)
        self.worker.completed.connect(lambda names, code: self.results.append((names, code)))
        self.worker.start()

    def get(self, request):
        reply = _Reply(request)
        self.replies.append(reply)
        return reply

    def page(self, names=(), cursor=None):
        self.replies[-1].send(_page(self.protocol, names, cursor))

    def expect(self, count, names=(), code=''):
        assert len(self.replies) == count
        assert self.results == [(list(names), code)]
        assert not self.worker._deadline.isActive()


@pytest.mark.parametrize('protocol', PROTOCOLS)
@pytest.mark.parametrize('mode', ['same-first', 'later-cycle', 'empty', 'empty-final'])
def test_loop_preserves_exact_union_of_valid_pages(protocol, mode):
    query = _Fetch(protocol)
    some = mode != 'empty'
    query.page(['z', 'Alpha', 'z'] if some else [], 'A')
    if mode == 'later-cycle':
        query.page([], 'B')
        query.page(['Alpha', 'b'], 'C')
        query.page(['z', 'a'], 'B')
        query.expect(4, ['a', 'Alpha', 'b', 'z'], 'loop')
    else:
        query.page(['z', 'Alpha', 'z'] if mode == 'same-first' else [], 'A')
        query.expect(2, ['Alpha', 'z'] if some else [], 'loop' if some else 'incomplete')


@pytest.mark.parametrize('protocol', PROTOCOLS)
@pytest.mark.parametrize('mode', ['complete', 'more', 'empty', 'bad', 'over'])
def test_last_permitted_page_is_parsed_before_deciding_outcome(protocol, mode):
    assert MAX_PAGES == 8
    query = _Fetch(protocol)
    for i in range(MAX_PAGES-1):
        query.page(['one'] if mode != 'empty' else [], f't{i}')
        assert not query.results and len(query.replies) == i+2
    if mode == 'bad':
        query.page(['two'], 'bad\ncursor')
        query.expect(8, code='format')
    elif mode == 'over':
        query.replies[-1].send(b' ' * (MAX_BYTES+1))
        query.expect(8, code='large')
    elif mode == 'empty':
        query.page([], 'more')
        query.expect(8, code='incomplete')
    else:
        query.page(['two'], None if mode == 'complete' else 'more')
        query.expect(8, ['one', 'two'], '' if mode == 'complete' else 'page_limit')


@pytest.mark.parametrize('protocol', PROTOCOLS)
def test_empty_intermediate_pages_are_not_end_markers(protocol):
    query = _Fetch(protocol)
    query.page([], 'A' * 1024)
    query.page(['Z', 'a', 'A', 'Z'], 'B')
    query.page([], 'C')
    query.page(['a', 'z'], '' if protocol == 'gemini' else None)
    query.expect(4, ['A', 'a', 'Z', 'z'])


def test_only_selectable_ids_are_retained_even_on_loop():
    query = _Fetch('gemini')
    query.page(['a', 'a'], 'A')
    query.replies[-1].send({
        'models': [{'name': 'models/b'}, {'name': 'models/' + KEY},
                   {'name': 'models/embedding', 'supportedGenerationMethods': ['embedContent']},
                   {'name': 'models/\u202ebad'}, {'name': 'models/a'}],
        'nextPageToken': 'A',
    })
    query.expect(2, ['a', 'b'], 'loop')


@pytest.mark.parametrize('protocol', PROTOCOLS)
@pytest.mark.parametrize('extra', [0, 1])
def test_chunked_size_limit_applies_per_page(protocol, extra):
    assert MAX_BYTES == 2 * 1024 * 1024
    query = _Fetch(protocol)
    for name, size in [('a', MAX_BYTES), ('b', MAX_BYTES + extra)]:
        body = json.dumps(_page(protocol, [name], 'A' if name == 'a' else None)).encode()
        reply = query.replies[-1]
        assert 0 < reply.buffer_size <= 64 * 1024
        reply.send(body.ljust(size))
    query.expect(2, [] if extra else ['a', 'b'], 'large' if extra else '')


@pytest.mark.parametrize('extra', [0, 1])
def test_unique_model_budget_is_cumulative_and_checked_before_loop(extra):
    assert MAX_MODELS == 4000
    query = _Fetch('anthropic')
    names = [f'm{i:04}' for i in range(MAX_MODELS + extra)]
    query.page(names[:2000], 'A')
    query.page(names[1999:], 'A')
    query.expect(2, [] if extra else names, 'large' if extra else 'loop')


def test_raw_row_limit_cannot_be_evaded_by_duplicates():
    query = _Fetch('gemini')
    query.page(['a'], 'A')
    query.page(['a'] * (MAX_MODELS + 1), 'A')
    query.expect(2, code='large')


@pytest.mark.parametrize('status,code', [
    (401, 'auth'), (403, 'forbidden'), (301, 'redirect'), (302, 'redirect'),
    (307, 'redirect'), (308, 'redirect'), (404, 'unsupported'), (405, 'unsupported'),
    (429, 'busy'), (500, 'network'),
])
def test_http_error_after_first_page_never_falls_back_or_publishes(status, code):
    query = _Fetch('anthropic')
    query.page(['first'], 'A')
    query.replies[-1].send(_page('anthropic', ['late'], 'A'), status)
    query.expect(2, code=code)


def test_network_error_on_200_rejects_whole_batch():
    query = _Fetch('gemini')
    query.page(['first'], 'A')
    query.replies[-1].send(_page('gemini', ['late'], 'A'),
                           network_error=QNetworkReply.NetworkError.SslHandshakeFailedError)
    query.expect(2, code='network')


@pytest.mark.parametrize('body', [
    b'[', b'\xff', b'[]', b'{"data": []}garbage',
    b'{"data":[],"data":[{"id":"late"}]}',
    b'{"data":[{"id":"one","id":"two"}]}',
    b'{"data":[{"id":"one","n":NaN}]}',
    {'data': [{'id': 'late'}], 'error': {'message': KEY}},
    {'data': [{'id': 'late'}], 'models': [{'id': 'other'}]},
    {'data': [], 'has_more': True}, {'data': [], 'has_more': True, 'last_id': ''},
], ids=['truncated', 'encoding', 'root-list', 'trailing', 'duplicate-root',
        'duplicate-id', 'nonfinite', 'error-object', 'ambiguous', 'missing-next', 'empty-next'])
def test_invalid_payload_on_later_page_discards_prior_success(body):
    query = _Fetch('anthropic')
    query.page(['first'], 'A')
    query.replies[-1].send(body)
    query.expect(2, code='format')


@pytest.mark.parametrize('value', [0, 1, None, 'true', 'false', [], {}])
def test_has_more_requires_actual_boolean(value):
    query = _Fetch('anthropic')
    query.page(['first'], 'A')
    query.replies[-1].send({'data': [{'id': 'other'}], 'has_more': value, 'last_id': 'A'})
    query.expect(2, code='format')


@pytest.mark.parametrize('protocol', PROTOCOLS)
@pytest.mark.parametrize('cursor', [
    'A' * 1025, ' ', 'A B', 'A\n', '\tA', 'A\x00', 'A\x7f', 'A\u200b', 'A中',
    'prefix-' + KEY + '-suffix', 1, False, {}, [],
], ids=['overlong', 'space', 'contains-space', 'newline', 'tab', 'nul', 'del',
        'invisible', 'non-ascii', 'secret', 'number', 'boolean', 'object', 'array'])
def test_untrusted_cursor_never_becomes_a_request_or_partial_success(protocol, cursor):
    query = _Fetch(protocol)
    query.page(['first'], 'A')
    query.page(['late'], cursor)
    query.expect(2, code='format')


@pytest.mark.parametrize('protocol', [*PROTOCOLS, 'openai'])
@pytest.mark.parametrize('status', [404, 405])
def test_only_initial_unsupported_path_can_fall_back_and_credentials_stay_bound(protocol, status):
    query = _Fetch(protocol)
    query.replies[-1].send({}, status)
    version = 'v1beta' if protocol == 'gemini' else 'v1'
    fallback = f'{BASE}/{version}/models'
    expected = [BASE + '/models', fallback]
    if protocol != 'openai':
        query.page(['first'], 'https://other.invalid/x?y=1&z=2+%#')
        parameter = 'pageToken' if protocol == 'gemini' else 'after_id'
        expected.append(f'{fallback}?{parameter}=https%3A%2F%2Fother.invalid%2Fx%3Fy%3D1%26z%3D2%2B%25%23')
    query.page(['last'])
    query.expect(len(expected), ['last'] if protocol == 'openai' else ['first', 'last'])
    policies = QNetworkRequest
    attr = policies.Attribute
    headers = {
        'anthropic': {'x-api-key': KEY, 'anthropic-version': '2023-06-01'},
        'gemini': {'x-goog-api-key': KEY},
        'openai': {'authorization': 'Bearer ' + KEY},
    }[protocol]
    for reply, expected_url in zip(query.replies, expected):
        request = reply.request
        assert bytes(request.url().toEncoded()).decode('ascii') == expected_url
        assert request.attribute(attr.RedirectPolicyAttribute) == policies.RedirectPolicy.ManualRedirectPolicy
        assert request.attribute(attr.CacheLoadControlAttribute) == policies.CacheLoadControl.AlwaysNetwork
        assert not request.attribute(attr.CacheSaveControlAttribute)
        for control in [attr.AuthenticationReuseAttribute, attr.CookieLoadControlAttribute,
                        attr.CookieSaveControlAttribute]:
            assert request.attribute(control) == policies.LoadControl.Manual
        actual = {}
        for name in request.rawHeaderList():
            key = bytes(name).decode('ascii')
            try:
                value = request.rawHeader(key)
            except TypeError:  # Older Qt bindings take bytes.
                value = request.rawHeader(bytes(name))
            actual[key.lower()] = bytes(value).decode('ascii')
        assert actual.pop('user-agent').startswith('CutCat-Model-Discovery/')
        assert actual == {'accept': 'application/json', **headers}


@pytest.mark.parametrize('action', ['cancel', 'timeout', 'complete'])
def test_disposed_reply_signals_and_timer_cannot_publish_twice(action):
    query = _Fetch('gemini')
    worker = query.worker
    assert worker._deadline.isSingleShot() and worker._deadline.interval() == 15000
    query.page(['first'], 'A')
    old, active = query.replies
    old.send(_page('gemini', ['stale'], 'A'))
    assert not query.results
    if action == 'cancel':
        worker.cancel()
    elif action == 'timeout':
        worker._deadline.timeout.emit()
    else:
        query.page(['last'])
    assert active.aborted == (action != 'complete')
    assert not worker._deadline.isActive() and worker._reply is None
    assert not worker._key and worker._plan is None and not worker._body
    active.send(_page('gemini', ['stale'], 'A'))
    worker._deadline.timeout.emit()
    if action == 'cancel':
        assert len(query.replies) == 2 and not query.results
    elif action == 'timeout':
        query.expect(2, code='timeout')
    else:
        query.expect(2, ['first', 'last'])


@pytest.mark.parametrize('expired', ['receiving', 'parsing', 'continuation'])
def test_wall_clock_deadline_has_priority_over_success_or_loop(monkeypatch, expired):
    # A single event-loop turn can include the final read and all parsing before
    # Qt delivers its queued timeout signal. Pagination must not reset the budget.
    clock = [100.0]
    monkeypatch.setattr(transport, 'monotonic', lambda: clock[0], raising=False)
    query = _Fetch('anthropic')
    clock[0] = 114.0
    query.page(['first'], 'A')
    assert len(query.replies) == 2 and not query.results
    parse = transport.parse_model_page

    def delayed_parse(*args, **kwargs):
        parsed = parse(*args, **kwargs)
        clock[0] = 115.001
        return parsed

    if expired == 'receiving':
        clock[0] = 115.001
    else:
        monkeypatch.setattr(transport, 'parse_model_page', delayed_parse)
    query.page(['late'], {'receiving': None, 'parsing': 'A', 'continuation': 'B'}[expired])
    query.expect(2, code='timeout')


@pytest.mark.parametrize('field', [
    'base_instructions', 'model_messages', 'shell_type', 'apply_patch_tool_type',
])
@pytest.mark.parametrize('collection', ['data', 'models'])
@pytest.mark.parametrize('location', ['row', 'root'])
def test_execution_manifest_is_not_a_catalog_even_after_good_rows(collection, field, location):
    query = _Fetch('gemini')
    query.page(['first'], 'A')
    row = {'slug' if collection == 'models' else 'id': 'manifest'}
    page = {collection: [{'id': 'ordinary'}, row], 'nextPageToken': 'A'}
    target = row if location == 'row' else page
    target[field] = 'inert-fixture'
    query.replies[-1].send(page)
    query.expect(2, code='format')


def test_gateway_slug_and_advertised_reasoning_levels_alone_are_not_instructions():
    query = _Fetch('openai')
    query.replies[-1].send({'models': [
        {'slug': 'vendor/code-model'},
        {'slug': 'vendor/reasoner', 'supported_reasoning_levels': ['low', 'high']},
    ]})
    query.expect(1, ['vendor/code-model', 'vendor/reasoner'])


@pytest.mark.parametrize('protocol', ['openai', *PROTOCOLS])
def test_never_truncate_or_normalize_ids_to_fit_qlineedit(protocol):
    # U+20000 occupies two UTF-16 code units in QLineEdit. A valid ID and its
    # too-long neighbour share 256 units, but only the former is selectable.
    exact = 'a' * 254 + '\U00020000'
    long = 'b' * 255 + '\U00020000'
    query = _Fetch(protocol)
    query.page([exact, exact + 'x', long, 'c' * 257, ' padded', 'padded ', 'd'])
    query.expect(1, [exact, 'd'])


@pytest.mark.parametrize('protocol', PROTOCOLS)
def test_http_partial_content_cannot_close_loop(protocol):
    query = _Fetch(protocol)
    query.page(['first'], 'A')
    query.replies[-1].send(_page(protocol, ['late'], 'A'), 206)
    query.expect(2, code='network')


def test_null_gemini_cursor_is_not_an_empty_terminal_string():
    query = _Fetch('gemini')
    query.page(['first'], 'A')
    query.replies[-1].send({'models': [{'name': 'models/late'}], 'nextPageToken': None})
    query.expect(2, code='format')


@pytest.mark.parametrize('protocol,advertised', [
    ('openai', 'anthropic'), ('openai', 'gemini'),
    ('anthropic', 'gemini'), ('gemini', 'anthropic'),
])
def test_pagination_cannot_switch_protocol(protocol, advertised):
    query = _Fetch(protocol)
    if protocol != 'openai':
        query.page(['first'], 'A')
    query.replies[-1].send(_page(advertised, ['late'], 'A'))
    query.expect(1 if protocol == 'openai' else 2, code='format')


@pytest.mark.parametrize('protocol', PROTOCOLS)
def test_competing_pagination_hints_in_one_response_are_rejected(protocol):
    query = _Fetch(protocol)
    query.page(['first'], 'A')
    body = _page(protocol, ['late'])
    body.update(has_more=True, last_id='A', nextPageToken='A')
    query.replies[-1].send(body)
    query.expect(2, code='format')


@pytest.mark.parametrize('error', [{'success': False}, {'object': 'error'}])
def test_explicit_failure_must_not_publish_an_otherwise_good_page(error):
    query = _Fetch('gemini')
    query.page(['first'], 'A')
    query.replies[-1].send({**_page('gemini', ['late'], 'A'), **error})
    query.expect(2, code='format')


@pytest.mark.parametrize('status', [404, 405])
@pytest.mark.parametrize('failure', ['SslHandshakeFailedError', 'RemoteHostClosedError',
                                    'OperationCanceledError', 'ProxyConnectionClosedError'])
def test_transport_failure_is_not_evidence_for_a_path_fallback(status, failure):
    query = _Fetch('gemini')
    query.replies[-1].send({}, status, network_error=getattr(QNetworkReply.NetworkError, failure))
    query.expect(1, code='network')


@pytest.mark.parametrize('prefix,code', [
    (b'\xef\xbb\xbf', ''), (b'\xef\xbb\xbf\xef\xbb\xbf', 'format'), (b'\xfe\xff', 'format')
])
def test_single_utf8_bom_gateway_compatibility(prefix, code):
    query = _Fetch('openai')
    query.replies[-1].send(prefix + b'{"data":[{"id":"gateway"}]}')
    query.expect(1, [] if code else ['gateway'], code)
