"""A single bounded text or image provider call for the optional movie planner.

Only the caller-supplied, sanitized planning prompt and selected model leave
the device (plus protocol metadata and the key in its authentication header).
No redirects, retries, full media, file uploads, diagnostics or persistence.
Optional JPEG samples are supplied only by the explicitly confirmed visual UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import base64
import http.client
import json
import re
import socket
import ssl
import threading
from .movie_tools import MovieToolSpec, normalize_tool_result
from .movie_model_plan import _object_no_duplicates
import time
from urllib.parse import quote, urlsplit

from .api_model_list import ModelListError, plan_model_list
from .api_settings import ApiSettingsSession, ApiSettingsValidationError, validated_session

_MAX_PROMPT_BYTES = 48 * 1024
_MAX_RESPONSE_BYTES = 512 * 1024
_MAX_OUTPUT_BYTES = 48 * 1024
_MAX_OUTPUT_TOKENS = 2048
_TIMEOUT_SECONDS = 40
_WAIT_SLICE = .05
_IN_FLIGHT = threading.BoundedSemaphore(2)


class MoviePlanApiError(RuntimeError):
    """Static error code for the UI, safe to display without response text."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, repr=False)
class _Request:
    host: str
    port: int | None
    path: str
    protocol: str
    headers: dict[str, str] = field(repr=False)
    body: bytes = field(repr=False)
    key: str = field(repr=False)
    tool: MovieToolSpec | None = field(default=None, repr=False)
    local_http: bool = False


def _prepare(session, prompt, images=(), tool=None, *, agent_tools=(), agent_context=''):
    """Share validated destinations, authentication and image limits with Agent."""
    if agent_tools and (tool is not None or len(agent_context.encode('utf-8')) > _MAX_PROMPT_BYTES):
        raise MoviePlanApiError('invalid_prompt')
    if tool is not None and (
        not isinstance(tool, MovieToolSpec) or tool.stage not in ('route','visual','speech')
        or not isinstance(tool.context,str) or len(tool.context.encode('utf-8'))>16*1024
        or (tool.stage=='route' and tool.context)
        or (tool.stage=='visual') != bool(images)
    ):
        raise MoviePlanApiError('invalid_prompt')
    if not isinstance(session, ApiSettingsSession):
        raise MoviePlanApiError('invalid_configuration')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT_BYTES:
        raise MoviePlanApiError('invalid_prompt')
    try:
        size = len(prompt.encode('utf-8'))
    except UnicodeEncodeError:
        raise MoviePlanApiError('invalid_prompt') from None
    if size > _MAX_PROMPT_BYTES:
        raise MoviePlanApiError('invalid_prompt')
    if (not isinstance(images, tuple) or len(images) > 40 or
            any(type(img) is not bytes or not 4 <= len(img) <= 128*1024
                or not img.startswith(b'\xff\xd8') or not img.endswith(b'\xff\xd9') for img in images)
            or sum(map(len,images)) > 1536*1024):
        raise MoviePlanApiError('invalid_prompt')
    picture_data = [base64.b64encode(img).decode('ascii') for img in images]
    try:
        s = validated_session(session.provider_name, session.base_url, session.model,
                              session.api_key, session.protocol)
        discovery = plan_model_list(s.base_url, s.api_key, s.protocol)
    except (ApiSettingsValidationError, ModelListError):
        raise MoviePlanApiError('invalid_configuration') from None
    parts = urlsplit(discovery.urls[0])
    local_http = parts.scheme == 'http' and parts.hostname in ('127.0.0.1', '::1') and parts.port and not s.api_key
    if parts.scheme != 'https' and not local_http:
        raise MoviePlanApiError('invalid_configuration')
    prefix = parts.path.removesuffix('/models')
    headers = dict(discovery.headers, **{
        'Content-Type': 'application/json; charset=utf-8',
        'Accept-Encoding': 'identity',
        'Connection': 'close',
        'User-Agent': 'CutCat-Movie-Planner/1.0',
    })
    model_name = s.model
    if s.api_key and any(s.api_key in item for item in (model_name, prompt, s.base_url, tool.context if tool else agent_context)):
        raise MoviePlanApiError('invalid_prompt')
    protocol = discovery.protocol
    content = prompt
    if images:
        if protocol == 'anthropic':
            visual = [{'type':'image','source':{'type':'base64','media_type':'image/jpeg','data':x}}
                      for x in picture_data]
        else:
            visual = [{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+x}}
                      for x in picture_data]
        content = [{'type':'text','text':prompt},*visual]
    messages = [{'role': 'user', 'content': content}]
    if protocol == 'anthropic':
        path = prefix + '/messages'
        data = {'model': model_name, 'messages': messages, 'max_tokens': _MAX_OUTPUT_TOKENS}
    elif protocol == 'gemini':
        model_name = model_name.removeprefix('models/')
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,254}', model_name):
            raise MoviePlanApiError('invalid_configuration')
        path = prefix + '/models/' + quote(model_name, safe='') + ':generateContent'
        inline = [{'inline_data':{'mime_type':'image/jpeg','data':x}} for x in picture_data]
        data = {'contents': [{'role': 'user', 'parts': [{'text': prompt},*inline]}],
                'generationConfig': {'maxOutputTokens': _MAX_OUTPUT_TOKENS}}
    else:
        path = prefix + '/chat/completions'
        budget_name = 'max_completion_tokens' if parts.hostname == 'api.openai.com' else 'max_tokens'
        data = {'model': model_name, 'messages': messages, 'stream': False,
                budget_name: _MAX_OUTPUT_TOKENS}
    if tool is not None or agent_tools:
        definitions = tool.definitions if tool else agent_tools
        context = tool.context if tool else agent_context
        if protocol == 'anthropic':
            data['tools'] = [{'name':n,'description':desc,'input_schema':schema}
                             for n,desc,schema in definitions]
            if tool:
                data['tool_choice'] = {'type':'any','disable_parallel_tool_use':True}
            if context:
                data['system'] = context
        elif protocol == 'gemini':
            data['tools'] = [{'functionDeclarations':[
                {'name':n,'description':desc,'parametersJsonSchema':schema}
                for n,desc,schema in definitions]}]
            if tool:
                data['toolConfig'] = {'functionCallingConfig':{'mode':'ANY'}}
            if context:
                data['systemInstruction'] = {'parts':[{'text':context}]}
        else:
            data['tools'] = [{'type':'function','function':{'name':n,'description':desc,'parameters':schema}}
                             for n,desc,schema in definitions]
            if tool:
                data['tool_choice'] = 'required'
            if context:
                data['messages'].insert(0,{'role':'system','content':context})
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(encoded) > (2304*1024 if images else 2*_MAX_PROMPT_BYTES):
        raise MoviePlanApiError('invalid_prompt')
    return _Request(parts.hostname, parts.port, path, protocol, headers, encoded, s.api_key, tool, local_http)


def _status_code(status):
    if 300 <= status < 400:
        return 'redirect'
    return {401: 'auth', 403: 'forbidden', 429: 'rate_limited'}.get(status, 'http')


def _text_blocks(blocks, protocol):
    if not isinstance(blocks, list):
        raise MoviePlanApiError('bad_response')
    output = []
    for part in blocks:
        if not isinstance(part, dict):
            raise MoviePlanApiError('bad_response')
        if protocol == 'gemini':
            if ('functionCall' in part or 'executableCode' in part or 'fileData' in part
                    or 'inlineData' in part or 'codeExecutionResult' in part):
                raise MoviePlanApiError('bad_response')
            if part.get('thought') is True:
                continue
        elif part.get('type') not in ('text',):
            if protocol == 'anthropic' and part.get('type') in ('thinking', 'redacted_thinking'):
                continue
            raise MoviePlanApiError('bad_response')
        text = part.get('text')
        if not isinstance(text, str):
            raise MoviePlanApiError('bad_response')
        output.append(text)
    return ''.join(output)


def _extract_tool_calls(reply, request):
    calls = []
    if request.protocol == 'anthropic':
        if reply.get('stop_reason') != 'tool_use':
            raise ValueError()
        for part in reply['content']:
            if part.get('type') == 'tool_use':
                calls.append((part['name'],part['input']))
            elif part.get('type') not in ('text','thinking','redacted_thinking'):
                raise ValueError()
    elif request.protocol == 'gemini':
        candidate, = reply['candidates']
        if candidate.get('finishReason') not in (None,'STOP'):
            raise ValueError()
        for part in candidate['content']['parts']:
            item=part.get('functionCall')
            if item is not None:
                calls.append((item['name'],item.get('args',{})))
            elif 'text' not in part:
                raise ValueError()
    else:
        choice, = reply['choices']
        if choice.get('finish_reason') not in ('tool_calls','stop'):
            raise ValueError()
        msg=choice['message']
        if msg.get('refusal') or msg.get('function_call'):
            raise ValueError()
        for call in msg['tool_calls']:
            if call.get('type') != 'function':
                raise ValueError()
            calls.append((call['function']['name'],call['function']['arguments']))
    return calls


def _extract(raw, request):
    try:
        parsed = json.loads(raw,object_pairs_hook=_object_no_duplicates) if request.tool else json.loads(raw)
        if not isinstance(parsed, dict) or parsed.get('error'):
            raise MoviePlanApiError('bad_response')
        if request.tool is not None:
            try:
                return normalize_tool_result(request.tool, _extract_tool_calls(parsed, request))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
                raise MoviePlanApiError('tool_response') from None
        protocol = request.protocol
        if protocol == 'anthropic':
            if parsed.get('stop_reason') not in (None, 'end_turn', 'stop_sequence'):
                raise MoviePlanApiError('bad_response')
            text = _text_blocks(parsed['content'], protocol)
        elif protocol == 'gemini':
            choice = parsed['candidates'][0]
            if choice.get('finishReason') not in (None, 'STOP'):
                raise MoviePlanApiError('bad_response')
            text = _text_blocks(choice['content']['parts'], protocol)
        else:
            choice = parsed['choices'][0]
            if choice.get('finish_reason') not in (None, 'stop'):
                raise MoviePlanApiError('bad_response')
            message = choice['message']
            if message.get('refusal') or message.get('tool_calls') or message.get('function_call'):
                raise MoviePlanApiError('bad_response')
            text = message['content']
            if isinstance(text, list):
                text = _text_blocks(text, protocol)
        if not isinstance(text, str) or not text.strip() or (request.key and request.key in text):
            raise MoviePlanApiError('bad_response')
        if len(text.encode('utf-8')) > _MAX_OUTPUT_BYTES:
            raise MoviePlanApiError('too_large')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        raise MoviePlanApiError('bad_response') from None
    return text


def _tls_context():
    # Unlike ssl.create_default_context(), this deliberately does not opt
    # into writing TLS session secrets when SSLKEYLOGFILE is in the environment.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    return context


class _Job:
    def __init__(self, request, deadline, client_cancel, extract=_extract):
        self.extract = extract
        self.request = request
        self.deadline = deadline
        self.client_cancel = client_cancel
        self.done = threading.Event()
        self.stopped = threading.Event()
        self.result = None
        self.error = 'network'
        self.connection = None
        self.socket = None

    def check(self):
        if self.stopped.is_set() or self.client_cancel():
            raise MoviePlanApiError('cancelled')
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise MoviePlanApiError('timeout')
        return remaining

    def abort(self):
        self.stopped.set()
        # HTTPConnection may detach its socket on Connection: close after
        # reading response headers; retain the original socket to wake read().
        sock = self.socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def run(self):
        try:
            self.result = self._run()
            self.error = ''
        except MoviePlanApiError as exc:
            self.error = exc.code
        except TimeoutError:
            self.error = 'timeout'
        except Exception:
            self.error = 'network'
        finally:
            if self.connection is not None:
                self.connection.close()
            self.connection = self.socket = None
            self.request = None
            self.client_cancel = lambda: False
            _IN_FLIGHT.release()
            self.done.set()

    def _run(self):
        request = self.request
        if request.local_http:
            if request.key or request.host not in ('127.0.0.1', '::1') or not request.port:
                raise MoviePlanApiError('invalid_configuration')
            self.connection = http.client.HTTPConnection(request.host, request.port, timeout=self.check())
        else:
            self.connection = http.client.HTTPSConnection(request.host, request.port,
                                                            timeout=self.check(), context=_tls_context())
        # Default certificate and host verification remain enabled. Connect
        # separately so cancellation during DNS/TLS never sends the prompt.
        self.connection.connect()
        self.socket = self.connection.sock
        self.socket.settimeout(self.check())
        self.connection.request('POST', request.path, body=request.body, headers=request.headers)
        self.socket.settimeout(self.check())
        with self.connection.getresponse() as response:
            if not 200 <= response.status < 300:
                raise MoviePlanApiError(_status_code(response.status))
            if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
                raise MoviePlanApiError('bad_response')
            if response.length is not None and response.length > _MAX_RESPONSE_BYTES:
                raise MoviePlanApiError('too_large')
            data = bytearray()
            while True:
                self.check()
                chunk = response.read1(min(16384, _MAX_RESPONSE_BYTES + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > _MAX_RESPONSE_BYTES:
                    raise MoviePlanApiError('too_large')
            return self.extract(bytes(data), request)


def generate_movie_plan(session: ApiSettingsSession, prompt: str, *, cancel=None, images=(), tool=None) -> str:
    """Return provider text (not a validated plan); call from a UI worker.

    The optional cancellation callback must be thread-safe.
    Cancel before sending avoids transmission. Cancel after sending stops
    waiting and interrupts transfer, but cannot undo a provider's processing
    or charges for a request it has already received.
    """
    check_cancel = (lambda: False) if cancel is None else (
        cancel if callable(cancel) else cancel.is_set)
    if check_cancel():
        raise MoviePlanApiError('cancelled')
    request = _prepare(session, prompt, images, tool)
    return _exchange(request, check_cancel)


def _exchange(request, check_cancel, extract=_extract):
    """One bounded POST. Parsing never runs on the Qt thread."""
    if check_cancel():
        raise MoviePlanApiError('cancelled')
    if not _IN_FLIGHT.acquire(blocking=False):
        raise MoviePlanApiError('network')
    job = _Job(request, time.monotonic() + _TIMEOUT_SECONDS, check_cancel, extract)
    try:
        threading.Thread(target=job.run, name='CutCatMovieApi', daemon=True).start()
    except RuntimeError:
        _IN_FLIGHT.release()
        raise MoviePlanApiError('network') from None
    while True:
        try:
            if check_cancel():
                raise MoviePlanApiError('cancelled')
            wait = min(_WAIT_SLICE, job.check())
            if job.done.wait(wait):
                if check_cancel():
                    raise MoviePlanApiError('cancelled')
                job.check()
                break
        except BaseException:
            job.abort()
            raise
    if job.error:
        raise MoviePlanApiError(job.error)
    return job.result

