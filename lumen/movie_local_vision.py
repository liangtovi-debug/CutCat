"""Explicit, per-edit loopback vision transport. No discovery, redirects or retries.

One connection carries a random synthetic chart, then the reviewed pictures.
A successful challenge is evidence of image handling, not server identity,
local inference, transfer privacy or whether the server forwards requests.
"""
from __future__ import annotations

from dataclasses import dataclass
import http.client
from io import BytesIO
import json
import re
import secrets
import socket
import threading
import time

from PIL import Image

from .api_settings import ApiSettingsSession
from .movie_model_plan import _object_no_duplicates, reviewed_sample_map
from .movie_plan_api import _prepare, MoviePlanApiError
from .movie_tools import MovieToolSpec, normalize_tool_result


_CONFIG = 'Use http://127.0.0.1:PORT/v1 or http://[::1]:PORT/v1 and enter the exact local model ID.'
_INPUT = 'Review the request and sampled pictures before trying again.'
_CHART = 'The local model failed the image check. No project pictures were sent.'
_CONNECTION = 'The local vision server must keep the verified connection open.'
_SERVICE = 'The local vision server is unavailable or returned an invalid response.'
_PLAN = 'The local model returned an invalid editing plan.'
_TIMEOUT = 'The local vision request timed out.'
_CANCEL = 'The local vision request was cancelled.'
_TIMEOUT_SECONDS = 90
_SLOTS = threading.BoundedSemaphore(2)
_ENDPOINT = re.compile(r'http://(127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})/v1')
_COLORS = ('red', 'green', 'blue', 'yellow', 'cyan', 'magenta')
_CHECK_PROMPT = ('Identify the nine solid colors in this 3 by 3 picture, left to right, '
                 'top row first, then middle, then bottom. Colors may repeat. '
                 'Use only red, green, blue, yellow, cyan, magenta. '
                 'Return only a JSON object with a single key "colors" and a list of nine lowercase names.')


class LocalVisionError(ValueError):
    """Fixed UI text. Never include server output or user configuration."""


@dataclass(frozen=True, repr=False)
class LocalVisionSession:
    base_url: str
    model: str


def validated_local_vision(base_url, model):
    match = _ENDPOINT.fullmatch(base_url) if type(base_url) is str else None
    if (not match or int(match[2]) > 65535 or type(model) is not str or not 1 <= len(model) <= 128
            or any(not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', part) for part in model.split('/'))):
        raise LocalVisionError(_CONFIG)
    return LocalVisionSession(base_url, model)


def _chart():
    colors = [secrets.choice(_COLORS) for _ in range(9)]
    image = Image.new('RGB', (384, 384))
    for i, color in enumerate(colors):
        x, y = (i % 3) * 128, (i // 3) * 128
        image.paste('lime' if color == 'green' else color, (x, y, x+128, y+128))
    data = BytesIO()
    image.save(data, 'JPEG', quality=90)
    return data.getvalue(), colors


def _invalid_number(_):
    raise ValueError()


def _json(raw):
    return json.loads(raw, object_pairs_hook=_object_no_duplicates, parse_constant=_invalid_number)


def _review(request, images, tool):
    from .movie_visual_plan import MUSIC_SYNC, VISUAL_PACING
    if (type(request) is not str or not request.strip() or len(request) > 420
            or type(tool) is not MovieToolSpec or tool.stage != 'visual'
            or type(tool.context) is not str or len(tool.context) > 16384 or len(tool.context.encode()) > 16384
            or type(images) is not tuple or not 1 <= len(images) <= 40):
        raise ValueError()
    context = _json(tool.context)
    allowed = {'fps', 'candidates', 'sample_frames', 'images_per_candidate', 'candidate_fields',
               'pacing', 'music_sync', 'music_shot_limits', 'rhythm_evidence'}
    if (not isinstance(context, dict) or not set(context) <= allowed
            or context['candidate_fields'] != ['id','source','start_frame','end_frame_exclusive']
            or len(context['fps']) != 2 or any(type(n) is not int or n <= 0 for n in context['fps'])):
        raise ValueError()
    reviewed = reviewed_sample_map(context['candidates'], context['sample_frames'],
                                   context['images_per_candidate'])
    if (not reviewed or len(context['sample_frames']) != len(images)
            or any(not 1 <= row[1] <= 8 for row in context['candidates'])
            or context.get('pacing', VISUAL_PACING) != VISUAL_PACING
            or context.get('music_sync', MUSIC_SYNC) != MUSIC_SYNC
            or ('music_shot_limits' in context) != ('music_sync' in context)
            or type(context.get('music_shot_limits', [])) is not list
            or any(type(row) is not list or len(row) != 2 or any(type(n) is not int for n in row)
                   or not 1 <= row[0] <= 120 or not 0 <= row[1] <= len(reviewed)
                   for row in context.get('music_shot_limits', []))):
        raise ValueError()
    if 'rhythm_evidence' in context:
        from .movie_rhythm_evidence import validate_context
        validate_context(context, images)
    return reviewed


def _check_sample(raw):
    # Only the reviewed FFmpeg baseline JPEG samples. Disallow opaque metadata,
    # thumbnails, extra images or an appended payload invisible in the preview.
    if raw.count(b'\xff\xd9') != 1 or raw.count(b'\xff\xd8') != 1:
        raise ValueError()
    with Image.open(BytesIO(raw), formats=['JPEG']) as picture:
        if (picture.width > 320 or picture.height > 192 or picture.mode != 'RGB'
                or picture.info.get('progressive')):
            raise ValueError()
        seen = set()
        for marker, data in picture.applist:
            if marker in seen:
                raise ValueError()
            seen.add(marker)
            if marker == 'APP0' and len(data) == 14 and data.startswith(b'JFIF\0') and data.endswith(b'\0\0'):
                continue
            if marker == 'COM' and re.fullmatch(rb'Lavc[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\x00?', data):
                continue
            raise ValueError()
        picture.load()


def _requests(config, request, images, tool):
    try:
        reviewed = _review(request, images, tool)
        session = ApiSettingsSession('Local vision', config.base_url, config.model, '', 'openai')
        plan = _prepare(session, request, images, tool)
        for raw in images:
            _check_sample(raw)
        chart, answer = _chart()
        probe = _prepare(session, _CHECK_PROMPT, (chart,))
        endpoint = _ENDPOINT.fullmatch(config.base_url)
        for entry in (probe, plan):
            if (not entry.local_http or entry.key or entry.protocol != 'openai'
                    or entry.host != endpoint[1].strip('[]') or entry.port != int(endpoint[2])
                    or entry.path != '/v1/chat/completions'):
                raise ValueError()
        return probe, answer, plan, reviewed
    except (ValueError, TypeError, AttributeError, KeyError, OSError, RecursionError,
            Image.DecompressionBombError, MoviePlanApiError):
        raise LocalVisionError(_INPUT) from None


def _parse(raw, model, task, reviewed, answer):
    try:
        response = _json(raw.decode('utf-8'))
        if response.get('model') != model or response.get('error') is not None:
            raise ValueError()
        choice, = response['choices']
        msg = choice['message']
        if (msg['role'] != 'assistant' or msg.get('refusal') or msg.get('function_call')
                or type(choice.get('index', 0)) is not int or choice.get('index', 0) != 0):
            raise ValueError()
        if answer is not None:
            if (choice['finish_reason'] != 'stop' or msg.get('tool_calls')
                    or len(msg['content']) > 512 or _json(msg['content']) != {'colors':answer}):
                raise ValueError()
            return
        if choice['finish_reason'] not in ('tool_calls','stop') or msg.get('content') not in (None, ''):
            raise ValueError()
        call, = msg['tool_calls']
        func = call['function']
        args = func['arguments']
        if call['type'] != 'function' or type(args) is not str or len(args) > 4096:
            raise ValueError()
        decoded = _json(args)
        if type(decoded) is not dict:
            raise ValueError()
        normalized = normalize_tool_result(task.tool, [(func['name'], decoded)])
        if any(n not in reviewed for n in _json(normalized).get('segments', [])):
            raise ValueError()
        return normalized
    except (ValueError, KeyError, AttributeError, TypeError, RecursionError, IndexError):
        raise LocalVisionError(_CHART if answer is not None else _PLAN) from None


def _exchange(config, probe, answer, plan, reviewed, cancelled, deadline, before_send):
    # Numeric sockets avoid DNS and system proxies. Never reconnect between
    # challenge and disclosure, even if the peer closes without warning.
    def remaining():
        if cancelled():
            raise LocalVisionError(_CANCEL)
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise LocalVisionError(_TIMEOUT)
        return seconds

    family = socket.AF_INET6 if probe.host == '::1' else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        conn = http.client.HTTPConnection(probe.host, probe.port, timeout=remaining())
        conn.auto_open = False
        done = threading.Event()

        def watch():
            # Wake a blocked write, header or partial read on cancel or budget expiry.
            while not done.wait(.04):
                if cancelled() or time.monotonic() >= deadline:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    return

        def post(task, challenge=None):
            if conn.sock is not sock or sock.getpeername()[:2] != (task.host, task.port):
                raise LocalVisionError(_CONNECTION)
            headers = {key:task.headers[key] for key in ('Content-Type', 'Accept', 'User-Agent')}
            headers.update({'Accept-Encoding':'identity', 'Connection':'keep-alive' if challenge else 'close'})
            sock.settimeout(remaining())
            conn.request('POST', task.path, body=task.body, headers=headers)
            sock.settimeout(remaining())
            with conn.getresponse() as response:
                if response.status != 200:
                    raise LocalVisionError(_CHART if challenge and response.status in (400, 422) else _SERVICE)
                limit = 16384 if challenge else 128*1024
                head = response.headers
                if (head.get_content_type() != 'application/json'
                        or len(head.get_all('Content-Type', [])) != 1
                        or head.get_all('Transfer-Encoding') or head.get_all('Content-Encoding', ['identity']) != ['identity']
                        or response.length is None or not 1 <= response.length <= limit
                        or head.get_all('Content-Length') != [str(response.length)]):
                    raise LocalVisionError(_SERVICE)
                if challenge and (response.will_close or conn.sock is not sock):
                    raise LocalVisionError(_CONNECTION)
                raw = response.read()
            remaining()
            return _parse(raw, config.model, task, reviewed, challenge)

        guard = threading.Thread(target=watch, name='CutCatVisionDeadline', daemon=True)
        guard.start()
        try:
            sock.settimeout(remaining())
            sock.connect((probe.host, probe.port))
            conn.sock = sock
            post(probe, answer)
            remaining()
            if before_send is not None:
                before_send()
            remaining()
            result = post(plan)
            remaining()
            return result
        except (OSError, http.client.HTTPException):
            remaining()
            raise LocalVisionError(_SERVICE) from None
        finally:
            done.set()
            guard.join()
            conn.close()


def generate_local_visual_plan(config, request, *, cancel=None, images, tool, before_send=None):
    """Worker-only. Call after explicit review of the endpoint, request and pictures.

    Cancellation interrupts an in-flight transfer; it cannot recall data already sent.
    Optional before_send is the caller's worker-safe source freshness check.
    """
    deadline = time.monotonic() + _TIMEOUT_SECONDS
    if type(config) is not LocalVisionSession:
        raise LocalVisionError(_CONFIG)
    session = validated_local_vision(config.base_url, config.model)
    cancelled = (lambda: False) if cancel is None else (cancel if callable(cancel) else cancel.is_set)
    if cancelled():
        raise LocalVisionError(_CANCEL)
    if not _SLOTS.acquire(blocking=False):
        raise LocalVisionError(_SERVICE)
    try:
        prepared = _requests(session, request, images, tool)
        return _exchange(session, *prepared, cancelled, deadline, before_send)
    except TimeoutError:
        raise LocalVisionError(_TIMEOUT) from None
    except (OSError, RuntimeError, http.client.HTTPException):
        raise LocalVisionError(_SERVICE) from None
    finally:
        _SLOTS.release()
