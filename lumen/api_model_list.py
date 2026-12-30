"""Explicit, bounded model discovery. No generation or credential persistence."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from urllib.parse import urlencode, urlsplit, urlunsplit

from .api_settings import (ApiSettingsValidationError, is_blocked_ai_protocol,
                           validate_provider, validated_session)

MAX_BYTES = 2 * 1024 * 1024
MAX_MODELS = 4000
MAX_PAGES = 8
_MANIFEST_FIELDS = frozenset({'base_instructions', 'model_messages', 'shell_type',
                              'apply_patch_tool_type'})

class ModelListError(ValueError):
    """Safe, static error code. Never echo network payloads."""
    pass


def _local_ollama_endpoint(base_url: str) -> bool:
    """Return true only for Ollama's conventional local OpenAI endpoint."""
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
    except ValueError:
        return False
    return (parsed.scheme in ('http', 'https') and
            parsed.hostname in ('127.0.0.1', 'localhost', '::1') and
            port in (None, 11434))


def _looks_like_embedding_model(model: str) -> bool:
    """Identify Ollama embedding IDs that cannot answer chat requests.

    This deliberately uses an exact ``embed``/``embedding`` component rather
    than guessing from arbitrary provider names.  Generic OpenAI-compatible
    gateways keep their complete catalog because they may expose custom chat
    adapters with otherwise similar names.
    """
    lowered = model.casefold()
    if 'embedding' in lowered or 'text-embedding' in lowered:
        return True
    components = set(part for part in re.split(r'[-_/.:]', lowered) if part)
    return 'embed' in components or 'embeddings' in components


@dataclass(frozen=True)
class ModelListRequest:
    urls: tuple[str, ...] = field(repr=False)
    protocol: str
    headers: dict[str, str] = field(repr=False)


def plan_model_list(base_url, api_key, protocol='auto'):
    if is_blocked_ai_protocol(protocol):
        raise ModelListError('blocked')
    _, url, key = validate_provider('', base_url, api_key)
    parsed = urlsplit(url)
    path = parsed.path
    host = parsed.hostname
    if protocol == 'auto':
        protocol = ('gemini' if host == 'generativelanguage.googleapis.com' and
                    not path.endswith('/openai') else 'openai')
    headers = {'Accept': 'application/json', 'User-Agent': 'CutCat-Model-Discovery/1.0'}
    if protocol == 'gemini':
        if key:
            headers['x-goog-api-key'] = key
    elif protocol == 'openai':
        if key:
            headers['Authorization'] = 'Bearer ' + key
    else:
        raise ModelListError('format')
    version = 'v1beta' if protocol == 'gemini' else 'v1'
    from re import fullmatch
    direct = path + '/models'
    versioned = path + '/' + version + '/models'
    if fullmatch(r'v[0-9]+(?:(?:beta|alpha)[0-9]*)?', path.rsplit('/', 1)[-1]) or path.endswith('/openai'):
        paths = (direct,)
    elif not path:
        paths = (versioned, direct)
    else:
        paths = (direct, versioned)
    try:
        for value in headers.values():
            value.encode('ascii')
    except UnicodeEncodeError:
        raise ModelListError('key') from None
    return ModelListRequest(tuple(urlunsplit(parsed._replace(path=p)) for p in paths),
                            protocol, headers)


def _unique_object(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError
    return result


def _invalid_number(_):
    raise ValueError


def _next_query(payload, protocol, secret):
    more = payload.get('has_more', False)
    token = payload.get('nextPageToken', '')
    if not isinstance(more, bool) or not isinstance(token, str) or more or (token and protocol != 'gemini'):
        raise ModelListError('format')
    if not token:
        return ''
    cursor = token
    if (not isinstance(cursor, str) or not 1 <= len(cursor) <= 1024
            or not cursor.isascii() or not cursor.isprintable() or ' ' in cursor
            or (secret and secret in cursor)):
        raise ModelListError('format')
    # Treat even URL-shaped cursors as data, never as the next request URL.
    return urlencode({'pageToken': cursor})


def parse_model_page(body, protocol, base_url, secret=''):
    if is_blocked_ai_protocol(protocol):
        raise ModelListError('blocked')
    if len(body) > MAX_BYTES:
        raise ModelListError('large')
    try:
        payload = json.loads(body.decode('utf-8-sig'), object_pairs_hook=_unique_object,
                             parse_constant=_invalid_number)
    except (ValueError, RecursionError):
        raise ModelListError('format') from None
    if (protocol not in ('openai', 'gemini') or not isinstance(payload, dict)
            or _MANIFEST_FIELDS.intersection(payload)
            or ('data' in payload) == ('models' in payload)
            or payload.get('error') is not None or payload.get('object') == 'error'
            or payload.get('success', True) is not True):
        raise ModelListError('format')
    next_query = _next_query(payload, protocol, secret)
    catalog = 'models' in payload
    rows = payload.get('models' if catalog else 'data')
    if not isinstance(rows, list):
        raise ModelListError('format')
    if len(rows) > MAX_MODELS:
        raise ModelListError('large')
    ids = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        # Agent execution manifests are not provider model lists. A bare
        # gateway slug is still a supported ID, never an instruction to execute.
        if _MANIFEST_FIELDS.intersection(row):
            raise ModelListError('format')
        # Native Gemini editing calls generateContent, not the embedding or
        # Live endpoints. Missing or malformed metadata is not a negative signal.
        methods = row.get('supportedGenerationMethods')
        if (protocol == 'gemini' and catalog and isinstance(methods, list)
                and methods and all(isinstance(method, str) and method.strip() for method in methods)
                and 'generateContent' not in methods):
            continue
        value = row.get('slug') or row.get('id') if catalog else row.get('id')
        if not value and catalog:
            name = row.get('name')
            if isinstance(name, str) and name.startswith('models/'):
                value = name[len('models/'):]
        if not isinstance(value, str) or (secret and secret in value):
            continue
        try:
            model = validated_session('', base_url, value).model
        except ApiSettingsValidationError:
            continue
        # Ollama exposes embedding models through the same /v1/models catalog
        # as chat models.  Hide those from CutCat's chat picker while leaving
        # generic OpenAI-compatible providers untouched.
        if _local_ollama_endpoint(base_url) and _looks_like_embedding_model(model):
            continue
        # QLineEdit's limit is in UTF-16 units. Never silently shorten an ID.
        if model == value and len(model.encode('utf-16-le')) <= 2 * 256:
            ids.add(model)
    return ids, next_query
