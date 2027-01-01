"""Persistent local AI, API & Agent preferences (stored outside project files).

API keys are protected at rest via Windows DPAPI (CryptProtectData) on Windows,
and never written into .lumen project files or logs.
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
from typing import Any

from .api_settings import ApiSettingsSession, ApiSettingsValidationError, validated_session


_CONFIG_VERSION = 1


def default_ai_config_path() -> Path:
    try:
        from PySide6.QtCore import QStandardPaths
        base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppConfigLocation)
        if base:
            return Path(base) / 'cutcat-ai-config.json'
    except Exception:
        pass
    return Path.home() / '.cutcat' / 'cutcat-ai-config.json'


class _DataBlob(ctypes.Structure):
    _fields_ = [('cbData', wintypes.DWORD), ('pbData', ctypes.POINTER(ctypes.c_char))]


def _win32_dpapi_funcs():
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob), wintypes.LPCWSTR, ctypes.POINTER(_DataBlob),
        wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob), ctypes.POINTER(wintypes.LPWSTR), ctypes.POINTER(_DataBlob),
        wintypes.LPVOID, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    return crypt32, kernel32


def _protect_secret(secret: str) -> str:
    if not secret:
        return ''
    raw = secret.encode('utf-8')
    if sys.platform == 'win32':
        crypt32, kernel32 = _win32_dpapi_funcs()
        buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _DataBlob(len(raw), buf)
        out_blob = _DataBlob()
        if not crypt32.CryptProtectData(ctypes.byref(in_blob), 'CutCatAI', None, None, None, 0x01, ctypes.byref(out_blob)):
            return ''
        try:
            encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return 'dpapi:' + base64.b64encode(encrypted).decode('ascii')
        finally:
            kernel32.LocalFree(out_blob.pbData)
    return 'b64:' + base64.b64encode(raw).decode('ascii')


def _unprotect_secret(stored: str) -> tuple[str, bool]:
    if not stored or not isinstance(stored, str):
        return '', True
    if stored.startswith('dpapi:') and sys.platform == 'win32':
        try:
            encrypted = base64.b64decode(stored[6:].encode('ascii'))
            crypt32, kernel32 = _win32_dpapi_funcs()
            buf = ctypes.create_string_buffer(encrypted, len(encrypted))
            in_blob = _DataBlob(len(encrypted), buf)
            out_blob = _DataBlob()
            if crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)):
                try:
                    return ctypes.string_at(out_blob.pbData, out_blob.cbData).decode('utf-8'), True
                finally:
                    kernel32.LocalFree(out_blob.pbData)
            return '', False
        except Exception:
            return '', False
    if stored.startswith('b64:'):
        try:
            return base64.b64decode(stored[4:].encode('ascii')).decode('utf-8'), True
        except Exception:
            return '', False
    return '', False


def load_ai_config(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else default_ai_config_path()
    if not target.is_file():
        return {}
    try:
        data = json.loads(target.read_text(encoding='utf-8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_ai_config(patch: dict[str, Any], path: Path | None = None) -> Path:
    target = Path(path) if path is not None else default_ai_config_path()
    current = load_ai_config(target)
    current['version'] = _CONFIG_VERSION
    for k, v in patch.items():
        current[k] = v
    target.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', prefix='.cutcat-ai-', suffix='.tmp',
            dir=target.parent, delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(current, fh, ensure_ascii=False, indent=2)
            fh.flush()
        os.replace(tmp_path, target)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def save_api_session(session: ApiSettingsSession, path: Path | None = None) -> None:
    if not isinstance(session, ApiSettingsSession):
        return
    save_ai_config({
        'api': {
            'provider_name': session.provider_name,
            'base_url': session.base_url,
            'model': session.model,
            'protocol': session.protocol,
            'reasoning_effort': session.reasoning_effort,
            'api_key_protected': _protect_secret(session.api_key),
        }
    }, path=path)


def load_api_session(path: Path | None = None) -> ApiSettingsSession:
    data = load_ai_config(path).get('api')
    if not isinstance(data, dict):
        return ApiSettingsSession()
    base_url = str(data.get('base_url', '') or '')
    model = str(data.get('model', '') or '')
    if not base_url or not model:
        return ApiSettingsSession()
    provider = str(data.get('provider_name', '') or '')
    protocol = str(data.get('protocol', 'auto') or 'auto')
    reasoning_effort = str(data.get('reasoning_effort', '') or '')
    stored_key = str(data.get('api_key_protected', '') or '')
    api_key, key_ok = _unprotect_secret(stored_key)
    if stored_key and not key_ok:
        return ApiSettingsSession()
    try:
        return validated_session(
            provider, base_url, model, api_key,
            protocol=protocol, reasoning_effort=reasoning_effort,
        )
    except ApiSettingsValidationError:
        return ApiSettingsSession()


def save_movie_engine(engine: str, path: Path | None = None) -> None:
    if engine in ('quick', 'local', 'api'):
        save_ai_config({'movie_engine': engine}, path=path)


def load_movie_engine(path: Path | None = None) -> str:
    val = load_ai_config(path).get('movie_engine', 'quick')
    return val if val in ('quick', 'local', 'api') else 'quick'


def save_mcp_preferences(enabled: bool, port: int = 18765, path: Path | None = None) -> None:
    save_ai_config({'mcp': {'enabled': bool(enabled), 'port': int(port)}}, path=path)


def load_mcp_preferences(path: Path | None = None) -> tuple[bool, int]:
    raw = load_ai_config(path).get('mcp')
    if not isinstance(raw, dict):
        return False, 18765
    enabled = bool(raw.get('enabled', False))
    try:
        port = int(raw.get('port', 18765))
    except (TypeError, ValueError):
        port = 18765
    if not 1024 <= port <= 65535:
        port = 18765
    return enabled, port


def quick_record_intact(record) -> bool:
    """Fast startup check: all registered local model files exist with matching byte size."""
    try:
        files = getattr(record, 'files', ())
        if not files:
            return False
        for entry in files:
            p = Path(entry.path)
            if not p.is_file() or p.stat().st_size != int(entry.size_bytes):
                return False
        return True
    except OSError:
        return False
