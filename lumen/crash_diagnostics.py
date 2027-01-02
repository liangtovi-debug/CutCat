"""Production crash diagnostics, native fault capture, and strict PII/key sanitization.

Installs ``faulthandler`` (capturing native C/Qt/OpenGL SIGSEGV/SIGABRT faults to
disk), Python/threading exception hooks, Qt message capture, and an abnormal-exit
sentinel. Never uploads anything automatically: generates an inspectable,
strictly scrubbed local diagnostic ``.zip`` bundle only on user consent.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import threading
import traceback
from typing import Any
import zipfile

_API_KEY_RE = re.compile(
    r'(?i)(?:sk-[a-z0-9_\-]{12,}|AIza[0-9A-Za-z_\-]{20,}|ghp_[A-Za-z0-9]{20,}|'
    r'github_pat_[A-Za-z0-9_]{20,}|Bearer\s+[A-Za-z0-9._\-]{12,}|'
    r'(?:api[_-]?key|authorization|x-api-key|secret|password|token)\s*[:=]\s*["\']?[^\s"\',;}{]{6,})'
)
_WIN_USER_RE = re.compile(r'([A-Za-z]:\\Users\\)([^\\/:*?"<>|\r\n]+)', re.IGNORECASE)
_POSIX_USER_RE = re.compile(r'(/(?:Users|home)/)([^/\s:;\'"<>]+)')
_EMAIL_RE = re.compile(r'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}')

_LOCK = threading.RLock()
_ACTION_RING: deque[dict[str, Any]] = deque(maxlen=120)
_QT_LOG_RING: deque[str] = deque(maxlen=120)
_FAULT_FILE_HANDLE = None
_INSTALLED = False
_SENTINEL_PATH: Path | None = None
_FAULT_LOG_PATH: Path | None = None
_LAST_CRASH_NOTICE: dict[str, Any] | None = None


def default_diagnostics_root() -> Path:
    override = os.environ.get('CUTCAT_DIAGNOSTICS_DIR', '').strip()
    base = Path(override) if override else (Path.home() / '.cutcat' / 'diagnostics')
    base.mkdir(parents=True, exist_ok=True)
    return base


def sanitize_text(text: str) -> str:
    """Scrub API keys, tokens, OS usernames, and email addresses from diagnostic text."""
    if not text:
        return ''
    out = _API_KEY_RE.sub('[REDACTED_CREDENTIAL]', str(text))
    out = _WIN_USER_RE.sub(r'\1<USER>', out)
    out = _POSIX_USER_RE.sub(r'\1<USER>', out)
    out = _EMAIL_RE.sub('<REDACTED_EMAIL>', out)
    return out


def sanitize_payload(obj: Any) -> Any:
    """Recursively sanitize nested dicts/lists/strings for safe export."""
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ('api_key', 'apikey', 'secret', 'password', 'token', 'authorization')):
                cleaned[str(k)] = '[REDACTED_CREDENTIAL]'
            else:
                cleaned[str(k)] = sanitize_payload(v)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_payload(x) for x in obj]
    return obj


def record_editor_action(action: str, detail: str = '') -> None:
    """Append a lightweight sanitized breadcrumb to the in-memory ring buffer."""
    with _LOCK:
        _ACTION_RING.append({
            'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'action': sanitize_text(action)[:120],
            'detail': sanitize_text(detail)[:240],
        })


def record_qt_message(level: str, message: str) -> None:
    with _LOCK:
        _QT_LOG_RING.append(
            f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} [{level}] {sanitize_text(message)[:320]}"
        )


def recent_actions() -> list[dict[str, Any]]:
    with _LOCK:
        return list(_ACTION_RING)


def recent_qt_logs() -> list[str]:
    with _LOCK:
        return list(_QT_LOG_RING)


@dataclass(frozen=True)
class DiagnosticBundleReceipt:
    bundle_path: str
    sha256: str
    size_bytes: int
    created_utc: str
    incident_kind: str
    summary_preview: str


def _collect_environment_snapshot(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    from .branding import APP_VERSION
    env: dict[str, Any] = {
        'app_version': APP_VERSION,
        'python_version': sys.version.split()[0],
        'platform': platform.platform(),
        'machine': platform.machine(),
        'cpu_count': os.cpu_count() or 1,
        'frozen': bool(getattr(sys, 'frozen', False)),
        'pid': os.getpid(),
        'utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    try:
        from .session_watchdog import sample_process_memory
        env['memory'] = sample_process_memory()
    except Exception:
        pass
    try:
        from .native_media_graph import native_graph_status
        env['native_graph'] = native_graph_status()
    except Exception:
        pass
    if extra:
        env['extra'] = sanitize_payload(extra)
    return sanitize_payload(env)


def build_sanitized_diagnostic_bundle(
    *,
    incident_kind: str = 'manual_export',
    exc_text: str = '',
    fault_log_text: str = '',
    extra: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> DiagnosticBundleReceipt:
    """Create a strictly sanitized local diagnostic ``.zip`` bundle and return its receipt."""
    dest_dir = Path(output_dir) if output_dir is not None else (default_diagnostics_root() / 'bundles')
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    safe_kind = re.sub(r'[^a-zA-Z0-9_\-]+', '_', incident_kind).strip('_') or 'incident'
    bundle_path = dest_dir / f'cutcat-diag-{safe_kind}-{ts}.zip'

    env_info = _collect_environment_snapshot(extra)
    clean_exc = sanitize_text(exc_text)
    clean_fault = sanitize_text(fault_log_text)
    actions = recent_actions()
    qt_logs = recent_qt_logs()

    summary_lines = [
        f'CutCat Studio Diagnostic Report ({incident_kind})',
        f'Version: {env_info.get("app_version")} | Platform: {env_info.get("platform")}',
        f'Created UTC: {env_info.get("utc")} | Frozen: {env_info.get("frozen")}',
        'Privacy Guarantee: API keys, tokens, OS usernames, and email addresses are automatically redacted.',
        'Upload Policy: Local file only — never transmitted without explicit user action.',
    ]
    if clean_exc:
        summary_lines.append('\n--- Sanitized Exception Traceback ---\n' + clean_exc[:4000])
    if clean_fault:
        summary_lines.append('\n--- Native Fault Log (faulthandler) ---\n' + clean_fault[:4000])
    summary_preview = '\n'.join(summary_lines)

    with zipfile.ZipFile(bundle_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('summary.txt', summary_preview.encode('utf-8'))
        zf.writestr('environment.json', json.dumps(env_info, indent=2, ensure_ascii=False).encode('utf-8'))
        zf.writestr('recent_actions.json', json.dumps(actions, indent=2, ensure_ascii=False).encode('utf-8'))
        zf.writestr('qt_messages.log', '\n'.join(qt_logs).encode('utf-8'))
        if clean_exc:
            zf.writestr('traceback.txt', clean_exc.encode('utf-8'))
        if clean_fault:
            zf.writestr('native_fault.log', clean_fault.encode('utf-8'))

    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    return DiagnosticBundleReceipt(
        bundle_path=str(bundle_path),
        sha256=digest,
        size_bytes=bundle_path.stat().st_size,
        created_utc=env_info['utc'],
        incident_kind=incident_kind,
        summary_preview=summary_preview,
    )


def install_crash_handlers(root_dir: Path | None = None) -> dict[str, Any]:
    """Enable native ``faulthandler``, Python/thread hooks, and crash-sentinel detection.

    Safe to call multiple times; checks whether a previous session ended abruptly
    and auto-packages its native fault dump into a sanitized local bundle ready
    for user review.
    """
    global _FAULT_FILE_HANDLE, _INSTALLED, _SENTINEL_PATH, _FAULT_LOG_PATH, _LAST_CRASH_NOTICE
    with _LOCK:
        diag_root = Path(root_dir) if root_dir is not None else default_diagnostics_root()
        diag_root.mkdir(parents=True, exist_ok=True)
        sentinel = diag_root / 'session.active.json'
        previous_bundle: DiagnosticBundleReceipt | None = None

        # Detect prior abnormal exit (native crash / power loss)
        if sentinel.is_file():
            try:
                prev = json.loads(sentinel.read_text(encoding='utf-8'))
                prev_fault_path = Path(str(prev.get('fault_log', '')))
                fault_text = ''
                if prev_fault_path.is_file():
                    fault_text = prev_fault_path.read_text(encoding='utf-8', errors='replace').strip()
                if fault_text:
                    previous_bundle = build_sanitized_diagnostic_bundle(
                        incident_kind='native_crash_recovery',
                        fault_log_text=fault_text,
                        extra={'prior_session': prev},
                        output_dir=diag_root / 'bundles',
                    )
                    _LAST_CRASH_NOTICE = asdict(previous_bundle)
            except Exception:
                pass
            try:
                sentinel.unlink(missing_ok=True)
            except OSError:
                pass

        # Prune old fault logs (keep newest 8)
        fault_dir = diag_root / 'fault_logs'
        fault_dir.mkdir(parents=True, exist_ok=True)
        existing_faults = sorted(fault_dir.glob('fault_*.log'), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in existing_faults[8:]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

        fault_path = fault_dir / f'fault_{os.getpid()}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.log'
        try:
            if _FAULT_FILE_HANDLE is not None:
                try:
                    _FAULT_FILE_HANDLE.close()
                except OSError:
                    pass
            _FAULT_FILE_HANDLE = fault_path.open('w', encoding='utf-8', buffering=1)
            faulthandler.enable(file=_FAULT_FILE_HANDLE, all_threads=True)
        except Exception:
            _FAULT_FILE_HANDLE = None

        _SENTINEL_PATH = sentinel
        _FAULT_LOG_PATH = fault_path
        try:
            sentinel.write_text(json.dumps({
                'pid': os.getpid(),
                'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'fault_log': str(fault_path),
            }, ensure_ascii=False), encoding='utf-8')
        except OSError:
            pass

        if not _INSTALLED:
            prev_sys_hook = sys.excepthook
            prev_thread_hook = getattr(threading, 'excepthook', None)

            def _sys_hook(exc_type, exc_value, exc_tb):
                if issubclass(exc_type, KeyboardInterrupt):
                    prev_sys_hook(exc_type, exc_value, exc_tb)
                    return
                tb_text = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
                try:
                    rec = build_sanitized_diagnostic_bundle(
                        incident_kind='unhandled_exception',
                        exc_text=tb_text,
                        output_dir=diag_root / 'bundles',
                    )
                    global _LAST_CRASH_NOTICE
                    _LAST_CRASH_NOTICE = asdict(rec)
                except Exception:
                    pass
                prev_sys_hook(exc_type, exc_value, exc_tb)

            def _thread_hook(args):
                tb_text = ''.join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
                try:
                    build_sanitized_diagnostic_bundle(
                        incident_kind=f'thread_exception_{getattr(args.thread, "name", "worker")}',
                        exc_text=tb_text,
                        output_dir=diag_root / 'bundles',
                    )
                except Exception:
                    pass
                if prev_thread_hook is not None:
                    prev_thread_hook(args)

            sys.excepthook = _sys_hook
            threading.excepthook = _thread_hook
            _INSTALLED = True

        return {
            'installed': True,
            'fault_log': str(fault_path),
            'prior_crash_bundle': asdict(previous_bundle) if previous_bundle is not None else None,
        }


def mark_clean_shutdown() -> None:
    """Remove the live session sentinel on normal application exit."""
    global _FAULT_FILE_HANDLE
    with _LOCK:
        if _SENTINEL_PATH is not None:
            try:
                _SENTINEL_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            faulthandler.disable()
        except Exception:
            pass
        if _FAULT_FILE_HANDLE is not None:
            try:
                _FAULT_FILE_HANDLE.flush()
                _FAULT_FILE_HANDLE.close()
            except OSError:
                pass
            _FAULT_FILE_HANDLE = None


def consume_pending_crash_notice() -> dict[str, Any] | None:
    """Return and clear the latest auto-generated crash diagnostic receipt (if any)."""
    global _LAST_CRASH_NOTICE
    with _LOCK:
        notice = _LAST_CRASH_NOTICE
        _LAST_CRASH_NOTICE = None
        return notice
