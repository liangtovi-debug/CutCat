"""Explicit subtitle model preferences. A data-file check never trusts an executable."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from . import asr_builtin, asr_model_download, component_setup
from .asr import ASRCancelled, ASRError, _cancelled
from .file_identity import same_file_state
from .model_storage import inspect_file, storage_identity

STALE = 'Component settings changed. Reopen setup and try again.'
INVALID = 'Cannot verify the selected subtitle model. Check the drive and verify the model again.'
CLI = 'Choose a trusted local whisper.cpp executable in Local AI component setup.'
PREFERENCES = 'Cannot safely update local component settings. Check the existing file and its folder.'


def selected_pack(owner, *, check_disk=False):
    """Return the selection contract, not a guarantee the bytes still match."""
    saved = getattr(owner, '_subtitle_selection', None)
    if not saved or not saved[1]:
        return None
    supplied = owner.asr_model.text().strip()
    if not component_setup.same_model_path(saved[0], supplied, check_disk=check_disk):
        return None
    pack = asr_model_download.PACKS.get(Path(saved[0]).name)
    if check_disk and supplied != saved[0]:
        raise ASRError('Use the original selected model path without aliases or links.')
    if not pack or saved[1] != asr_builtin._MODELS.get(pack.name):
        raise ASRError(INVALID)
    return pack


def _snapshot(path, error):
    try:
        return inspect_file(path)
    except (OSError, ValueError) as exc:
        raise ASRError(error) from exc


def _unchanged(path, snapshot, error):
    parent, info = _snapshot(path, error)
    if parent != snapshot[0] or not same_file_state(snapshot[1], info):
        raise ASRError(error)


def verify_selected(path, cancel):
    """Re-read the full model on a worker, including after a restart."""
    from .model_hub import verify_model_file
    pack = asr_model_download.PACKS.get(path.name)
    if pack is None:
        raise ASRError(INVALID)
    snapshot = _snapshot(path, INVALID)
    try:
        verify_model_file(path, pack, cancel=cancel)
    except ASRCancelled:
        raise
    except (OSError, ValueError) as exc:
        raise ASRError(INVALID) from exc
    _unchanged(path, snapshot, INVALID)
    _cancelled(cancel)
    return snapshot


@dataclass(frozen=True)
class _CheckedSelection:
    pending: _PendingSelection
    snapshot: tuple
    cancel: object


@dataclass(frozen=True)
class _PendingSelection:
    model: Path
    prefs: Path
    original: dict
    fields: tuple
    folder: object

    def verify(self, cancel):
        _cancelled(cancel)
        return _CheckedSelection(self, verify_selected(self.model, cancel), cancel)


def _fields(owner):
    return owner.asr_model.text(), owner.asr_runtime.text()


def prepare_selection(owner, path):
    """Capture the exact proposed edit on the GUI thread, before asking."""
    from .ui_component_setup import preferences_path
    model = Path(path)
    if (model.name not in asr_model_download.PACKS or not model.is_absolute()
            or '\n' in str(model) or '\r' in str(model)):
        raise ASRError(INVALID)
    prefs = preferences_path()
    try:
        folder = storage_identity(prefs.parent)
        document = component_setup.preference_document(prefs)
    except (OSError, ValueError) as exc:
        raise ASRError(PREFERENCES) from exc
    old = document.get('settings', {}).get('asr_model')
    if owner.closing or getattr(owner, 'asr_job', None) or (old and old != owner.asr_model.text()):
        raise ASRError(STALE)
    return _PendingSelection(model, prefs, document, _fields(owner), folder)


def apply_selection(owner, checked):
    """After confirmation and verification, change *only* the caption model."""
    from .ui_component_setup import preferences_path
    if not isinstance(checked, _CheckedSelection):
        raise ASRError(INVALID)
    request = checked.pending
    _cancelled(checked.cancel)
    if (owner.closing or getattr(owner, 'asr_job', None) or preferences_path() != request.prefs
            or _fields(owner) != request.fields):
        raise ASRError(STALE)
    _unchanged(request.model, checked.snapshot, INVALID)
    pin = asr_builtin._MODELS[request.model.name]
    if isinstance(checked.cancel, asr_model_download.InstallCancellation):
        checked.cancel.begin_install()  # Late cancellation cannot undo a committed preference.
    try:
        request.folder.check()
        component_setup.save_preferences(request.prefs, {'asr_model': str(request.model)},
                                         subtitle_pin=pin, expected=request.original)
    except (OSError, ValueError) as exc:
        raise ASRError(PREFERENCES) from exc
    owner._subtitle_selection = (str(request.model), pin)
    owner.asr_model.setText(str(request.model))


def manual_runtime_snapshot(path):
    """Only explicit, plain executable paths may be presented for consent."""
    snapshot = _snapshot(path, CLI)
    if (any(ord(c) < 32 for c in str(path)) or snapshot[1].st_size > 256 * 1024**2
            or (os.name != 'nt' and not os.access(path, os.X_OK))):
        raise ASRError(CLI)
    return snapshot


@dataclass(frozen=True)
class CaptionGuard:
    """Retain the user's decision for this invocation only, through extraction."""
    runtime: Path
    runtime_identity: tuple
    model: Path
    model_identity: tuple

    def check(self):
        _unchanged(self.runtime, self.runtime_identity, CLI)
        _unchanged(self.model, self.model_identity, INVALID)
