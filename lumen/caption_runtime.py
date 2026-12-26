"""Verify caption shaping before importing Pillow's font extension.

Windows and macOS use a locally built, receipt-bound FriBidi library. No download
or system installation occurs here. Other hosts retain their native provider.
"""
from __future__ import annotations
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys

VERSION = '1.0.18'
SOURCE_SHA256 = '1de5e8073d035388b71d0b2d452b1da1f8caeea8a7702997b401fe1b6250727f'
_handles = []
_loaded = False


class CaptionRuntimeError(RuntimeError):
    pass


def runtime_directory():
    if getattr(sys, 'frozen', False):
        if getattr(sys, 'platform', None) == 'darwin':
            return Path(sys._MEIPASS).parent / 'Resources/CutCatFriBidi'
        return Path(sys._MEIPASS) / 'lumen/assets/native/fribidi'
    configured = os.environ.get('LUMEN_FRIBIDI_DIR')
    if configured:
        return Path(configured)
    source_root = Path(__file__).resolve().parents[1]
    if (source_root / 'scripts/provision_caption_runtime.py').is_file():
        return source_root / 'build/runtime/fribidi'
    local_data = Path(os.environ.get('LOCALAPPDATA') or Path.home())
    return local_data / 'CutCat' / 'runtime' / ('fribidi-' + VERSION)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_windows_payload(directory):
    directory = Path(directory).resolve()
    try:
        receipt = json.loads((directory / 'receipt.json').read_text(encoding='utf-8'))
        if (receipt['version'] != VERSION or receipt['architecture'] != 'x86_64'
                or receipt['source_sha256'] != SOURCE_SHA256):
            raise ValueError('Unexpected FriBidi source or architecture')
        for name in ('fribidi.dll', 'COPYING', 'fribidi-source.tar.xz', 'BUILDING.txt'):
            path = directory / name
            if path.is_symlink() or digest(path) != receipt['files'][name]:
                raise ValueError('FriBidi payload digest mismatch: ' + name)
        if digest(directory / 'fribidi-source.tar.xz') != SOURCE_SHA256:
            raise ValueError('FriBidi source digest mismatch')
        binary = (directory / 'fribidi.dll').read_bytes()
        offset = struct.unpack_from('<I', binary, 0x3c)[0]
        if binary[:2] != b'MZ' or binary[offset:offset+4] != b'PE\0\0' or struct.unpack_from('<H', binary, offset+4)[0] != 0x8664:
            raise ValueError('FriBidi must be a Windows x64 PE library')
        if 'GNU LESSER GENERAL PUBLIC LICENSE' not in (directory / 'COPYING').read_text():
            raise ValueError('Missing FriBidi license')
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        raise CaptionRuntimeError('Caption shaping runtime is missing or invalid; run python -m lumen.provision_caption_runtime --build on Windows x64 or reinstall the verified draft.') from exc
    return receipt


def verify_macos_payload(directory, library=None):
    """Verify arm64 LC_ID_DYLIB and the exact payload before handing it to dyld."""
    directory = Path(directory)
    library = Path(library) if library is not None else directory / 'libfribidi.dylib'
    try:
        receipt = json.loads((directory / 'receipt.json').read_text(encoding='utf-8'))
        if (receipt['version'] != VERSION or receipt['architecture'] != 'arm64'
                or receipt['source_sha256'] != SOURCE_SHA256):
            raise ValueError('Unexpected FriBidi source or architecture')
        for name in ('libfribidi.dylib', 'COPYING', 'fribidi-source.tar.xz', 'BUILDING.txt'):
            path = library if name == 'libfribidi.dylib' else directory / name
            if path.is_symlink() or digest(path) != receipt['files'][name]:
                raise ValueError('FriBidi payload digest mismatch: ' + name)
        if digest(directory / 'fribidi-source.tar.xz') != SOURCE_SHA256:
            raise ValueError('FriBidi source digest mismatch')
        if 'GNU LESSER GENERAL PUBLIC LICENSE' not in (directory / 'COPYING').read_text():
            raise ValueError('Missing FriBidi license')
        blob = library.read_bytes()
        magic, cpu, _, kind, count, size = struct.unpack_from('<6I', blob)
        if (magic, cpu, kind) != (0xfeedfacf, 0x100000c, 6) or size > len(blob) - 32:
            raise ValueError('Expected an arm64 Mach-O dylib')
        offset, ids = 32, []
        for _ in range(count):
            cmd, length = struct.unpack_from('<II', blob, offset)
            if length < 8 or offset + length > 32 + size:
                raise ValueError('Invalid Mach-O load command')
            if cmd == 13:  # LC_ID_DYLIB
                start, = struct.unpack_from('<I', blob, offset + 8)
                if not 24 <= start < length:
                    raise ValueError('Invalid Mach-O install name')
                ids.append(blob[offset + start:offset + length].split(b'\0', 1)[0])
            offset += length
        if ids != [b'libfribidi.dylib'] or offset != 32 + size:
            raise ValueError('Unexpected FriBidi install name')
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        raise CaptionRuntimeError('Invalid macOS caption runtime. Run python -m lumen.provision_caption_runtime --build or reinstall CutCat.') from exc
    return receipt


def _initialize_macos():
    directory = runtime_directory().resolve()
    frozen = getattr(sys, 'frozen', False)
    # Preserve source use with an already working system Pillow if no local build exists.
    if not frozen and not directory.exists() and not os.environ.get('LUMEN_FRIBIDI_DIR'):
        return False
    library = (Path(sys._MEIPASS) if frozen else directory) / 'libfribidi.dylib'
    verify_macos_payload(directory, library)
    try:
        # Pillow asks dyld for this exact basename. A Homebrew absolute
        # install name cannot satisfy the request when launched from Finder.
        loaded = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
        by_name = ctypes.CDLL('libfribidi.dylib', mode=os.RTLD_NOLOAD)
        if by_name._handle != loaded._handle:
            raise CaptionRuntimeError('Unexpected FriBidi provider.')
        _handles.extend((loaded, by_name))
    except OSError as exc:
        raise CaptionRuntimeError('macOS could not load the verified caption shaping library.') from exc
    return True


def initialize():
    global _loaded
    if not _loaded and sys.platform == 'darwin':
        _loaded = _initialize_macos()
    if _loaded or sys.platform != 'win32':
        return
    if struct.calcsize('P') != 8 or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise CaptionRuntimeError('This caption runtime supports Windows x64 only.')
    directory = runtime_directory().resolve()
    verify_windows_payload(directory)
    try:
        handle = os.add_dll_directory(str(directory))
        _handles.append(handle)  # Keep the explicit search directory alive.
        library = ctypes.WinDLL(str(directory / 'fribidi.dll'), winmode=0x1100)
        _handles.append(library)
        # Confirm the module selected by its basename is our absolute DLL.
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel.GetModuleHandleW.restype = ctypes.c_void_p
        kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        buffer = ctypes.create_unicode_buffer(32768)
        module = kernel.GetModuleHandleW('fribidi.dll')
        if not module or not kernel.GetModuleFileNameW(module, buffer, len(buffer)) or Path(buffer.value).resolve() != directory / 'fribidi.dll':
            raise CaptionRuntimeError('Caption shaping loaded an unexpected FriBidi library.')
    except OSError as exc:
        raise CaptionRuntimeError('Windows could not load the verified caption shaping library.') from exc
    _loaded = True


def require_capability():
    initialize()
    from PIL import features
    from PIL import ImageFont
    if not features.check_feature('raqm'):
        raise CaptionRuntimeError('Caption layout requires Pillow with RAQM text shaping support; no BASIC fallback is allowed.')
    # Exercise a real shaping call with Pillow's built-in scalable font.
    default = ImageFont.load_default(size=12)
    default.path.seek(0)
    shaped = ImageFont.truetype(default.path, 12, layout_engine=ImageFont.Layout.RAQM)
    if shaped.getlength('office') <= 0:
        raise CaptionRuntimeError('Caption shaping produced invalid glyph advances.')
    if (sys.platform == 'win32' or (sys.platform == 'darwin' and _loaded)) and features.version_feature('fribidi') != VERSION:
        raise CaptionRuntimeError('Pillow did not use the pinned FriBidi version.')
    return {name: features.version_feature(name) for name in ('raqm', 'fribidi', 'harfbuzz')}
