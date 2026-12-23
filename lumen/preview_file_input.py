"""Share local Windows media with disposable thumbnail and waveform readers.

FFmpeg's ordinary Windows path reader can block delete/rename. Inherit an
already open *seekable* regular file as stdin instead. The fd protocol uses
descriptor zero by default for input. A pipe cannot seek to a MOV tail index.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat

from .file_identity import is_plain_file, path_matches_descriptor


_WINDOWS = os.name == 'nt'

if _WINDOWS:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel.GetDriveTypeW.argtypes = (wintypes.LPCWSTR,)
    _kernel.GetDriveTypeW.restype = wintypes.UINT
    _kernel.CreateFileW.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.CloseHandle.restype = wintypes.BOOL
    _GENERIC_READ = 0x80000000
    _SHARE_READ_WRITE_DELETE = 1 | 2 | 4
    _OPEN_EXISTING = 3
    _OPEN_REPARSE_POINT = 0x00200000


def local_file(path):
    """Inspect on a worker. Reject UNC, device paths and mapped shares before stat."""
    target = Path(path).expanduser()
    if _WINDOWS:
        # Keep paths on a local drive, never consult a UNC host even to test
        # existence. Do not follow junctions/symlinks into a network share.
        if target.anchor and (len(target.drive) != 2 or not target.is_absolute()):
            raise OSError('Preview requires a local drive path.')
        target = Path(os.path.abspath(target))
        if (len(target.drive) != 2 or ':' in str(target)[2:] or target.is_reserved()
                or _kernel.GetDriveTypeW(target.anchor) not in (2, 3, 5, 6)):
            raise OSError('Preview requires a local drive path.')
        for directory in reversed(target.parents[:-1]):
            if directory.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError('Preview cannot follow redirected directories.')
        info = target.lstat()
    else:
        target = target.resolve(strict=True)
        info = target.stat()
    if not is_plain_file(info):
        raise OSError('Preview requires a regular local media file.')
    return target, info


def _open_shared(target, info):
    handle = _kernel.CreateFileW(str(target), _GENERIC_READ, _SHARE_READ_WRITE_DELETE,
                                 None, _OPEN_EXISTING, _OPEN_REPARSE_POINT, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # Popen duplicates only its chosen stdio handles for the child. The
        # original descriptor itself must not leak into concurrent decoders.
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _kernel.CloseHandle(handle)
        raise
    try:
        if not path_matches_descriptor(info, os.fstat(fd)):
            raise OSError('Preview input changed while opening.')
        return os.fdopen(fd, 'rb', buffering=0)
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def preview_input(command):
    """Adapt the single input at launch, without mutating the caller's command."""
    if not _WINDOWS or '-protocol_whitelist' not in command:
        yield command, None
        return
    # Thumbnail/waveform FFmpeg uses -i, FFprobe takes a trailing filename.
    source = command.index('-i') + 1 if '-i' in command else len(command) - 1
    protocols = command.index('-protocol_whitelist') + 1
    if command[protocols] != 'file,pipe':
        raise OSError('Unexpected preview input protocol list.')
    target, info = local_file(command[source])
    adapted = list(command)
    adapted[source] = 'fd:'
    # A source cannot direct the decoder to open another path or a network URL.
    adapted[protocols] = 'fd,pipe'
    with _open_shared(target, info) as stream:
        yield adapted, stream
