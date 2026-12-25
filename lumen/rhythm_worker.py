"""One-shot, offline adapter for a separately licensed local rhythm analyzer.

Only run as an isolated child with an approved interpreter or in tests. No user
source file is passed to the analyzer. The trust boundary is the allowlist of
reviewed bytes, *not* an attempt to sandbox arbitrary Python with builtins.
"""
from __future__ import annotations

import builtins
from contextlib import ExitStack
import ctypes
import hashlib
import json
import math
import os
import stat
import struct
import sys
import unicodedata
from types import SimpleNamespace
import warnings


_RATE = 12_000
_MAX_BYTES = 120 * _RATE * 4
_LIMIT = 512 * 1024
# PeterRenYP/kadianskill 2a5210534baff7fb6d95cfe038a0c1599af5527b.
# No files from this optional dependency ship with the application.
_SCRIPTS = {
    'musicmap': (19479, 'b0c4fae09ba1c496a41c8063f53a42fbb369d8371029cb786f6e1aafd0f49d1b'),
    'meter': (5655, '094ebf08f1ab6b05f20c738e5e80274c4d24e39d9d8b2eeb3da9930ed25568ed'),
    'beat': (14240, '06efdd7a38665306abdc0cfa70c09371f0d9498f2eb0fed44bce4dd44d90f0b7'),
}
_ROLES = {'静段': 'silent', '渐强': 'build', '收束': 'release',
          '高能': 'high', '平稳': 'steady', '舒缓': 'calm'}


def _require(ok):
    if not ok:
        raise ValueError("Invalid rhythm analysis")


# Darwin <sys/mount.h> statfs64, as used by the work cache. Keep this
# worker self-contained when invoked by filename without application imports.
_FS_SIZE = 2168
_MNT_LOCAL = 0x1000
_MNT_NOWAIT = 2


def _local_record(record):
    flags, = struct.unpack_from('=I', record, 64)
    return bool(flags & _MNT_LOCAL) and record[1112:1136].startswith(b'/dev/disk')


def _require_local(fd):
    _require(sys.platform == 'darwin')
    info = ctypes.create_string_buffer(_FS_SIZE)
    call = getattr(ctypes.CDLL(None), 'fstatfs64', None)
    _require(call is not None and call(fd, info) == 0 and _local_record(info.raw))


def _mounts():
    call = getattr(ctypes.CDLL(None), 'getfsstat64', None)
    _require(call is not None)
    count = call(None, 0, _MNT_NOWAIT)
    _require(0 < count < 4096)
    table = ctypes.create_string_buffer((count + 2) * _FS_SIZE)
    n = call(table, len(table), _MNT_NOWAIT)
    _require(0 < n < count + 2)
    for i in range(n):
        record = table[i * _FS_SIZE:(i + 1) * _FS_SIZE]
        mount = os.fsdecode(record[88:1112].partition(b'\0')[0])
        _require(mount.startswith('/'))
        yield mount, _local_record(record)


def _check_local_path(path):
    # Consult cached mount records before even traversing known network mounts.
    # The subsequent descriptor checks are authoritative against mount changes.
    path = os.fspath(path)
    _require(sys.platform == 'darwin' and isinstance(path, str) and path.startswith('/')
             and not path.startswith('//') and '..' not in path.split('/') and path.isprintable())

    def normal(p):
        return unicodedata.normalize('NFD', os.path.normpath(p)).casefold().rstrip('/') + '/'

    raw = normal(path)
    data = '/system/volumes/data'
    for mount, local in _mounts():
        if not local:
            prefix = normal(mount)
            _require(not (raw.startswith(prefix) or (data + raw).startswith(prefix)
                          or raw.startswith(data + prefix)))


def _scripts(root):
    # Traverse from / with anchored directory descriptors. Never resolve a link
    # first and then trust an unrelated file opened through its original path.
    root = os.fspath(root)
    _require(isinstance(root, str) and root.startswith('/') and '\x00' not in root)
    parts = root.rstrip('/').split('/')[1:]
    _require(parts and all(p not in ('', '.', '..') for p in parts))
    _check_local_path(os.path.join(root, 'controllers', 'rhythm', 'scripts'))
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    result = {}
    with ExitStack() as close:
        directory = os.open('/', flags)
        close.callback(os.close, directory)
        _require_local(directory)
        for part in (*parts, 'controllers', 'rhythm', 'scripts'):
            directory = os.open(part, flags, dir_fd=directory)
            close.callback(os.close, directory)
            _require_local(directory)
        for key, (size, digest) in _SCRIPTS.items():
            filename = key + '.py'
            before = os.stat(filename, dir_fd=directory, follow_symlinks=False)
            _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_size == size)
            fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, 'rb') as stream:
                _require_local(fd)
                _require(os.path.samestat(before, os.fstat(fd)))
                data = stream.read(size + 1)
                after = os.fstat(fd)
                _require(os.path.samestat(after, os.stat(filename, dir_fd=directory, follow_symlinks=False))
                         and after.st_nlink == 1 and before.st_mtime_ns == after.st_mtime_ns)
            _require(len(data) == size and hashlib.sha256(data).hexdigest() == digest)
            result[key] = data
    return result


def _verified(root):
    try:
        return _scripts(root)
    except (OSError, TypeError, ValueError, AttributeError, NotImplementedError):
        pass
    raise ValueError("Local rhythm analyzer missing or unverified")


def verify_root(root):
    """Read and authenticate all three files without importing or executing any."""
    _verified(root)


def _math_view(np):
    # Keep lazy numeric dependencies visible to the frozen app's importer.
    from numpy.fft import irfft, rfft
    from numpy.lib.stride_tricks import sliding_window_view
    from numpy.linalg import norm

    names = (
        'abs arange argmax argsort array asarray bincount clip column_stack concatenate '
        'convolve cumsum delete diff dot exp flatnonzero frombuffer full hanning inf '
        'interp isfinite log log1p log2 max maximum mean median min minimum ones pad '
        'percentile r_ rint roll round searchsorted sqrt std sum zeros'
    ).split()
    return SimpleNamespace(
        **{key: getattr(np, key) for key in names},
        fft=SimpleNamespace(rfft=rfft, irfft=irfft),
        linalg=SimpleNamespace(norm=norm),
        lib=SimpleNamespace(stride_tricks=SimpleNamespace(
            sliding_window_view=sliding_window_view)),
    )


class _SingleRead:
    """Accept exactly one request for the already decoded, selected PCM."""
    PIPE = object()

    def __init__(self, pcm, duration):
        self.pcm = pcm
        self.expected = [
            'memory', '-nostdin', '-v', 'error', '-ss', '0', '-i', 'selected',
            '-t', str(duration), '-map', '0:a:0', '-ac', '1', '-ar', str(_RATE),
            '-f', 'f32le', '-',
        ]

    def run(self, args, *, stdout, stderr):
        _require(self.pcm is not None and args == self.expected and
                 stdout is self.PIPE and stderr is self.PIPE)
        raw, self.pcm = self.pcm, None
        return SimpleNamespace(returncode=0, stdout=raw, stderr=b'')


def _run(verified, pcm, duration, np):
    reader = _SingleRead(pcm, duration)
    available = {
        'numpy': _math_view(np),
        'math': SimpleNamespace(ceil=math.ceil, exp=math.exp, isfinite=math.isfinite, sqrt=math.sqrt),
        'subprocess': SimpleNamespace(PIPE=reader.PIPE, run=reader.run),
        # The unused report writer has no filesystem or CSV API.
        'csv': SimpleNamespace(),
        'pathlib': SimpleNamespace(Path=None),
    }

    def lookup(name, globals=None, locals=None, fromlist=(), level=0):
        # ndarray reductions may consult the already-loaded NumPy machinery
        # via the caller's import function, including in isolated CPython.
        if not level and name in ('numpy._core._methods', 'numpy.core._methods') and name in sys.modules:
            return sys.modules[name]
        _require(not level and name in available)
        return available[name]

    names = ('ValueError abs all any bool dict enumerate float int len max min next '
             'range round set slice sorted str sum tuple zip').split()
    safe = {key: getattr(builtins, key) for key in names}
    safe['__import__'] = lookup
    package = 'controllers.rhythm.scripts'
    # Execute the very bytes that were authenticated. No path hooks, __init__
    # files, bytecode caches, working directory imports or global module changes.
    for key in _SCRIPTS:
        scope = {'__builtins__': safe.copy(), '__name__': package + '.' + key}
        code = compile(verified[key], '<local-rhythm-' + key + '>', 'exec', dont_inherit=True)
        exec(code, scope)
        if key == 'musicmap':
            available[package] = SimpleNamespace(musicmap=SimpleNamespace(**scope))
        elif key == 'meter':
            available[package + '.meter'] = SimpleNamespace(annotate=scope['annotate'])
    track = scope['analyze']('memory', 'selected', 0, duration)
    _require(reader.pcm is None)
    return track


def _number(v, lower=0., upper=1.):
    from numbers import Real
    _require(isinstance(v, Real) and not isinstance(v, bool))
    result = float(v)
    _require(math.isfinite(result) and lower <= result <= upper)
    return result


def _tempo(v):
    return None if v is None else _number(v, 1, 1000)


def _response(raw, pcm, warning_count):
    samples = len(pcm) // 4
    duration = samples / _RATE
    end = round(duration, 6)
    _require(raw['source'] in ('auto', 'fallback') and
             _number(raw['duration'], 0, 120) == end)
    fallback = raw['source'] == 'fallback'
    confidence = _number(raw['confidence'])
    _require(not fallback or confidence == 0.)
    _require(len(raw['beats']) == len(raw['events']) <= 2048 and
             1 <= len(raw['sections']) <= 2048)
    events = []
    last_grid = last_hit = -1.
    for t, item in zip(raw['beats'], raw['events']):
        grid = _number(t, 0, duration)
        _require(last_grid < grid < duration)
        last_grid = grid
        impact, band = item['impact_at'], item['impact_band']
        band_at = None
        if impact is None:
            _require(band is None)
        else:
            _require(not fallback and band in ('low', 'mid', 'high'))
            impact = _number(impact, 0, duration)
            band_at = _number(item[band + '_at'], 0, duration)
            _require(last_hit < impact < duration and impact == band_at and
                     abs(impact - grid) <= .09)
            last_hit = impact
        events.append(dict(grid=grid, impact=impact, band=band, band_at=band_at,
                           confidence=_number(item['confidence']), bpm=_tempo(item['bpm']),
                           strength=_number(item['strength'])))
    sections = []
    cursor = 0.
    for item in raw['sections']:
        start = _number(item['start'], 0, end)
        stop = _number(item['end'], 0, end)
        _require(start == cursor and stop > start)
        sections.append(dict(start=start, end=duration if stop == end else stop,
                             role=_ROLES[item['role']], energy=_number(item['energy']),
                             confidence=_number(item['confidence']), bpm=_tempo(item['bpm'])))
        cursor = stop
    _require(cursor == end)
    return dict(version=1, pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                samples=samples, warnings=warning_count, source=raw['source'],
                bpm=_number(raw['bpm'], 1, 1000), confidence=confidence,
                events=events, sections=sections)


def _encode(obj):
    raw = json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(',', ':')).encode('ascii')
    _require(len(raw) <= _LIMIT)
    return raw


def analyze(root, pcm_bytes):
    """Consume only complete mono little-endian 12 kHz float samples."""
    _require(type(pcm_bytes) is bytes and 0 < len(pcm_bytes) <= _MAX_BYTES and
             len(pcm_bytes) % 4 == 0)
    verified = _verified(root)
    import numpy as np
    pcm = np.frombuffer(pcm_bytes, dtype='<f4')
    _require(np.isfinite(pcm).all())
    try:
        with warnings.catch_warnings(record=True) as caught, np.errstate(all='warn'):
            warnings.simplefilter('always', RuntimeWarning)
            track = _run(verified, pcm_bytes, len(pcm) / _RATE, np)
        count = sum(issubclass(w.category, RuntimeWarning) for w in caught)
        # A floating point warning may be emitted even on clean calibration
        # buffers. Fail closed on non-finite results, including unused fields.
        json.dumps(track, allow_nan=False, ensure_ascii=True)
        result = _response(track, pcm_bytes, count)
        _encode(result)
        return result
    except Exception:
        pass
    raise ValueError('Local rhythm analysis failed')


def main(argv):
    try:
        _require(len(argv) == 1)
        # A windowed macOS build may set the Python streams to None even
        # when the parent supplied pipes at the standard descriptors.
        payload = bytearray()
        while len(payload) <= _MAX_BYTES:
            block = os.read(0, min(65536, _MAX_BYTES + 1 - len(payload)))
            if not block:
                break
            payload.extend(block)
        _require(0 < len(payload) <= _MAX_BYTES)
        out = memoryview(_encode(analyze(argv[0], bytes(payload))))
        while out:
            count = os.write(1, out)
            _require(count > 0)
            out = out[count:]
        return 0
    except Exception:
        return 2


def _restrict(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.exec', 'os.spawn', 'os.posix_spawn',
                         'os.fork', 'os.system', 'os.startfile', 'pty.spawn')):
        raise PermissionError('Offline worker')


def isolated_main(argv):
    """Entry point only for a disposable process, including frozen builds."""
    sys.addaudithook(_restrict)
    return main(argv)


if __name__ == '__main__':
    raise SystemExit(isolated_main(sys.argv[1:]))
