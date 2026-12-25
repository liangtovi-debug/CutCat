"""Pinned local work folders. Never sweep a selected directory or resume old jobs."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import struct
import sys
from threading import RLock


_MESSAGES = {
    'unsafe': 'Choose an existing local folder without links, inside a mounted volume.',
    'changed': 'The work folder was disconnected or replaced. Reselect it before continuing.',
    'space': 'Not enough free space in the selected work folder.',
    'unavailable': 'The work folder is unavailable. Check its permissions and volume.',
    'cleanup': 'Temporary files were retained. Check the work folder before removing them.',
}


class WorkCacheError(OSError):
    def __init__(self, code):
        self.code = code
        super().__init__(_MESSAGES[code])


@contextmanager
def _errors(default='unavailable'):
    try:
        yield
    except WorkCacheError:
        raise
    except OSError as exc:
        code = default
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            code = 'space'
        elif isinstance(exc, (FileNotFoundError, NotADirectoryError)) or exc.errno in (
                errno.ESTALE, errno.ELOOP, errno.ENODEV):
            code = 'changed'
        raise WorkCacheError(code) from None


def _path(value):
    try:
        raw = os.fspath(value)
        if (not isinstance(raw, str) or not raw.isprintable() or '\\' in raw
                or not raw.startswith('/') or raw.startswith('//') or len(raw.encode()) > 4096):
            raise WorkCacheError('unsafe')
        path = Path(raw)
    except (TypeError, UnicodeError):
        raise WorkCacheError('unsafe') from None
    if (len(path.parts) < 2 or '..' in path.parts
            or (sys.platform == 'darwin' and path.parts[1].casefold() == 'volumes' and len(path.parts) <= 3)):
        raise WorkCacheError('unsafe')
    return path


def _mac_volume(fd):
    # Darwin <sys/mount.h> struct statfs64. statvfs alone omits MNT_LOCAL.
    libc = ctypes.CDLL(None, use_errno=True)
    fs = ctypes.create_string_buffer(4096)
    call = getattr(libc, 'fstatfs64', None)
    if call is None or call(fd, fs):
        raise WorkCacheError('unavailable')
    flags, = struct.unpack_from('=I', fs, 64)
    kind = fs.raw[72:88].partition(b'\0')[0]
    if not flags & 0x1000 or not fs.raw[1112:1136].startswith(b'/dev/disk'):
        raise WorkCacheError('unsafe')
    # Device numbers can be recycled after disconnect. Pin a digest of
    # ATTR_VOL_INFO | ATTR_VOL_UUID without persisting a raw volume identifier.
    attrs = struct.pack('=HHIIIII', 5, 0, 0, 0x80040000, 0, 0, 0)
    buf = ctypes.create_string_buffer(20)
    if (libc.fgetattrlist(fd, attrs, buf, len(buf), 0)
            or struct.unpack_from('=I', buf)[0] != 20 or not any(buf.raw[4:])):
        raise WorkCacheError('unavailable')
    return hashlib.sha256(kind + buf.raw[4:]).hexdigest(), kind == b'exfat'


def _volume(fd):
    if sys.platform == 'darwin':
        return _mac_volume(fd)
    if sys.platform.startswith('linux'):
        # Use the descriptor's actual mount even on bind-mounted paths.
        with open(f'/proc/self/fdinfo/{fd}', encoding='ascii') as info:
            mount = next((row.split()[1] for row in info if row.startswith('mnt_id:')), None)
        with open('/proc/self/mountinfo', 'rb') as mounts:
            for line in mounts:
                if mount and line.startswith(mount.encode() + b' '):
                    kind = line.split(b' - ', 1)[1].split()[0]
                    if kind in (b'ext4', b'ext3', b'xfs', b'btrfs', b'zfs', b'tmpfs', b'overlay'):
                        return hashlib.sha256(kind + mount.encode()).hexdigest(), False
                    break
    raise WorkCacheError('unsafe')


def _identity(info):
    return (info.st_dev, info.st_ino, int(getattr(info, 'st_birthtime', 0) * 1_000_000))


def _bytes_free(fd, min_free):
    if type(min_free) is not int or min_free < 0:
        raise WorkCacheError('unsafe')
    fs = os.fstatvfs(fd)
    if fs.f_flag & os.ST_RDONLY or not os.access('.', os.W_OK | os.X_OK, dir_fd=fd):
        raise WorkCacheError('unavailable')
    free = fs.f_bavail * (fs.f_frsize or fs.f_bsize)
    if free < min_free:
        raise WorkCacheError('space')
    return free


def _open_dir(name, parent=None):
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


@contextmanager
def _walk(path):
    if os.name != 'posix' or sys.platform not in ('darwin', 'linux'):
        raise WorkCacheError('unavailable')
    fd = _open_dir('/')
    try:
        for index, part in enumerate(path.parts[1:], 1):
            before = os.fstat(fd)
            next_fd = _open_dir(part, fd)
            os.close(fd)
            fd = next_fd
            info = os.fstat(fd)
            if sys.platform == 'darwin' and path.parts[1].casefold() == 'volumes':
                if index == 2 and info.st_dev == before.st_dev:
                    raise WorkCacheError('changed')
        if info.st_dev != before.st_dev or info.st_ino == before.st_ino:
            raise WorkCacheError('unsafe')  # filesystem root
        if not info.st_mode & 0o222:
            raise WorkCacheError('unavailable')
        yield fd
    finally:
        os.close(fd)


@dataclass(frozen=True)
class WorkspaceRoot:
    path: Path
    device: int
    inode: int
    _born: int
    _volume_id: str

    @classmethod
    def capture(cls, path):
        path = _path(path)
        with _errors(), _walk(path) as fd:
            volume, _ = _volume(fd)
            root = cls(path, *_identity(os.fstat(fd)), volume)
            _bytes_free(fd, 0)
        root.check()
        return root

    def dump(self):
        return json.dumps([1, str(self.path), self.device, self.inode, self._born, self._volume_id],
                          ensure_ascii=True, separators=(',', ':'))

    @classmethod
    def _decode(cls, text):
        if not isinstance(text, str) or not 0 < len(text) <= 32768:
            raise WorkCacheError('unsafe')
        try:
            fields = json.loads(text)
        except (ValueError, RecursionError):
            raise WorkCacheError('unsafe') from None
        if (not isinstance(fields, list) or len(fields) != 6 or type(fields[0]) is not int
                or fields[0] != 1 or any(type(n) is not int or n < 0 or n >= 2**64 for n in fields[2:5])
                or not isinstance(fields[5], str) or not re.fullmatch('[a-f0-9]{64}', fields[5])):
            raise WorkCacheError('unsafe')
        root = cls(_path(fields[1]), *fields[2:])
        if root.dump() != text:
            raise WorkCacheError('unsafe')
        return root

    @classmethod
    def display_path(cls, text):
        """For the settings panel, including a drive currently disconnected."""
        return cls._decode(text).path

    @classmethod
    def load(cls, text):
        root = cls._decode(text)
        root.check()
        return root

    @contextmanager
    def _open(self, min_free):
        with _errors(), _walk(_path(self.path)) as fd:
            volume, exfat = _volume(fd)
            if (_identity(os.fstat(fd)) != (self.device, self.inode, self._born)
                    or volume != self._volume_id):
                raise WorkCacheError('changed')
            yield fd, _bytes_free(fd, min_free), exfat

    def check(self, min_free=0):
        with self._open(min_free) as (_, free, _):
            return free

    def temporary(self, prefix='cutcat-', *, min_free=0, allowed=None):
        if (not isinstance(prefix, str) or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,80}', prefix)
                or prefix == '.' or prefix.startswith(('..', '._'))
                or (allowed is not None and not callable(allowed))):
            raise WorkCacheError('unsafe')
        with self._open(min_free) as (parent, _, exfat):
            for _ in range(12):
                name = prefix + secrets.token_hex(16)
                if _stat(parent, '._' + name) is not None:
                    continue
                try:
                    os.mkdir(name, 0o700, dir_fd=parent)
                except FileExistsError:
                    continue
                break
            else:
                raise WorkCacheError('unavailable')
            before = _stat(parent, name)
            fd = _open_dir(name, parent)
            try:
                _private(before, os.fstat(fd), self.device)
                if os.listdir(fd):
                    raise WorkCacheError('changed')
                sidecar = _sidecar(parent, name, self.device, exfat)
                temp = _Temporary(self, name, fd, before, sidecar, allowed)
            except BaseException:
                os.close(fd)
                raise
            try:
                temp.check(min_free)
            except BaseException as exc:
                temp.__exit__(type(exc), exc, exc.__traceback__)
                raise
            return temp


def _stat(parent, name):
    try:
        return os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _private(before, current, device):
    if (before is None or current is None or not stat.S_ISDIR(current.st_mode)
            or current.st_dev != device or current.st_uid != os.geteuid()
            or stat.S_IMODE(current.st_mode) != 0o700 or _identity(before) != _identity(current)):
        raise WorkCacheError('changed')


def _regular(info, device):
    if (info is None or info.st_dev != device or not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid() or info.st_nlink != 1):
        raise WorkCacheError('cleanup')
    return _identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _sidecar(fd, name, device, exfat):
    side = '._' + name
    info = _stat(fd, side)
    if info is None:
        return None
    if not exfat or not 50 <= info.st_size <= 1024**2:
        raise WorkCacheError('cleanup')
    identity = _regular(info, device)
    child = os.open(side, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        if _regular(os.fstat(child), device) != identity:
            raise WorkCacheError('cleanup')
        raw = os.read(child, 50)
        # Finder info and resource fork, as synthesized by macOS on exFAT.
        if (len(raw) != 50 or raw[:26] != b'\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        \x00\x02'
                or _regular(os.fstat(child), device) != identity):
            raise WorkCacheError('cleanup')
        x, start, size, y, offset, length = struct.unpack('>6I', raw[26:])
        if (x, start, y, offset, offset + length) != (9, 50, 2, 50 + size, info.st_size):
            raise WorkCacheError('cleanup')
    finally:
        os.close(child)
    return identity


def _names(fd):
    names = set(os.listdir(fd))
    regular = {n for n in names if not n.startswith('._')}
    if any(n[2:] not in regular for n in names - regular):
        raise WorkCacheError('cleanup')
    return regular


def _inventory(fd, allowed, device, exfat, prefix=''):
    if prefix.count('/') > 32:
        raise WorkCacheError('cleanup')
    items = {}
    for name in _names(fd):
        rel = prefix + name
        if allowed is None or not allowed(rel):
            raise WorkCacheError('cleanup')
        side = _sidecar(fd, name, device, exfat)
        info = _stat(fd, name)
        if info is None:
            raise WorkCacheError('cleanup')
        if stat.S_ISDIR(info.st_mode):
            child = _open_dir(name, fd)
            try:
                if (info.st_dev != device or info.st_uid != os.geteuid()
                        or _identity(info) != _identity(os.fstat(child))):
                    raise WorkCacheError('cleanup')
                children = _inventory(child, allowed, device, exfat, rel + '/')
                items[name] = _identity(info), children, side
            finally:
                os.close(child)
        else:
            items[name] = _regular(info, device), None, side
    return items


def _remove(fd, items, device, exfat):
    if _names(fd) != items.keys():
        raise WorkCacheError('cleanup')
    for name, (identity, children, side) in items.items():
        if children is not None:
            child = _open_dir(name, fd)
            try:
                if _identity(os.fstat(child)) != identity:
                    raise WorkCacheError('cleanup')
                _remove(child, children, device, exfat)
            finally:
                os.close(child)
        if _sidecar(fd, name, device, exfat) != side:
            raise WorkCacheError('cleanup')
        info = _stat(fd, name)
        if children is None:
            if _regular(info, device) != identity:
                raise WorkCacheError('cleanup')
            os.unlink(name, dir_fd=fd)
        else:
            if info is None or not stat.S_ISDIR(info.st_mode) or _identity(info) != identity:
                raise WorkCacheError('cleanup')
            os.rmdir(name, dir_fd=fd)
        # macOS manages the sidecar. Never separately unlink a sibling.
        if _stat(fd, '._' + name) is not None:
            raise WorkCacheError('cleanup')


class _Temporary:
    """A private per-job directory. Writers must finish before cleanup.

    The allow-list describes names reserved for the current job. A same-user
    file deliberately placed under an exact allowed name cannot be distinguished
    from an actual output. Call abandon() on a suspected conflict.
    """
    def __init__(self, root, name, fd, before, sidecar, allowed):
        self._root = root
        self._name = name
        self._before = before
        self._sidecar = sidecar
        self._allowed = allowed
        self._lock = RLock()
        self._leases = 0
        self._fd = fd

    @property
    def name(self):
        return str(self.root.path / self._name)

    @property
    def root(self):
        return self._root

    def _verify(self, parent, exfat):
        if self._fd is None:
            raise WorkCacheError('changed')
        _private(self._before, os.fstat(self._fd), self.root.device)
        _private(self._before, _stat(parent, self._name), self.root.device)
        if _sidecar(parent, self._name, self.root.device, exfat) != self._sidecar:
            raise WorkCacheError('changed')

    def check(self, min_free=0, *, contents=False):
        with self._lock, self.root._open(min_free) as (parent, free, exfat):
            self._verify(parent, exfat)
            if contents:
                _inventory(self._fd, self._allowed, self.root.device, exfat)
                self._verify(parent, exfat)
            return free

    @contextmanager
    def open_fd(self):
        with self._lock, _errors():
            self.check()
            fd = os.dup(self._fd)
            self._leases += 1
        try:
            yield fd
        finally:
            with self._lock:
                self._leases -= 1
                os.close(fd)

    @property
    def closed(self):
        return self._fd is None

    def abandon(self):
        with self._lock, _errors():
            if self._fd is not None:
                fd, self._fd = self._fd, None
                os.close(fd)

    def cleanup(self):
        with self._lock:
            if self._fd is None:
                return
            if self._leases:
                raise WorkCacheError('cleanup')
            try:
                with self.root._open(0) as (parent, _, exfat):
                    self._verify(parent, exfat)
                    items = _inventory(self._fd, self._allowed, self.root.device, exfat)
                    self._verify(parent, exfat)
                    _remove(self._fd, items, self.root.device, exfat)
                    self._verify(parent, exfat)
                    os.rmdir(self._name, dir_fd=parent)
                    if _stat(parent, '._' + self._name) is not None:
                        raise WorkCacheError('cleanup')
            finally:
                self.abandon()

    def __enter__(self):
        self.check()
        return self.name

    def __exit__(self, kind, exc, traceback):
        try:
            self.cleanup()
        except WorkCacheError as error:
            if exc is None:
                raise
            exc.add_note(str(error))

    def __del__(self):
        # No deletion from a finalizer or after interpreter shutdown.
        if getattr(self, '_fd', None) is not None:
            self.abandon()
