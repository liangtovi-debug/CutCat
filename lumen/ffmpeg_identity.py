"""Passive, local-only inspection. A binary format or a digest alone is not consent."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import errno
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import stat
import struct
import sys
import unicodedata

from .file_identity import is_plain_file, path_matches_descriptor, same_file_state

BAD_PATH = 'Select valid ffmpeg and ffprobe executable files.'
WRONG_PAIR = 'Choose two different tools from the same installation.'
FORMAT = 'Choose local executables for this computer and architecture.'
ACCESS = 'The tools or their folder have unsafe permissions or links.'
CHANGED = 'The tools or settings changed. Check them again.'
CONFIG = 'Cannot update FFmpeg settings. Check file ownership and permissions.'
CONSENT = 'Confirm that you trust both programs before running them.'
MISSING = 'A complete local FFmpeg pair was not found.'
OVERRIDE = 'External FFmpeg environment overrides are active. Remove both overrides and restart before switching tools.'
ROLES = ('ffmpeg', 'ffprobe')
# Approval for this particular pre-existing external build, including its 19
# relocated dylibs. No executables, downloads or installers are supplied here.
PRIVATE_DIGESTS = (
    '4bdeb4d8a8fd77821d1e86a99a20a5fac3dc167e8ab55b00bdb858e066b22d00',
    '6a9985f4c295ff64e4d81455a5a624d004f861d11f5335d1ccde269da8e6c9e5',
)
_RECEIPT = '50358e24a516b67ab4562a7458e8a91d0d04755054558b42fa9e377b4fe4f29b'


def cancelled(event):
    if event is not None and event.is_set():
        raise InterruptedError()


def windows_path(value):
    p = PureWindowsPath(value)
    return (p.is_absolute() and len(p.drive) == 2 and p.drive[0].isascii() and p.drive[0].isalpha()
            and ':' not in value[2:] and not any(c in value for c in '<>"|?*')
            and not any(n == '..' or n.endswith((' ', '.')) or PureWindowsPath(n).is_reserved()
                        for n in p.parts[1:]))


def local_path(value):
    value = os.fspath(value)
    if (not isinstance(value, str) or not value or len(value) > 4096 or value != value.strip()
            or any(unicodedata.category(c) in ('Cf', 'Cc', 'Cs', 'Zl', 'Zp') for c in value)
            or value.startswith(('//', '\\\\')) or '://' in value):
        raise ValueError(BAD_PATH)
    if os.name == 'nt':
        from .preview_file_input import _kernel
        if not windows_path(value) or _kernel.GetDriveTypeW(Path(value).anchor) not in (2, 3):
            raise ValueError(BAD_PATH)
    p = Path(value)
    if not p.is_absolute() or '..' in p.parts:
        raise ValueError(BAD_PATH)
    if sys.platform == 'darwin':
        if len(p.parts) > 1 and p.parts[1] in ('tmp', 'var'):
            p = Path('/private', *p.parts[1:])
        if len(p.parts) > 1 and p.parts[1].casefold() in ('net', 'network', 'volumes'):
            raise ValueError(ACCESS)
    return p


@lru_cache(maxsize=1)
def _acl_lib():
    lib = ctypes.CDLL(None, use_errno=True)
    ptr = ctypes.c_void_p
    lib.acl_get_link_np.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.acl_get_link_np.restype = ptr
    lib.acl_get_entry.argtypes = [ptr, ctypes.c_int, ctypes.POINTER(ptr)]
    lib.acl_get_tag_type.argtypes = [ptr, ctypes.POINTER(ctypes.c_int)]
    lib.acl_free.argtypes = [ptr]
    return lib


@lru_cache(maxsize=1)
def _system_volume():
    # Darwin statfs64 (sys/mount.h) has f_flags at 64 and f_fstypename
    # at 72. Require a local APFS system volume; reject removable/network
    # mounts where reported ownership, change time or ACLs may be synthetic.
    buf = ctypes.create_string_buffer(4096)
    if (_acl_lib().statfs64(b'/', buf) != 0 or not struct.unpack_from('=I', buf.raw, 64)[0] & 0x1000
            or buf.raw[72:77] != b'apfs\0'):
        raise ValueError(ACCESS)
    return os.stat('/').st_dev


def _darwin_acl(path):
    """Reject extra allow entries. Standard home folders have deny-delete ACLs."""
    lib = _acl_lib()
    ctypes.set_errno(0)
    acl = lib.acl_get_link_np(os.fsencode(path), 0x100)  # ACL_TYPE_EXTENDED
    if not acl:
        if ctypes.get_errno() == errno.ENOENT:  # Darwin reports no extended ACL.
            return
        raise ValueError(ACCESS)
    try:
        entry, tag = ctypes.c_void_p(), ctypes.c_int()
        for n in range(170):
            ctypes.set_errno(0)
            if lib.acl_get_entry(acl, -1 if n else 0, ctypes.byref(entry)) != 0:
                if ctypes.get_errno() == errno.EINVAL:  # end of valid list
                    return
                break
            if lib.acl_get_tag_type(entry, ctypes.byref(tag)) != 0 or tag.value != 2:
                break
        raise ValueError(ACCESS)
    finally:
        lib.acl_free(acl)


def _permissions(path, info, *, directory=False):
    if getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError(ACCESS)
    if os.name == 'nt':
        return
    if info.st_uid not in (0, os.getuid()):
        raise ValueError(ACCESS)
    if info.st_mode & 0o022:
        # Standard sticky temporary parent and administrator-owned brew
        # prefix. Never accept a writable executable or a writable keg bin.
        sticky = directory and info.st_uid == 0 and info.st_mode & stat.S_ISVTX
        brew = (directory and sys.platform == 'darwin' and info.st_gid == 80
                and not info.st_mode & 0o002 and str(path) in
                ('/opt/homebrew', '/opt/homebrew/Cellar', '/usr/local', '/usr/local/Cellar'))
        if not (sticky or brew):
            raise ValueError(ACCESS)
    if sys.platform == 'darwin':
        if info.st_dev != _system_volume():
            raise ValueError(ACCESS)
        _darwin_acl(path)


def folder(path):
    """Walk from the root, never following a redirected parent."""
    for item in (*reversed(path.parents), path):
        info = item.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(ACCESS)
        _permissions(item, info, directory=True)
    return info


def _plain(path, info, *, executable):
    if not is_plain_file(info) or info.st_nlink != 1 or not info.st_ino:
        raise ValueError(ACCESS)
    _permissions(path, info)
    if executable and (not os.access(path, os.X_OK) or info.st_mode & (stat.S_ISUID | stat.S_ISGID)):
        raise ValueError(BAD_PATH)


def _native_header(stream, size, system, machine):
    """Bounded native-header preflight only. Never load or execute this image."""
    machine = machine.lower()
    arm = machine in ('arm64', 'aarch64')
    if not arm and machine not in ('x86_64', 'amd64'):
        return False

    def read(start, count):
        if start < 0 or start + count > size:
            raise ValueError(FORMAT)
        stream.seek(start)
        data = stream.read(count)
        if len(data) != count:
            raise ValueError(FORMAT)
        return data

    first = read(0, 64)
    if system == 'win32':
        if first[:2] != b'MZ':
            return False
        offset = int.from_bytes(first[60:64], 'little')
        if not 64 <= offset <= 1024 * 1024:
            return False
        pe = read(offset, 112)
        flags = int.from_bytes(pe[22:24], 'little')
        return (pe[:4] == b'PE\0\0' and int.from_bytes(pe[4:6], 'little') == (0xaa64 if arm else 0x8664)
                and bool(flags & 2) and not flags & 0x2000 and pe[24:26] == b'\x0b\x02'
                and bool(int.from_bytes(pe[40:44], 'little')))
    if system.startswith('linux'):
        return (first[:6] == b'\x7fELF\x02\x01' and first[16:18] in (b'\x02\0', b'\x03\0')
                and int.from_bytes(first[18:20], 'little') == (183 if arm else 62)
                and bool(int.from_bytes(first[24:32], 'little')))
    if system != 'darwin':
        return False
    cpu = 0x100000c if arm else 0x1000007
    base, span = 0, size
    if first[:4] in (b'\xca\xfe\xba\xbe', b'\xca\xfe\xba\xbf'):
        count = int.from_bytes(first[4:8], 'big')
        if not 1 <= count <= 32:
            return False
        wide = first[3] == 191
        step = 32 if wide else 20
        for i in range(count):
            arch = read(8+i*step, step)
            if int.from_bytes(arch[:4], 'big') == cpu:
                base, span = struct.unpack_from('>QQ' if wide else '>II', arch, 8)
                break
        if base < 8+count*step or base+span > size:
            return False
    magic, kind, _, filetype, commands, extent = struct.unpack('<6I', read(base, 24))
    if (magic != 0xfeedfacf or kind != cpu or filetype != 2 or not 1 <= commands <= 2048
            or not commands*8 <= extent <= min(span-32, 1024*1024)):
        return False
    data = read(base+32, extent)
    index = 0
    entry = False
    for _ in range(commands):
        if index+8 > extent:
            return False
        opcode, length = struct.unpack_from('<II', data, index)
        if length < 8 or length % 8 or index+length > extent:
            return False
        if opcode == 0x80000028 and length == 24:  # LC_MAIN
            offset = struct.unpack_from('<Q', data, index+8)[0]
            entry = 32+extent <= offset < span
        if opcode == 0x32 and (length < 24 or struct.unpack_from('<I', data, index+8)[0] != 1):
            return False  # LC_BUILD_VERSION must target macOS
        index += length
    return entry and index == extent


@dataclass(frozen=True, eq=False)
class Stamp:
    path: Path
    info: os.stat_result
    digest: str

    __hash__ = None

    def __eq__(self, other):
        # Reads can advance atime. Only content, permissions, and identity
        # participate in freshness, never access timestamps.
        return (isinstance(other, Stamp) and self.path == other.path and self.digest == other.digest
                and self.info.st_mode == other.info.st_mode and same_file_state(self.info, other.info))

    def check(self):
        now = self.path.lstat()
        if (not same_file_state(self.info, now) or now.st_mode != self.info.st_mode
                or now.st_nlink != 1 or not is_plain_file(now)):
            raise ValueError(CHANGED)


def read_checked(path, *, executable=False, limit=16384, cancel=None):
    """Open once and bind a full digest to the checked path and descriptor."""
    initial = path.lstat()
    _plain(path, initial, executable=executable)
    if initial.st_size > limit:
        raise ValueError(BAD_PATH)
    if os.name == 'nt':
        from .preview_file_input import _open_shared
        reader = _open_shared(path, initial)
    else:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        reader = os.fdopen(fd, 'rb', buffering=0)
    with reader:
        before = os.fstat(reader.fileno())
        if not path_matches_descriptor(initial, before):
            raise ValueError(CHANGED)
        if executable:
            if not _native_header(reader, before.st_size, sys.platform, platform.machine()):
                raise ValueError(FORMAT)
            reader.seek(0)
        remaining = initial.st_size
        digest = hashlib.sha256()
        small = bytearray()
        while remaining:
            cancelled(cancel)
            chunk = reader.read(min(16 * 1024**2, remaining))
            if not chunk:
                raise ValueError(CHANGED)
            digest.update(chunk)
            if limit <= 16384:
                small.extend(chunk)
            remaining -= len(chunk)
        if reader.read(1) or not same_file_state(before, os.fstat(reader.fileno())):
            raise ValueError(CHANGED)
    stamp = Stamp(path, initial, digest.hexdigest())
    stamp.check()
    return stamp, bytes(small)


def private_closure(parent, cancel):
    proof, raw = read_checked(parent / 'verification.json', cancel=cancel)
    if proof.digest != _RECEIPT:
        raise ValueError(CHANGED)
    manifest = json.loads(raw)
    if (len(manifest) != 21 or tuple(manifest['bin/'+n] for n in ROLES) != PRIVATE_DIGESTS):
        raise ValueError(CHANGED)
    lib = parent / 'lib'
    folder(lib)
    files = [proof]
    for name, expected in manifest.items():
        if name.startswith('lib/'):
            item, _ = read_checked(parent / name, limit=128*1024**2, cancel=cancel)
            if item.digest != expected:
                raise ValueError(CHANGED)
            files.append(item)
    return tuple(files)
