"""Stage a sequence on the target disk and exclusively publish complete frames.

Never recursively remove the destination or the staging area. On POSIX keep
directory handles open for all file operations, including rollback after a
rename. On exFAT a new name can be visible during the final exclusive copy.
There is no crash-atomic multi-file transaction for an existing directory.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import errno
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
from uuid import uuid4

from .archive_publish import _move
from .file_identity import is_plain_file, path_matches_descriptor, same_file_state
from .render import ExportCancellation, RenderCancelled, RenderError

_UNSAFE = 'Choose a local PNG folder without links.'
_MOVED = 'PNG sequence folder changed or disconnected.'
_FULL = 'Not enough disk space for the PNG sequence.'
_BAD_FRAME = 'PNG sequence frame data or count is invalid.'
_FAILED = 'Could not save the PNG sequence. Check the folder and permissions.'
_LONG = 'PNG filename prefix is too long. Choose a shorter prefix.'
_EMPTY = 'Choose an empty folder for PNG image sequence export.'
_BLOCK = 1024 ** 2


def png_prefix(prefix):
    return ''.join(c for c in (prefix or '') if c.isalnum() or c in '_-') or 'frame_'


def _space(directory, width, height, bit_depth):
    # A filter byte per row, zlib overhead and room for PNG metadata. exFAT
    # can allocate an entire cluster for a 4 KiB AppleDouble companion.
    raw = height * (1 + width * 3 * (bit_depth // 8))
    upper = raw + raw // 32 + 65536
    block = (os.statvfs(directory).f_frsize or 4096) if hasattr(os, 'statvfs') else 65536
    allocated = ((upper + block - 1) // block + 2) * block
    startup = sys.platform == 'darwin' and os.stat(directory).st_dev == os.stat('/private/tmp').st_dev
    return allocated, (8192 if startup else 256) * _BLOCK


def png_required_bytes(directory, count, width, height, bit_depth):
    """Upper estimate for an existing ancestor, including one copy in flight."""
    frame, reserve = _space(directory, width, height, bit_depth)
    return frame * (count + 1) + reserve


def _check_space(directory, required):
    if shutil.disk_usage(directory).free < required:
        raise RenderError(_FULL)


def _plain_dir(info):
    if getattr(info, 'st_file_attributes', 0) & 0x400 or stat.S_ISLNK(info.st_mode):
        raise RenderError(_UNSAFE)
    if not stat.S_ISDIR(info.st_mode):
        raise RenderError('PNG sequence destination must be a folder.')


class _Folder:
    """A selected directory and an optional POSIX anchor for relative operations."""

    def __init__(self, stack, path, info):
        _plain_dir(info)
        self.path = path
        self.info = info
        self.fd = None
        if os.name != 'nt':
            self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, self.fd)
            if not os.path.samestat(info, os.fstat(self.fd)):
                raise RenderError(_MOVED)
        self.owned = {}

    def check(self):
        if not os.path.samestat(self.info, self.path.lstat()):
            raise RenderError(_MOVED)

    def entry(self, name):
        if self.fd is None:
            self.check()
            return self.path / name
        return name

    def inspect(self, name):
        return os.stat(self.entry(name), dir_fd=self.fd, follow_symlinks=False)

    def names(self):
        self.check()
        return set(os.listdir(self.fd if self.fd is not None else self.path))

    def side(self, name):
        if sys.platform == 'darwin':
            try:
                return self.inspect('._' + name)
            except FileNotFoundError:
                pass
        return None

    def make_dir(self, name):
        if self.side(name) is not None:
            raise RenderError(_EMPTY)
        os.mkdir(self.entry(name), 0o700, dir_fd=self.fd)
        info = self.inspect(name)
        _plain_dir(info)
        return info, self.side(name)

    def remove_dir(self, name, info, side):
        if not os.path.samestat(info, self.inspect(name)) or not _same_side(side, self.side(name)):
            raise RenderError(_MOVED)
        os.rmdir(self.entry(name), dir_fd=self.fd)  # Only if still empty.

    def verify(self, name):
        info, side, digest = self.owned[name]
        if not same_file_state(info, self.inspect(name)) or not _same_side(side, self.side(name)):
            raise RenderError(_MOVED)
        return info, digest

    def chunks(self, name, check):
        info, expected = self.verify(name)
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        fd = os.open(self.entry(name), flags | getattr(os, 'O_BINARY', 0), dir_fd=self.fd)
        with os.fdopen(fd, 'rb', buffering=0) as stream:
            if not is_plain_file(info) or not path_matches_descriptor(info, os.fstat(fd)):
                raise RenderError(_MOVED)
            digest = hashlib.sha256()
            remaining = info.st_size
            while remaining:
                check()
                chunk = stream.read(min(_BLOCK, remaining))
                if not chunk:
                    raise RenderError(_MOVED)
                remaining -= len(chunk)
                digest.update(chunk)
                yield chunk
            if digest.digest() != expected:
                raise RenderError(_MOVED)
            self.verify(name)

    def write(self, name, chunks, check):
        if self.side(name) is not None:
            raise RenderError(_EMPTY)
        flags = os.O_CREAT | os.O_RDWR | os.O_EXCL | getattr(os, 'O_BINARY', 0)
        digest = hashlib.sha256()
        fd = os.open(self.entry(name), flags, 0o600, dir_fd=self.fd)
        with os.fdopen(fd, 'w+b', buffering=0) as stream:
            side = self.side(name)
            try:
                for chunk in chunks:
                    check()
                    written = stream.write(chunk)
                    digest.update(chunk[:written])
                    if written != len(chunk):
                        raise RenderError(_FAILED)
                os.fsync(fd)  # New exFAT inodes can be provisional until fsync.
            except BaseException as exc:
                if os.name != 'nt':
                    # On exFAT the inode can change when the last writer closes.
                    # Verify and unlink the partial file while we hold that writer.
                    _cleanup(exc, self.discard_open, name, side, stream, digest.digest())
                else:
                    _cleanup(exc, self.record, name, side, fd, digest.digest())
                raise
            self.record(name, side, fd, digest.digest())
        self.verify(name)

    def record(self, name, side, fd, digest):
        state = self.inspect(name)
        if not path_matches_descriptor(state, os.fstat(fd)):
            raise RenderError(_MOVED)
        self.owned[name] = state, side, digest

    def discard_open(self, name, side, stream, expected):
        stream.seek(0)
        digest = hashlib.sha256()
        left = os.fstat(stream.fileno()).st_size
        while left:
            chunk = stream.read(min(left, _BLOCK))
            if not chunk:
                raise RenderError(_MOVED)
            digest.update(chunk)
            left -= len(chunk)
        if (digest.digest() != expected or not _same_side(side, self.side(name))
                or not path_matches_descriptor(self.inspect(name), os.fstat(stream.fileno()))):
            raise RenderError(_MOVED)
        os.unlink(self.entry(name), dir_fd=self.fd)

    def discard(self, name):
        # An external editor may have replaced a frame. On coarse timestamp
        # filesystems even same-size in-place edits need a content check.
        for _ in self.chunks(name, lambda: None):
            pass
        self.verify(name)
        os.unlink(self.entry(name), dir_fd=self.fd)
        del self.owned[name]

    def publish(self, source, name, check):
        info, digest = source.verify(name)
        if self.side(name) is not None:
            raise RenderError(_EMPTY)
        try:
            _move(source.entry(name), self.entry(name), src_fd=source.fd, dst_fd=self.fd)
        except OSError as exc:
            if sys.platform != 'darwin' or exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            # macOS exFAT does not support RENAME_EXCL. The source remains
            # in staging until we verify the copy, bounding extra space to one frame.
            self.write(name, source.chunks(name, check), check)
            for _ in self.chunks(name, check):
                pass
            source.discard(name)
        else:
            after = self.inspect(name)
            if not os.path.samestat(info, after):
                raise RenderError(_MOVED)
            self.owned[name] = after, self.side(name), digest
            del source.owned[name]

    def verify_all(self, check):
        # A Mac exFAT directory listing can decompose Unicode. Require
        # the exact count and verify every expected file by identity below.
        expected = len(self.owned) + sum(side is not None for _, side, _ in self.owned.values())
        if len(self.names()) != expected:
            raise RenderError(_EMPTY)
        for name in self.owned:
            check()
            for _ in self.chunks(name, check):
                pass
        # A full sequence digest pass can be slow. Check the directory and
        # the early frames again before accepting the publication.
        if len(self.names()) != expected:
            raise RenderError(_EMPTY)
        for name in self.owned:
            check()
            self.verify(name)


def _same_side(before, after):
    if before is None or after is None:
        return before is after
    return is_plain_file(before) and same_file_state(before, after)


def _preflight(dest):
    if ('..' in dest.parts or str(dest).startswith(('//', '\\\\')) or any(ord(c) < 32 for c in str(dest))):
        raise RenderError(_UNSAFE)
    if sys.platform == 'darwin' and len(dest.parts) >= 2 and dest.parts[1].casefold() == 'volumes':
        if len(dest.parts) < 3 or not os.path.ismount(Path(*dest.parts[:3])):
            raise RenderError(_MOVED)
    ancestors = {}
    for path in (*reversed(dest.parents), dest):
        try:
            info = path.lstat()
        except FileNotFoundError:
            break
        _plain_dir(info)
        ancestors[path] = info
    if not ancestors:
        raise RenderError(_UNSAFE)
    if sys.platform == 'darwin':
        from PySide6.QtCore import QStorageInfo
        volume = QStorageInfo(str(next(reversed(ancestors))))
        if not volume.isValid() or not volume.isReady() or not bytes(volume.device()).startswith(b'/dev/disk'):
            raise RenderError(_UNSAFE)
    return ancestors


def _cleanup(error, action, *args):
    try:
        action(*args)
    except FileNotFoundError:
        pass
    except (OSError, RenderError):
        error.add_note('PNG sequence folder changed or disconnected.')


@contextmanager
def png_destination(output_dir, prefix, count, width, height, bit_depth, cancel=None, progress=None):
    """Yield the output directory and an emitter. Only commit after count PNGs."""
    if (any(type(v) is not int or v < 1 for v in (count, width, height, bit_depth))
            or bit_depth not in (8, 16)):
        raise RenderError(_BAD_FRAME)
    prefix = png_prefix(prefix)
    longest = f'{prefix}{count:06d}.png'
    # Also allow for the metadata filename created by macOS on exFAT.
    units = (len(os.fsencode(longest)) if os.name != 'nt'
             else len(longest.encode('utf-16-le')) // 2)
    if units > (253 if sys.platform == 'darwin' else 255):
        raise RenderError(_LONG)
    dest = Path(output_dir).expanduser().absolute()

    def check():
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')

    def report(fraction):
        if progress is not None:
            progress(fraction)

    check()
    with ExitStack() as stack:
        created = []
        staged = target = folder = None
        try:
            ancestors = _preflight(dest)
            nearest = next(reversed(ancestors))
            target = _Folder(stack, nearest, ancestors[nearest])
            if nearest == dest and target.names():
                raise RenderError(_EMPTY)
            frame, reserve = _space(nearest, width, height, bit_depth)
            _check_space(nearest, reserve + (count + 1) * frame)
            for part in dest.relative_to(nearest).parts:
                ident = target.make_dir(part)
                created.append((target, part, *ident))
                target = _Folder(stack, target.path / part, ident[0])
                ancestors[target.path] = ident[0]
            name = '.cutcat-png-' + uuid4().hex
            ident = target.make_dir(name)
            folder = (name, *ident)
            staged = _Folder(stack, dest / name, ident[0])

            def available():
                check()
                for path, info in ancestors.items():
                    if not os.path.samestat(info, path.lstat()):
                        raise RenderError(_MOVED)
                if folder is not None:
                    staged.check()

            def emit(data):
                if not active:
                    raise RenderError(_BAD_FRAME)
                available()
                index = len(staged.owned) + 1
                if type(data) is not bytes or not data or len(data) > frame or index > count:
                    raise RenderError(_BAD_FRAME)
                _check_space(dest, reserve + (count - index + 2) * frame)
                memory = memoryview(data)
                chunks = (memory[i:i + _BLOCK] for i in range(0, len(data), _BLOCK))
                staged.write(f'{prefix}{index:06d}.png', chunks, check)
                report(.85 * index / count)
                available()

            available()
            active = True
            try:
                yield dest, emit
            finally:
                active = False
            available()
            if len(staged.owned) != count:
                raise RenderError(_BAD_FRAME)
            expected = {name} if ident[1] is None else {name, '._' + name}
            if target.names() != expected:
                raise RenderError(_EMPTY)
            for index, filename in enumerate(tuple(staged.owned), 1):
                available()
                _check_space(dest, reserve + frame)
                target.publish(staged, filename, check)
                report(.85 + .14 * index / count)
            available()
            target.remove_dir(*folder)
            folder = None
            target.verify_all(check)
            available()
            if isinstance(cancel, ExportCancellation):
                cancel.begin_publication()
            report(1.)
        except BaseException as exc:
            for directory in (staged, target):
                if directory is not None:
                    for item in tuple(directory.owned):
                        _cleanup(exc, directory.discard, item)
            if folder is not None:
                _cleanup(exc, target.remove_dir, *folder)
            for parent, child, info, side in reversed(created):
                _cleanup(exc, parent.remove_dir, child, info, side)
            if isinstance(exc, OSError):
                message = _FAILED
                if exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
                    message = _FULL
                elif exc.errno == errno.ENAMETOOLONG:
                    message = _LONG
                elif isinstance(exc, FileExistsError):
                    message = _EMPTY
                elif isinstance(exc, FileNotFoundError):
                    message = _MOVED
                raise RenderError(message) from exc
            raise
