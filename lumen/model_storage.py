"""Model storage primitives. Only data is staged; nothing is loaded or run."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from .archive_publish import _copy_exclusive, _move, _rollback_copies, _verify_copy
from .asr import ASRCancelled, _cancelled
from .asr_model_download import InstallCancellation
from .file_identity import is_plain_file, path_matches_descriptor, same_file_state


UNSAFE = 'Choose a safe local model folder.'
MOVED = 'The model folder changed or disconnected.'
INVALID = 'Choose a regular model file of a supported size and type.'
CHANGED = 'The model file changed during transfer.'
MISMATCH = 'This model did not match the pinned release.'
CONFLICT = 'The destination already exists. Nothing was replaced.'
SPACE = 'Not enough free space on the selected volume.'
FAILED = 'Could not store the model. Check storage and permissions.'
MAX_SIZE = 8 * 1024**3


@dataclass(frozen=True)
class StorageIdentity:
    root: Path
    ancestor: Path
    device: int
    inode: int

    def check(self):
        if storage_identity(self.root) != self:
            raise ValueError(MOVED)


def storage_identity(root) -> StorageIdentity:
    """Pin the nearest existing directory, even for a brand-new library."""
    path = Path(root)
    if (not path.is_absolute() or '..' in path.parts or any(ord(c) < 32 for c in str(path))
            or str(path).startswith(('//', '\\\\'))):
        raise ValueError(UNSAFE)
    try:
        found = None
        if sys.platform == 'darwin' and len(path.parts) >= 2 and path.parts[1].casefold() == 'volumes':
            # Do not recreate a detached volume as a folder on the boot disk.
            mount = Path(*path.parts[:3])
            if len(path.parts) < 3 or not os.path.ismount(mount):
                raise ValueError(MOVED)
        for folder in (*reversed(path.parents), path):
            try:
                entry = folder.lstat()
            except FileNotFoundError:
                break
            if not stat.S_ISDIR(entry.st_mode) or getattr(entry, 'st_file_attributes', 0) & 0x400:
                raise ValueError(UNSAFE)
            found = StorageIdentity(path, folder, entry.st_dev, entry.st_ino)
        if found is None:
            raise ValueError(MOVED)
        if sys.platform == 'darwin':
            # Recheck the actual nearest directory. A secondary mount can
            # have a different device than the parent volume selected earlier.
            from PySide6.QtCore import QStorageInfo
            volume = QStorageInfo(str(found.ancestor))
            if not volume.isValid() or not volume.isReady() or not bytes(volume.device()).startswith(b'/dev/disk'):
                raise ValueError(UNSAFE)
        return found
    except OSError as exc:
        raise ValueError(MOVED) from exc


def storage_required(size, root) -> int:
    """Allow for an exclusive verified second copy on exFAT, plus headroom."""
    volume = storage_identity(root)
    system = sys.platform == 'darwin' and volume.device == os.stat('/private/tmp').st_dev
    return 2 * size + (8 * 1024**3 if system else 256 * 1024**2)


def storage_free(root) -> int:
    try:
        ancestor = storage_identity(root).ancestor
        if not os.access(ancestor, os.W_OK | os.X_OK):
            raise ValueError(UNSAFE)
        return shutil.disk_usage(ancestor).free
    except OSError as exc:
        raise ValueError(MOVED) from exc


def inspect_file(path):
    parent = storage_identity(path.parent)
    info = path.lstat()
    if not is_plain_file(info) or not 0 < info.st_size <= MAX_SIZE:
        raise ValueError(INVALID)
    return parent, info


def digest_file(path, snapshot, cancel, *, output=None, report=None):
    """Read a bounded, unchanged, non-link file, optionally teeing a copy."""
    parent, before = snapshot
    parent.check()
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
    digest = hashlib.sha256()
    total = 0
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if not is_plain_file(opened) or not path_matches_descriptor(before, opened):
            raise ValueError(CHANGED)
        while True:
            _cancelled(cancel)
            block = stream.read(min(1024 * 1024, before.st_size - total + 1))
            if not block:
                break
            total += len(block)
            if total > before.st_size:
                raise ValueError(CHANGED)
            digest.update(block)
            if output is not None:
                output.write(block)
            if report is not None:
                report(total / before.st_size)
        parent.check()
        if (total != before.st_size or not same_file_state(opened, os.fstat(stream.fileno()))
                or not same_file_state(before, path.lstat())):
            raise ValueError(CHANGED)
    return digest.hexdigest()


def _vacant(path):
    if os.path.lexists(path) or (sys.platform == 'darwin' and os.path.lexists(path.with_name('._' + path.name))):
        raise ValueError(CONFLICT)


@contextmanager
def _new_directories(snapshot):
    """Create only missing components. On failure remove only our empty dirs."""
    created = []
    snapshot.check()
    parent = snapshot.ancestor
    try:
        for name in snapshot.root.relative_to(parent).parts:
            child = parent / name
            _vacant(child)
            child.mkdir(mode=0o700)
            parent = child
            created.append(storage_identity(child))
        yield storage_identity(parent)
    except BaseException:
        for folder in reversed(created):
            try:
                folder.check()
                folder.root.rmdir()
            except (OSError, ValueError):
                break
        raise


def _publish(stage, dest, parent, verified, expected, cancel, verified_stat):
    """No replace window. Reuse the archive writer's exclusive exFAT fallback."""
    owned = {}

    def check():
        _cancelled(cancel)
        if not os.path.samestat(parent, dest.parent.lstat()):
            raise ValueError(MOVED)

    check()
    _vacant(dest)
    if not same_file_state(verified, stage.lstat()):
        raise ValueError(CHANGED)
    try:
        try:
            _move(stage, dest)
        except OSError as exc:
            if sys.platform != 'darwin' or exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            # exFAT: reserve with exclusive create; read back and compare
            # every byte, and keep cancellation live during the copy.
            _copy_exclusive(stage, dest, check, owned, parent)
            if not same_file_state(verified, stage.lstat()):
                raise ValueError(CHANGED)
            _verify_copy(dest, owned)
        else:
            moved = dest.lstat()
            if not os.path.samestat(verified, moved):
                raise ValueError(CHANGED)
            owned[dest] = moved
        check()
        # The archive writer compares the copy to the staging file. Verify
        # the public file against the original expected digest as well.
        if digest_file(dest, (storage_identity(dest.parent), owned[dest]), cancel) != expected:
            raise ValueError(MISMATCH)
        check()
        if verified_stat is not None:
            verified_stat(owned[dest])
        check()
        if not same_file_state(owned[dest], dest.lstat()):
            raise ValueError(CHANGED)
        if isinstance(cancel, InstallCancellation):
            cancel.begin_install()
    except BaseException as error:
        _rollback_copies(owned, error)
        raise


@contextmanager
def _normal_errors():
    try:
        yield
    except ASRCancelled:
        raise
    except FileExistsError as exc:
        raise ValueError(CONFLICT) from exc
    except OSError as exc:
        raise ValueError(SPACE if exc.errno == errno.ENOSPC else FAILED) from exc


@contextmanager
def _stage_in(where, transfer, progress):
    """Keep cleanup anchored to the selected directory even across a rename.

    Use a private random folder and remove only our expected data entry,
    never recursively delete whatever has arrived at the old pathname.
    """
    with ExitStack() as handles:
        def pin(path):
            if os.name == 'nt':
                return None
            fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
            handles.callback(os.close, fd)
            if not os.path.samestat(path.lstat(), os.fstat(fd)):
                raise ValueError(MOVED)
            return fd

        parent_fd = pin(where.ancestor)
        where.check()
        private = Path(tempfile.mkdtemp(dir=where.ancestor, prefix='.cutcat-model-'))
        holding = private.lstat()
        stage = private / 'data'
        try:
            directory_fd = pin(private)
            entry = stage if directory_fd is None else stage.name
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_BINARY', 0)
            owned = None
            try:
                fd = os.open(entry, flags, 0o600, dir_fd=directory_fd)
                with os.fdopen(fd, 'wb') as output:
                    try:
                        expected = transfer(output, lambda value: progress(value * 0.6))
                    finally:
                        try:
                            output.flush()
                            os.fsync(fd)
                        finally:
                            # exFAT assigns a provisional inode until fsync.
                            owned = os.fstat(fd)
                where.check()
                if not path_matches_descriptor(stage.lstat(), owned):
                    raise ValueError(CHANGED)
                yield stage, expected
            finally:
                if owned is not None:
                    try:
                        current = os.stat(entry, dir_fd=directory_fd, follow_symlinks=False)
                        if path_matches_descriptor(current, owned):
                            os.unlink(entry, dir_fd=directory_fd)
                    except FileNotFoundError:
                        pass
        finally:
            name = private if parent_fd is None else private.name
            actual = os.stat(name, follow_symlinks=False, dir_fd=parent_fd)
            if os.path.samestat(holding, actual):
                os.rmdir(name, dir_fd=parent_fd)


def store_file(dest, size, transfer, cancel, progress, location, verified_stat):
    """Check disk and collisions before any transfer. Never change preferences."""
    _cancelled(cancel)
    with _normal_errors():
        if location is not None:
            location.check()
        where = storage_identity(dest.parent)
        _vacant(dest)
        if storage_free(where.root) < storage_required(size, where.root):
            raise ValueError(SPACE)
        where.check()
        with _stage_in(where, transfer, progress) as (stage, expected):
            _cancelled(cancel)
            snapshot = inspect_file(stage)
            if (snapshot[1].st_size != size or
                    digest_file(stage, snapshot, cancel, report=lambda n: progress(.6 + .3 * n)) != expected):
                raise ValueError(MISMATCH)
            _cancelled(cancel)
            snapshot[0].check()
            if location is not None:
                location.check()
            with _new_directories(where) as target:
                target.check()
                _publish(stage, dest, dest.parent.lstat(), snapshot[1], expected, cancel, verified_stat)
    progress(1)
    return dest, expected
