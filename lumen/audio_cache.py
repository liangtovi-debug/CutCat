"""Verified, no-clobber publication of local audio and complete stem sets.

An exclusive cache lease covers reuse, publication and any later UI acceptance.
Rollback applies to this lease's new files only. This is an application-level
transaction, not crash atomicity for an existing directory or an OS sandbox.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path, PureWindowsPath
import shutil
import stat
import sys
import tempfile

from .audio_links import AudioImportError
from .file_identity import is_plain_file, path_matches_descriptor, same_file_state

CONFLICT = 'Audio cache conflict. Existing files were left untouched.'
CHANGED = 'Audio source or cache changed. Please try again.'
UNSAFE = 'Choose a local folder without links for the audio cache.'
SPACE = 'Not enough free space for the audio files.'
FAILED = 'Could not store the audio files. Check storage and permissions.'
_BLOCK = 1024 ** 2
_BATCH = ContextVar('audio_publications', default=None)


def _cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise AudioImportError('Audio import cancelled.')


@contextmanager
def _errors():
    try:
        yield
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', -1)):
            message = SPACE
        elif isinstance(exc, (FileExistsError, BlockingIOError, IsADirectoryError)):
            message = CONFLICT
        elif isinstance(exc, FileNotFoundError):
            message = CHANGED
        else:
            message = FAILED
        raise AudioImportError(message) from exc


def _path(value):
    raw = os.fspath(value)
    if (not raw or raw.startswith(('//', '\\\\')) or '..' in Path(raw).parts
            or any(ord(c) < 32 for c in raw) or '://' in raw):
        raise AudioImportError(UNSAFE)
    p = Path(raw).expanduser()
    if os.name == 'nt':
        from .preview_file_input import _kernel
        if p.anchor and (len(p.drive) != 2 or not p.is_absolute()):
            raise AudioImportError(UNSAFE)
        p = p.absolute()
        if (len(p.drive) != 2 or ':' in str(p)[2:] or
                any(PureWindowsPath(n).is_reserved() or n.endswith((' ', '.')) for n in p.parts[1:])
                or _kernel.GetDriveTypeW(p.anchor) not in (2, 3, 5, 6)):
            raise AudioImportError(UNSAFE)
    p = p.absolute()
    if sys.platform == 'darwin' and len(p.parts) >= 2:
        # macOS standard aliases only. Never resolve a user-controlled link.
        if p.parts[1] in ('tmp', 'var') and os.path.islink('/' + p.parts[1]):
            canonical = Path('/private', *p.parts[1:])
            if Path('/', p.parts[1]).resolve() != Path('/private', p.parts[1]):
                raise AudioImportError(UNSAFE)
            p = canonical
        if p.parts[1].casefold() == 'volumes' and (
                len(p.parts) < 3 or not os.path.ismount(Path(*p.parts[:3]))):
            raise AudioImportError(UNSAFE)
    return p


def _directory(path, create=False):
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if not create:
                raise
            part.mkdir(mode=0o700, exist_ok=True)
            info = part.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise AudioImportError(UNSAFE)
    return info


@dataclass(frozen=True, eq=False)
class FileStamp:
    path: Path
    info: os.stat_result
    parent: tuple[int, int]

    __hash__ = None

    def __eq__(self, other):
        return (isinstance(other, FileStamp) and self.path == other.path and self.parent == other.parent
                and same_file_state(self.info, other.info))

    @property
    def size(self):
        return self.info.st_size

    def check(self):
        with _errors():
            d = _directory(self.path.parent)
            if (d.st_dev, d.st_ino) != self.parent:
                raise AudioImportError(CHANGED)
            now = self.path.lstat()
            if (not is_plain_file(now) or now.st_nlink != self.info.st_nlink
                    or not same_file_state(self.info, now)):
                raise AudioImportError(CHANGED)


def snapshot_file(path):
    with _errors():
        path = _path(path)
        d = _directory(path.parent)
        info = path.lstat()
        if not is_plain_file(info) or not info.st_size or not info.st_ino:
            raise AudioImportError(CHANGED)
        stage = _STAGE.get()
        if stage is not None:
            stage.verify(path, info)
        return FileStamp(path, info, (d.st_dev, d.st_ino))


def _reader(stamp):
    if os.name == 'nt':
        from .preview_file_input import _open_shared
        return _open_shared(stamp.path, stamp.info)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    return os.fdopen(os.open(stamp.path, flags), 'rb', buffering=0)


@contextmanager
def open_checked(stamp):
    stamp.check()
    with _errors(), _reader(stamp) as source:
        before = os.fstat(source.fileno())
        if not path_matches_descriptor(stamp.info, before):
            raise AudioImportError(CHANGED)
        if os.name != 'nt':
            # Open nonblocking to reject a raced FIFO, then restore normal
            # seekable file behavior for child decoders using this handle.
            os.set_blocking(source.fileno(), True)
        yield source
        if not same_file_state(before, os.fstat(source.fileno())):
            raise AudioImportError(CHANGED)
        stamp.check()


def file_digest(stamp, cancel=None, *, consume=None):
    """Bind a complete SHA-256 to the same open file and unchanged pathname."""
    _cancel(cancel)
    with open_checked(stamp) as source:
        digest = hashlib.sha256()
        remaining = stamp.size
        while remaining:
            _cancel(cancel)
            chunk = source.read(min(remaining, _BLOCK))
            if not chunk:
                raise AudioImportError(CHANGED)
            digest.update(chunk)
            if consume is not None:
                consume(chunk)
            remaining -= len(chunk)
        if source.read(1):
            raise AudioImportError(CHANGED)
        _cancel(cancel)
        return digest.hexdigest()


def _leaf(name):
    if (not name or '/' in name or '\\' in name or ':' in name or name.endswith(('.', ' '))
            or name.startswith('._') or any(ord(c) < 32 or c in '<>"|?*' for c in name)
            or len(name.encode('utf-8')) > 224):
        raise AudioImportError(UNSAFE)
    return name


_STAGE = ContextVar('audio_staging', default=None)


def expect_output(path):
    """Declare a previously absent child before invoking an exclusive writer."""
    stage = _STAGE.get()
    if stage is not None:
        stage.expect(path)
    return path


def claim_output(path):
    """Only after a successful tool call in this task's private directory."""
    stage = _STAGE.get()
    if stage is not None:
        stage.claim(path, path.lstat())


@contextmanager
def staged_writer(path):
    """Never claim a competitor's file on an unsuccessful exclusive open."""
    stage = _STAGE.get()
    output = path.open('xb')
    if stage is not None:
        stage.active[path] = output
    try:
        yield output
    finally:
        with output:
            if stage is not None:
                del stage.active[path]
                output.flush()
                os.fsync(output.fileno())
                info = os.fstat(output.fileno())
                if not os.path.samestat(info, path.lstat()):
                    raise AudioImportError(CHANGED)
        # Windows can finalize the write time when the last writer closes.
        if stage is not None:
            final = path.lstat()
            if not os.path.samestat(info, final) or info.st_size != final.st_size:
                raise AudioImportError(CHANGED)
            stage.claim(path, final)


def make_candidate_dir(folder):
    stage = _STAGE.get()
    folder.mkdir(mode=0o700)
    if stage is not None:
        if folder.parent != stage.root:
            raise AudioImportError(CHANGED)
        stage.directories[folder] = _directory(folder)
    return folder


class _Stage:
    """Only remove individually registered output files under our private root."""

    def __init__(self, root):
        self.root = root
        self.directories = {root: _directory(root)}
        self.files = {}
        self.active = {}
        self.sides = {}

    def expect(self, path):
        if not path.is_relative_to(self.root) or '..' in path.parts or path in self.files:
            raise AudioImportError(CHANGED)
        for parent in path.parents:
            if parent == self.root:
                break
            self.directories.setdefault(parent, None)
        self.scan()
        if os.path.lexists(path) or os.path.lexists(path.with_name('._' + path.name)):
            raise AudioImportError(CHANGED)
        self.files[path] = None

    def claim(self, path, info):
        if path not in self.files or self.files[path] is not None:
            raise AudioImportError(CHANGED)
        if not is_plain_file(info) or info.st_nlink != 1:
            raise AudioImportError(CHANGED)
        self.files[path] = info
        self.side(path)

    def side(self, path):
        if sys.platform != 'darwin':
            return
        from .png_publish import _same_side
        item = path.with_name('._' + path.name)
        try:
            info = item.lstat()
        except FileNotFoundError:
            info = None
        if info is not None and (not is_plain_file(info) or info.st_nlink != 1):
            raise AudioImportError(CHANGED)
        if not _same_side(self.sides.setdefault(path, info), info):
            raise AudioImportError(CHANGED)

    def verify(self, path, info):
        if path not in self.files:
            return
        if path in self.active:
            writer = self.active[path]
            if not os.path.samestat(os.fstat(writer.fileno()), info):
                raise AudioImportError(CHANGED)
            self.side(path)
            return
        old = self.files[path]
        if old is None or info.st_nlink != 1 or not same_file_state(old, info):
            raise AudioImportError(CHANGED)
        self.side(path)

    def scan(self):
        # Identity, not size: an open download may grow between calls.
        # Ignore Darwin's automatically paired ._ metadata, never unlink
        # arbitrary sidecar names or recursively remove unexpected entries.
        for path, old in self.directories.items():
            try:
                info = _directory(path)
            except FileNotFoundError:
                if old is not None:
                    raise AudioImportError(CHANGED)
                continue
            if old is not None and not os.path.samestat(old, info):
                raise AudioImportError(CHANGED)
            self.directories[path] = info
            self.side(path)
            for item in path.iterdir():
                if item in self.files:
                    self.verify(item, item.lstat())
                elif item not in self.directories:
                    if sys.platform == 'darwin' and item.name.startswith('._'):
                        twin = item.with_name(item.name[2:]) if item.name[2:] not in ('', '.', '..') else None
                        if twin in self.files or twin in self.directories:
                            self.side(twin)
                            continue
                    raise AudioImportError(CHANGED)
        for path, old in self.files.items():
            if old is not None and not os.path.samestat(old, path.lstat()):
                raise AudioImportError(CHANGED)

    def cleanup(self):
        self.scan()
        for path, old in self.files.items():
            if old is not None:
                now = path.lstat()
                if (not os.path.samestat(self.directories[path.parent], _directory(path.parent))
                        or not same_file_state(old, now) or now.st_nlink != 1):
                    raise AudioImportError(CHANGED)
                self.side(path)
                path.unlink()
        for path in sorted(self.directories, key=lambda d: -len(d.parts)):
            old = self.directories[path]
            if old is not None:
                if not os.path.samestat(old, _directory(path)):
                    raise AudioImportError(CHANGED)
                self.side(path)
                path.rmdir()


def report_progress(progress, fraction):
    if progress is None:
        return
    stage = _STAGE.get()
    if stage is not None:
        stage.scan()
    try:
        progress(fraction)
    finally:
        if stage is not None:
            stage.scan()


def retain_local(stamp, cache_dir, cancel):
    pending = _BATCH.get()
    if pending is not None:
        if stamp.path.parent == _path(cache_dir):
            pending._reserve(AudioCache(cache_dir, cancel))
        stamp.check()
        pending._local.append(stamp)


class AudioCache:
    def __init__(self, root, cancel=None):
        self.cancel = cancel
        _cancel(cancel)
        with _errors():
            self.root = _path(root)
            self.info = _directory(self.root, create=True)
            if sys.platform == 'darwin':
                from PySide6.QtCore import QStorageInfo
                volume = QStorageInfo(str(self.root))
                if not volume.isReady() or not bytes(volume.device()).startswith(b'/dev/disk'):
                    raise AudioImportError(UNSAFE)
            boot = sys.platform == 'darwin' and self.info.st_dev == os.stat('/private/tmp').st_dev
            self.reserve = (8192 if boot else 256) * _BLOCK

    def check(self):
        with _errors():
            if not os.path.samestat(self.info, _directory(self.root)):
                raise AudioImportError(CHANGED)

    def require_space(self, size):
        _cancel(self.cancel)
        self.check()
        with _errors():
            free = shutil.disk_usage(self.root).free - self.reserve
        if free < size:
            raise AudioImportError(SPACE)
        return free

    @contextmanager
    def staging(self, prefix):
        pending = _BATCH.get()
        if pending is not None:
            keep = set(pending._folder.owned) if pending._folder else set()
            index = len(pending._verified)
            try:
                with self._stage(prefix) as folder:
                    yield folder
            except BaseException:
                pending._rollback(keep)
                del pending._verified[index:]
                raise
        else:
            # Even a cleanup failure must roll back new outputs.
            with ImportBatch() as lease, lease.capture():
                with self._stage(prefix) as folder:
                    yield folder
                lease.check()
                lease.accept()

    @contextmanager
    def _stage(self, prefix):
        self.require_space(0)
        with _errors():
            folder = Path(tempfile.mkdtemp(dir=self.root, prefix=prefix))
            stage = _Stage(folder)
            token = _STAGE.set(stage)
            failure = None
            try:
                self.check()
                yield folder
            except BaseException as exc:
                failure = exc
                raise
            finally:
                _STAGE.reset(token)
                try:
                    self.check()
                    stage.cleanup()
                except (OSError, AudioImportError):
                    if failure is None:
                        raise
                    # A failed tool may leave an unclaimed partial. Keep
                    # the failing operation's diagnosis and protect the file.
                    failure.add_note("Temporary audio could not be safely removed.")

    def publish_group(self, entries, *, sources=(), progress=None):
        pending = _BATCH.get()
        with _errors():
            if pending is not None:
                return pending.publish(self, entries, sources, progress)
            with ImportBatch() as batch:
                paths = batch.publish(self, entries, sources, progress)
                batch.accept()
                return paths


def _chunks(stamp, expected, cache):
    with open_checked(stamp) as stream:
        left = stamp.size
        digest = hashlib.sha256()
        while left:
            cache.require_space(left)
            data = stream.read(min(left, _BLOCK))
            if not data:
                raise AudioImportError(CHANGED)
            digest.update(data)
            left -= len(data)
            yield data
        if stream.read(1) or digest.hexdigest() != expected:
            raise AudioImportError(CHANGED)


def _lock(folder, resources):
    # Never truncate or replace a lock. POSIX supports directory flock on
    # APFS/exFAT. On Windows use delete-on-close for the new reservation.
    if os.name == 'nt':
        fd = os.open(folder.path / '.audio-import.lock',
                     os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY, 0o600)
        resources.callback(os.close, fd)
    else:
        import fcntl
        fcntl.flock(folder.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class ImportBatch:
    """Hold a worker's cache lease until the GUI accepts or drops the result."""

    def __init__(self):
        self._resources = ExitStack()
        self._folder = None
        self._verified = []
        self._local = []
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @contextmanager
    def capture(self):
        token = _BATCH.set(self)
        try:
            yield
        except BaseException:
            self.close()
            raise
        finally:
            _BATCH.reset(token)

    def _reserve(self, cache):
        from .png_publish import _Folder
        cache.check()
        if self._folder is None:
            with ExitStack() as resources:
                folder = _Folder(resources, cache.root, cache.info)
                _lock(folder, resources)
                cache.check()
                self._resources.enter_context(resources.pop_all())
                self._folder = folder
        if self._folder.path != cache.root or not os.path.samestat(self._folder.info, cache.info):
            raise AudioImportError(CHANGED)
        return self._folder

    def _rollback(self, keep):
        folder = self._folder
        if folder is None:
            return
        from .render import RenderError
        for name in reversed(tuple(folder.owned)):
            if name not in keep:
                try:
                    # Rehash, including for same-size edits on coarse clocks.
                    # discard also checks the original open-file and sidecar IDs.
                    folder.discard(name)
                except (OSError, RenderError):
                    # Never delete an ambiguous or externally changed entry.
                    folder.owned.pop(name, None)

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._rollback(())
            finally:
                self._resources.close()

    def accept(self):
        if self._closed:
            raise AudioImportError(CHANGED)
        self._closed = True
        self._resources.close()

    def check(self, expected=None):
        """Full verification in the worker after all operations and callbacks."""
        if self._closed:
            raise AudioImportError(CHANGED)
        for cache, _, files, hashes in self._verified:
            for stamp, digest in zip(files, hashes, strict=True):
                if file_digest(stamp, cache.cancel) != digest:
                    raise AudioImportError(CHANGED)
        self.check_identity(expected)

    def check_identity(self, expected=None):
        """Recheck the complete set just before the single editor change."""
        if self._closed:
            raise AudioImportError(CHANGED)
        paths = []
        for original in self._local:
            original.check()
        for cache, sources, files, _ in self._verified:
            cache.check()
            _cancel(cache.cancel)
            for src in sources:
                src.check()
            for stamp in files:
                stamp.check()
                paths.append(stamp.path)
        if expected is not None and paths != list(expected):
            raise AudioImportError(CHANGED)

    def publish(self, cache, entries, sources, progress):
        from .render import RenderError
        if self._closed:
            raise AudioImportError(CHANGED)
        sources = tuple(sources)
        plans = []
        for stamp, label in entries:
            if stamp.info.st_nlink != 1:
                raise AudioImportError(CONFLICT)
            label = _leaf(label)
            digest = file_digest(stamp, cache.cancel)
            name = digest[:24] + '-' + label  # Compatible with existing projects.
            plans.append((stamp, name, digest))
        if not plans or len({name.casefold() for _, name, _ in plans}) != len(plans):
            raise AudioImportError(CONFLICT)
        try:
            folder = self._reserve(cache)
            keep = set(folder.owned)
            try:
                files = self._publish(cache, plans, sources, folder, progress)
                self._verified.append((cache, sources, files, [p[2] for p in plans]))
                return [s.path for s in files]
            except BaseException:
                self._rollback(keep)
                raise
        except RenderError as exc:
            raise AudioImportError(CHANGED) from exc

    @staticmethod
    def _publish(cache, plans, sources, folder, progress):
        def check():
            _cancel(cache.cancel)
            cache.check()

        check()
        existing = {}
        required = 0
        for staged, name, digest in plans:
            try:
                info = folder.inspect(name)
            except FileNotFoundError:
                if folder.side(name) is not None:
                    raise AudioImportError(CONFLICT)
                required += staged.size
                continue
            if (not is_plain_file(info) or info.st_nlink != 1 or info.st_size != staged.size
                    or os.path.samestat(info, staged.info)):
                raise AudioImportError(CONFLICT)
            saved = snapshot_file(cache.root / name)
            if not same_file_state(info, saved.info) or file_digest(saved, cache.cancel) != digest:
                raise AudioImportError(CONFLICT)
            existing[name] = saved

        cache.require_space(required)
        files = []
        for staged, name, digest in plans:
            check()
            staged.check()
            if name in existing:
                saved = existing[name]
            else:
                # Exclusive creation on *every* filesystem, even if an
                # unexpected writer arrives after the vacancy check.
                folder.write(name, _chunks(staged, digest, cache), check)
                info, actual = folder.verify(name)
                saved = snapshot_file(cache.root / name)
                if saved.info.st_nlink != 1 or actual.hex() != digest or not same_file_state(info, saved.info):
                    raise AudioImportError(CHANGED)
            files.append(saved)
        report_progress(progress, 1.)
        check()
        for saved, (staged, _, digest) in zip(files, plans):
            staged.check()
            if file_digest(saved, cache.cancel) != digest:
                raise AudioImportError(CHANGED)
        for item in (*sources, *files):
            item.check()
        check()
        return files
