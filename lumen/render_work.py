"""Pinned render workspace. Never override tempfile.tempdir or process variables."""
from contextvars import ContextVar
from pathlib import Path
import errno
import os
import re
import stat
import tempfile

from .work_cache import WorkCacheError

# Thread pools reuse workers. Only an explicitly submitted task inherits the
# selected location, including nested CPU fallback, proxy retry and stills.
_active = ContextVar('render_workspace', default=None)
RESERVE = 64 * 1024**2


def in_workspace(root, function, *args, **kwargs):
    token = _active.set(root)
    try:
        if root is not None:
            root.check(RESERVE)
        return function(*args, **kwargs)
    finally:
        _active.reset(token)


def current():
    return _active.get()


def temporary(prefix, allowed, *, root=None, min_free=RESERVE):
    root = current() if root is None else root
    if root is None:
        return tempfile.TemporaryDirectory(prefix=prefix)
    return root.temporary(prefix=prefix, min_free=min_free, allowed=allowed)


def check(directory, *, contents=False):
    if hasattr(directory, 'open_fd'):
        directory.check(RESERVE, contents=contents)


def engine_entry(relative):
    return re.fullmatch(
        r'[a-f0-9]{64}\.(?:mkv|mp4|ffgraph|ttf|txt)|stickers-[a-f0-9]{64}\.mkv'
        r'|stickers\.mkv|compound-[a-f0-9]{20}\.mkv|adj-grade-[a-f0-9]{20}\.cube'
        r'|video-transitions(?:/(?:transition-source-[a-f0-9]{64}\.bin|[a-f0-9]{64}\.mkv))?'
        r'|stabilization-analysis(?:/[a-f0-9]{64}\.(?:source\.media|npz))?', relative) is not None


def still_entry(relative):
    return (relative in ('frame.ffgraph', 'final.yuv', 'stickers.rgba')
            or re.fullmatch(r'grade-[0-9]+\.gbrp16|[a-f0-9]{64}\.(?:ttf|txt)', relative) is not None)


def identity(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise WorkCacheError('unsafe')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class PrivateVideo:
    """Seekable private output, never used for publishing user exports.

    Exclusively open relative to the pinned directory. FFmpeg inherits just this
    fd. On Darwin the synthetic inode of a zero-size exFAT file changes at the
    first allocation, so check against the still-open handle after encoding.
    """
    def __init__(self, session, path):
        self.session = session
        self.path = Path(path)
        self.fd = None

    def __enter__(self):
        if self.path.parent != Path(self.session.name) or self.path.suffix not in ('.mp4', '.mov', '.mkv'):
            raise WorkCacheError('unsafe')
        self.session.check(RESERVE, contents=True)
        with self.session.open_fd() as parent:
            try:
                self.fd = os.open(self.path.name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                  0o600, dir_fd=parent)
            except OSError as exc:
                self.session.abandon()
                raise WorkCacheError('space' if exc.errno == errno.ENOSPC else 'unsafe') from exc
        return self

    def command(self, args):
        # +faststart reopens the destination for reading. Two /dev/fd opens
        # can share a seek offset on macOS. Private local movies don't need
        # network fast-start. Never change muxing options for public exports.
        if args[-1] != str(self.path):
            raise WorkCacheError('unsafe')
        args = list(args[:-1])
        if args[-2:] == ['-movflags', '+faststart']:
            del args[-2:]
        if '-n' in args:
            args.remove('-n')
        if '-y' not in args:
            args.append('-y')
        fmt = 'matroska' if self.path.suffix == '.mkv' else self.path.suffix[1:]
        return [*args, '-f', fmt, f'/dev/fd/{self.fd}']

    def validate(self):
        self.session.check(contents=True)
        with self.session.open_fd() as parent:
            actual = identity(os.stat(self.path.name, dir_fd=parent, follow_symlinks=False))
            if actual != identity(os.fstat(self.fd)):
                raise WorkCacheError('changed')
            return actual

    def finish(self):
        self.session.check(RESERVE)
        os.fsync(self.fd)
        stamp = self.validate()
        if not stamp[2]:
            raise WorkCacheError('unavailable')
        return stamp

    def __exit__(self, kind, error, tb):
        try:
            try:
                self.validate()
                if error is not None:
                    with self.session.open_fd() as parent:
                        os.unlink(self.path.name, dir_fd=parent)
            except OSError as exc:
                self.session.abandon()
                if error is None:
                    raise WorkCacheError('changed') from exc
                error.add_note('Could not safely remove the temporary preview.')
        finally:
            os.close(self.fd)
            self.fd = None


def encode(run, args, guard, session):
    if not hasattr(session, 'open_fd'):
        return run(args, 65536, guard, guard.deadline)
    with PrivateVideo(session, args[-1]) as private:
        run(private.command(args), 65536, guard, guard.deadline, output_fd=private.fd)
        guard.check()
        private.finish()


def release_snapshot(snapshot):
    session = snapshot._directory
    if hasattr(session, 'open_fd'):
        if session.closed:
            return
        try:
            session.check(contents=True)
            if identity(snapshot.path.lstat()) != snapshot.identity.output_identity[1:]:
                raise WorkCacheError('changed')
        except OSError:
            session.abandon()
            raise
    session.cleanup()
