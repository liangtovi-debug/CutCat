"""Paired external media tools. Discovery never grants permission to run a candidate."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
import re
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import threading

from . import media_process as subprocess
from . import ffmpeg_identity as identity
from .ffmpeg_identity import (ACCESS, BAD_PATH, CHANGED, CONFIG, CONSENT, MISSING, OVERRIDE,
                              PRIVATE_DIGESTS, ROLES, WRONG_PAIR, cancelled, folder, local_path,
                              read_checked)

FFMPEG_CONFIG_PATH = Path.home() / '.cutcat' / 'ffmpeg_paths.json'
_MACOS = sys.platform == 'darwin'
_BREW_PREFIXES = (Path('/opt/homebrew'), Path('/usr/local'))


def _private_bin():
    home = Path.home()
    if _MACOS:
        # A sandboxed test profile can use its own preferences while the
        # external tools are those of the logged-in account, never a fake HOME.
        import pwd
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    return home / 'Library/Application Support/CutCat/Tools/ffmpeg-7/bin'


_PRIVATE_BIN = _private_bin()
_LOCK = threading.RLock()
_EMPTY = ('', '')
_CACHE = None


@dataclass(frozen=True)
class FFmpegStatus:
    available: bool
    ffmpeg_path: str
    ffprobe_path: str
    version_line: str
    major_version: int
    has_x264: bool
    has_x265: bool
    has_prores: bool
    has_rubberband: bool
    has_vidstab: bool
    missing: tuple[str, ...] = ()
    reason: str = ''


def _unique_keys(items):
    data = dict(items)
    if len(items) != len(data):
        raise ValueError(CONFIG)
    return data


def _settings(path):
    """The previous, possibly malformed contents are part of the commit token."""
    try:
        try:
            folder(path.parent)
        except FileNotFoundError:
            return None, {}
        try:
            stamp, raw = read_checked(path)
        except FileNotFoundError:
            return None, {}
        if os.name != 'nt' and stamp.info.st_uid != os.getuid():
            raise ValueError(CONFIG)
    except (OSError, ValueError) as exc:
        raise ValueError(CONFIG) from exc
    try:
        data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        data = None
    return stamp, data if isinstance(data, dict) else {}


def _environment():
    return tuple(os.environ.get('LUMEN_' + name.upper(), '') for name in ROLES)


def _pins():
    return tuple(os.environ.get('LUMEN_' + name.upper() + '_SHA256', '') for name in ROLES)


def _saved(data):
    return tuple(data.get(name, '') if isinstance(data.get(name), str) else '' for name in ROLES)


def _private_pair_available():
    try:
        for path in (_PRIVATE_BIN, *_PRIVATE_BIN.parents[:3]):
            entry = path.lstat()
            if not stat.S_ISDIR(entry.st_mode) or entry.st_uid != os.getuid() or entry.st_mode & 0o022:
                return False
        for tool in ROLES:
            path = _PRIVATE_BIN / tool
            entry = path.lstat()
            if (not stat.S_ISREG(entry.st_mode) or entry.st_uid != os.getuid()
                    or entry.st_mode & 0o022 or not os.access(path, os.X_OK)):
                return False
    except OSError:
        return False
    return True


def _auto():
    # No cwd, empty PATH entries, relative directories or per-tool fallbacks.
    # Preserve incomplete and mixed PATH candidates for display only.
    found = ['', '']
    for value in os.environ.get('PATH', '').split(os.pathsep):
        try:
            directory = local_path(value)
        except (ValueError, OSError):
            continue
        for i, name in enumerate(ROLES):
            tool = directory / (name + '.exe' if os.name == 'nt' else name)
            if not found[i] and tool.is_file() and os.access(tool, os.X_OK):
                found[i] = str(tool)
        if all(found):
            break
    if any(found) or not _MACOS:
        return tuple(found)
    if _private_pair_available():
        return tuple(str(_PRIVATE_BIN / n) for n in ROLES)
    for prefix in _BREW_PREFIXES:
        for relative in ('opt/ffmpeg@7/bin', 'opt/ffmpeg-full/bin', 'opt/ffmpeg/bin', 'bin'):
            paths = tuple(prefix / relative / n for n in ROLES)
            if all(p.is_file() and os.access(p, os.X_OK) for p in paths):
                return tuple(map(str, paths))
    return _EMPTY


def _choice(env, stamp, data):
    if any(env):
        return env
    if stamp is not None and data.get('mode') != 'auto':
        return _saved(data)
    return _auto()


def passive_pair():
    """Untrusted candidates for display only. Never hand these to a subprocess."""
    try:
        return _choice(_environment(), *_settings(local_path(FFMPEG_CONFIG_PATH)))
    except (OSError, ValueError):
        return _EMPTY


def _resolve(raw):
    p = local_path(raw)
    if _MACOS:
        for prefix in _BREW_PREFIXES:
            if p.is_relative_to(prefix):
                # Only trust the canonical keg path after inspecting it. The
                # common opt aliases and bin symlinks are never launched.
                target = p.resolve(strict=True)
                if target != p and not target.is_relative_to(prefix / 'Cellar'):
                    raise ValueError(ACCESS)
                return local_path(target)
    return p


def _pair(original):
    if len(original) != 2 or not all(original):
        raise ValueError(MISSING)
    try:
        ff, fp = map(_resolve, original)
        if ff == fp or ff.parent != fp.parent:
            raise ValueError(WRONG_PAIR)
        folder(ff.parent)
        if os.name == 'nt' and any(p.suffix.lower() != '.exe' for p in (ff, fp)):
            raise ValueError(BAD_PATH)
        if os.path.samestat(ff.lstat(), fp.lstat()):
            raise ValueError(WRONG_PAIR)
        return ff, fp
    except (OSError, RuntimeError) as exc:
        raise ValueError(BAD_PATH) from exc


@dataclass(frozen=True)
class Pair:
    original: tuple[str, str]
    files: tuple[identity.Stamp, ...]
    private: bool

    @property
    def paths(self):
        return tuple(str(s.path) for s in self.files[:2])

    @property
    def digests(self):
        return tuple(s.digest for s in self.files[:2])

    @property
    def identities(self):
        return [[f.info.st_dev, f.info.st_ino, f.info.st_size, f.info.st_mtime_ns, f.info.st_ctime_ns,
                 getattr(f.info, 'st_birthtime_ns', 0)] for f in self.files[:2]]

    def check(self, *, permissions=False):
        if permissions:
            if tuple(map(str, _pair(self.original))) != self.paths:
                raise ValueError(CHANGED)
            if self.private:
                folder(self.files[0].path.parents[1] / 'lib')
        for item in self.files:
            item.check()


def _snapshot(original, cancel=None):
    cancelled(cancel)
    try:
        ff, fp = _pair(original)
        files = tuple(read_checked(p, executable=True, cancel=cancel, limit=512*1024**2)[0] for p in (ff, fp))
        digests = tuple(s.digest for s in files)
        if digests[0] == digests[1]:
            raise ValueError(WRONG_PAIR)
        private = _MACOS and ff.parent == _PRIVATE_BIN
        if _MACOS and not private:
            if (any(d in PRIVATE_DIGESTS for d in digests)
                    or (_PRIVATE_BIN.exists() and os.path.samefile(ff.parent, _PRIVATE_BIN))):
                # A copy or case alias must not bypass the relocated library checks.
                raise ValueError(CHANGED)
        if private:
            if (not _private_pair_available() or digests != PRIVATE_DIGESTS
                    or (ff.name, fp.name) != ROLES):
                raise ValueError(CHANGED)
            files += identity.private_closure(ff.parents[1], cancel)
        result = Pair(original, files, private)
        result.check(permissions=True)
        return result
    except InterruptedError:
        raise
    except OSError as exc:
        raise ValueError(BAD_PATH) from exc


def _version_valid(value):
    return isinstance(value, str) and re.fullmatch(r'ffmpeg version [6-9]\.[01](?:\.[1-9][0-9]?)?', value)


def _matches(data, pair):
    return (set(data) == {'schema', 'mode', 'ffmpeg', 'ffprobe', 'sha256', 'identity', 'version'}
            and type(data['schema']) is int and data['schema'] == 2
            and data['mode'] in ('custom', 'auto') and _version_valid(data['version'])
            and _saved(data) == pair.paths and data['sha256'] == list(pair.digests)
            and data['identity'] == pair.identities
            and all(type(value) is int for row in data['identity'] for value in row))


def _approved(pair, env, stamp, data):
    # CLI/CI pins are supplied by an already trusted launcher after provisioning.
    # Never manufacture authorization by hashing a candidate found on PATH.
    if any(env) and any(_pins()):
        return all(env) and _pins() == pair.digests
    if stamp is not None and _matches(data, pair):
        return True
    if stamp is not None and not any(env):
        return False
    if pair.private:
        return True
    # Preserve the system package-manager path for Linux development.
    return (not _MACOS and sys.platform.startswith('linux') and not any(env)
            and Path(pair.paths[0]).parent == Path('/usr/bin')
            and all(item.info.st_uid == 0 for item in pair.files))


def _key(config, stamp, env):
    return (config, stamp, env, _pins(), os.environ.get('PATH'), _PRIVATE_BIN, _BREW_PREFIXES, _MACOS)


def _active():
    global _CACHE
    config = local_path(FFMPEG_CONFIG_PATH)
    stamp, data = _settings(config)
    env = _environment()
    key = _key(config, stamp, env)
    with _LOCK:
        cached = _CACHE
    # Windows path stat can report birth rather than change time. Always
    # re-read bytes there, even for an apparently unchanged path.
    if os.name != 'nt' and cached and cached[0] == key:
        pair = cached[1]
        try:
            pair.check(permissions=True)
            return pair
        except (OSError, ValueError):
            pass
    original = _choice(env, stamp, data)
    pair = _snapshot(original)
    if not _approved(pair, env, stamp, data):
        raise ValueError(CONSENT)
    with _LOCK:
        _CACHE = key, pair
    return pair


def media_tool(name: str) -> str:
    if name not in ROLES:
        raise ValueError(BAD_PATH)
    try:
        return _active().paths[ROLES.index(name)]
    except (OSError, ValueError):
        # Some callers use shutil.which, others run the path directly.
        # Do not return an unchecked name that would trigger PATH search.
        return ('NUL:\\' if os.name == 'nt' else '/dev/null/') + name


def load_saved_ffmpeg_paths(config_path=None):
    try:
        config = local_path(FFMPEG_CONFIG_PATH if config_path is None else config_path)
        _, data = _settings(config)
        pair = _snapshot(_saved(data))
        if _matches(data, pair):
            return pair.paths
    except (OSError, ValueError):
        pass
    return _EMPTY


@dataclass(frozen=True)
class Request:
    mode: str
    pair: Pair
    config: Path
    stamp: identity.Stamp | None
    environment: tuple[str, str]
    active: bool
    pins: tuple[str, str]

    @property
    def paths(self):
        return self.pair.paths

    @property
    def original(self):
        return self.pair.original

    @property
    def digests(self):
        return self.pair.digests

    def guard(self, cancel, *, final=False):
        cancelled(cancel)
        try:
            self.pair.check(permissions=final)
            if self.environment != _environment() or self.pins != _pins():
                raise ValueError(CHANGED)
            if final:
                current, data = _settings(self.config)
                if current != self.stamp or (current and current.digest != self.stamp.digest):
                    raise ValueError(CHANGED)
                if self.mode == 'auto' and self.pair.original != _auto():
                    raise ValueError(CHANGED)
                if self.mode == 'check' and self.pair.original != _choice(self.environment, current, data):
                    raise ValueError(CHANGED)
        except OSError as exc:
            raise ValueError(CHANGED) from exc


@dataclass(frozen=True)
class Verified:
    request: Request
    status: FFmpegStatus


def prepare_pair(ff='', fp='', *, mode='custom', cancel=None, config_path=None):
    """Passive worker phase. Snapshot exact bytes before asking for consent."""
    cancelled(cancel)
    if mode not in ('custom', 'auto', 'check'):
        raise ValueError(BAD_PATH)
    config = local_path(FFMPEG_CONFIG_PATH if config_path is None else config_path)
    stamp, data = _settings(config)
    env = _environment()
    if mode == 'auto':
        original = _auto()
    elif mode == 'check':
        original = _choice(env, stamp, data)
    else:
        original = os.fspath(ff), os.fspath(fp)
    pair = _snapshot(original, cancel)
    if any(env) and (not all(env) or (any(_pins()) and _pins() != pair.digests)):
        raise ValueError(OVERRIDE)
    if any(env) and mode != 'check' and tuple(map(str, _pair(env))) != pair.paths:
        raise ValueError(OVERRIDE)
    if any(config == item.path or (stamp and os.path.samestat(stamp.info, item.info)) for item in pair.files):
        raise ValueError(CONFIG)
    return Request(mode, pair, config, stamp, env, _approved(pair, env, stamp, data), _pins())


def verify_pair(request, *, authorized=False, cancel=None):
    """Worker phase after user approval. Check consent still refers to these bytes."""
    if authorized is not True:
        raise ValueError(CONSENT)
    from .ffmpeg_check import check_pair
    request.guard(cancel, final=True)
    if _snapshot(request.original, cancel).files != request.pair.files:
        raise ValueError(CHANGED)
    status = check_pair(*request.paths, check=lambda: request.guard(cancel))
    request.guard(cancel, final=True)
    if _snapshot(request.original, cancel).files != request.pair.files:
        raise ValueError(CHANGED)
    return Verified(request, status)


@contextmanager
def _locked_parent(parent):
    """A short nonblocking interprocess lock covering the compare-and-swap."""
    if not parent.is_dir():
        folder(parent.parent)
        parent.mkdir(mode=0o700, exist_ok=True)
    info = folder(parent)
    if os.name == 'nt':
        fd = os.open(parent / '.ffmpeg-settings.lock',
                     os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY, 0o600)
    else:
        fd = os.open(parent, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        if os.name != 'nt':
            import fcntl
            if not os.path.samestat(os.fstat(fd), info):
                raise ValueError(CONFIG)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield info
    finally:
        try:
            os.close(fd)
        except OSError:
            pass  # the settings rename may already have succeeded


def commit_verified_pair(verified, *, cancel=None):
    """Last, short commit after the UI checked that the editor is still idle."""
    global _CACHE
    req, status = verified.request, verified.status
    if (not status.available or not status.has_x264 or not _version_valid(status.version_line)
            or status.major_version != int(status.version_line.split()[2][0]) or status.reason or status.missing or req.mode not in ('custom', 'auto')
            or (status.ffmpeg_path, status.ffprobe_path) != req.paths):
        raise ValueError(status.reason or CHANGED)
    payload = json.dumps(dict(schema=2, mode=req.mode, ffmpeg=req.paths[0], ffprobe=req.paths[1],
                              sha256=req.digests, identity=req.pair.identities, version=status.version_line), indent=2).encode('utf-8')
    if len(payload) > 16384:
        raise ValueError(CONFIG)
    dest = req.config
    req.guard(cancel, final=True)
    try:
        with _LOCK, _locked_parent(dest.parent) as before:
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.ffmpeg-', delete=False) as out:
                stage = Path(out.name)
                owned = os.fstat(out.fileno())
                try:
                    out.write(payload)
                    out.flush()
                    os.fsync(out.fileno())
                except BaseException:
                    out.close()
                    if os.path.samestat(stage.lstat(), owned):
                        stage.unlink()
                    raise
            try:
                check, raw = read_checked(stage)
                if (not os.path.samestat(owned, check.info) or raw != payload
                        or not os.path.samestat(before, folder(dest.parent))):
                    raise ValueError(CONFIG)
                req.guard(cancel, final=True)
                check.check()
                cancelled(cancel)
                if req.stamp is None:
                    from .archive_publish import _move
                    _move(stage, dest)
                else:
                    os.replace(stage, dest)
                _CACHE = None
            finally:
                try:
                    if os.path.samestat(stage.lstat(), owned):
                        stage.unlink()
                except OSError:
                    pass  # never remove an unrecognized staging file
    except InterruptedError:
        raise
    except OSError as exc:
        raise ValueError(CONFIG) from exc
    return dest


def save_custom_ffmpeg_paths(ffmpeg_exe, ffprobe_exe, config_path=None, *, authorized=False, cancel=None):
    """A programmatic save also needs consent for a new pair. Never edit os.environ."""
    request = prepare_pair(ffmpeg_exe, ffprobe_exe, config_path=config_path, cancel=cancel)
    verified = verify_pair(request, authorized=authorized is True, cancel=cancel)
    return commit_verified_pair(verified, cancel=cancel)


def inspect_ffmpeg_environment():
    """Synchronous diagnostic for approved tools only. GUI uses async phases."""
    try:
        request = prepare_pair(mode='check')
        return verify_pair(request, authorized=request.active).status
    except (ValueError, OSError) as exc:
        return FFmpegStatus(False, *passive_pair(), '', 0, False, False, False, False, False,
                            reason=str(exc) if isinstance(exc, ValueError) else BAD_PATH)


def winget_available() -> bool:
    return os.name == 'nt' and bool(shutil.which('winget'))


def install_ffmpeg_via_winget(cancel=None) -> str:
    if not winget_available():
        raise RuntimeError('winget is not available on this Windows system.')
    cmd = [
        'winget', 'install', '--id', 'Gyan.FFmpeg', '-e',
        '--accept-source-agreements', '--accept-package-agreements',
    ]
    proc = subprocess.run_cancellable(
        cmd,
        check_cancel=(lambda: (_ for _ in ()).throw(InterruptedError('FFmpeg install cancelled.'))
                      if (cancel is not None and cancel.is_set()) else None),
        timeout=600,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError('winget FFmpeg installation did not complete. Please install FFmpeg manually or locate ffmpeg.exe.')
    return 'Gyan.FFmpeg installed via winget.'
