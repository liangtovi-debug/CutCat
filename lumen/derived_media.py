"""Carry editor-generated assets across saves without treating imported media as project-owned."""
import errno
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

_MANAGED = re.compile(r'cutcat-derived-([0-9a-f]{64})\.(mp4|wav)\Z')
_LEGACY = {'cutcat-freeze-frames': r'freeze_.{1,8}_f[0-9]+_[0-9a-f]{6}\.mp4',
           'cutcat-reversed': r'rev_.{1,8}_[0-9a-f]{6}\.(mp4|wav)'}


def generated_directory():
    if os.name == 'nt':
        root = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
    elif sys.platform == 'darwin':
        root = Path.home() / 'Library' / 'Application Support'
    else:
        root = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share')
    return root / 'CutCat' / 'Generated Media'


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Generated media operation cancelled.')


def _digest(path, output=None, cancel=None):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('Generated media must be a regular file')
        while chunk := stream.read(1024 * 1024):
            _check_cancel(cancel)
            h.update(chunk)
            if output is not None:
                output.write(chunk)
    return h.hexdigest()


def _regular_target(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError('Generated media target is not a regular file')
    return True


def _safe_directory(directory):
    # The project directory may live under a system alias (e.g. /var on
    # macOS); never follow a redirection introduced by a managed subfolder.
    for part in (directory.parent, directory):
        part.mkdir(parents=True, exist_ok=True)
        info = part.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Generated media directory is a link or junction')


def archive_generated(source, directory, digest=None, *, cancel=None):
    """Stream/verify into immutable content-addressed storage, never replace a file."""
    source = Path(source)
    if not _regular_target(source):
        raise FileNotFoundError(source)
    _check_cancel(cancel)
    digest = digest or _digest(source, cancel=cancel)
    directory = Path(directory)
    _safe_directory(directory)
    target = directory / ('cutcat-derived-' + digest + source.suffix.lower())
    if _regular_target(target):
        if _digest(target, cancel=cancel) != digest or (source != target and _digest(source, cancel=cancel) != digest):
            raise ValueError('Generated media content has changed')
        return target
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.cutcat-derived-', delete=False) as temp:
            staged = Path(temp.name)
            if _digest(source, temp, cancel) != digest:
                raise ValueError('Generated media content has changed')
            temp.flush()
            os.fsync(temp.fileno())
        try:
            _check_cancel(cancel)
            if os.name == 'nt':
                os.rename(staged, target)
            else:
                try:
                    os.link(staged, target)
                except OSError as exc:
                    if sys.platform != 'darwin' or exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                        raise
                    # macOS external volumes may lack links and RENAME_EXCL.
                    # Only a new name may be created, with verified readback.
                    from .archive_publish import publish_archive
                    publish_archive(staged, target, as_zip=True, check=lambda: _check_cancel(cancel))
        except FileExistsError:
            if not _regular_target(target) or _digest(target) != digest:
                raise ValueError('Generated media content collision') from None
        return target
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def generated_identity(source):
    """Only recognize the new reserved name or outputs in an old CutCat temp root."""
    path = Path(source)
    match = _MANAGED.fullmatch(path.name)
    if match:
        return match[1]
    pattern = _LEGACY.get(path.parent.name)
    if (pattern and re.fullmatch(pattern, path.name) and path.is_file()
            and path.parent.resolve() == (Path(tempfile.gettempdir()) / path.parent.name).resolve()):
        return _digest(path)
    return None


def managed_source(original, previous_project, subfolder, filename, destination=None):
    """Prefer the recorded input, then the verified asset from an earlier save."""
    source = Path(original)
    if source.is_file():
        return source
    for project in (previous_project, destination):
        if project:
            path = Path(project)
            saved = path.parent / (path.stem + '.assets') / subfolder / filename
            if saved.is_file():
                return saved
    return source


def mark_generated(media, *, directory=None, cancel=None):
    # Custom output directories remain caller-controlled. Normal interactive
    # output moves out of OS temp storage before the clip is handed to an editor.
    source = Path(media.path)
    target = archive_generated(source, directory or generated_directory(), cancel=cancel)
    media.path = str(target)
    if source != target:
        source.unlink()
    return media
