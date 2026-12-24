"""Publish a completed, private, same-volume archive without clobbering user files."""
from __future__ import annotations

import ctypes
import errno
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys

from .file_identity import is_plain_file, same_file_state


def _directory(info):
    return stat.S_ISDIR(info.st_mode) and not (
        getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
    )


def _move(src, dst, *, src_fd=None, dst_fd=None):
    """Kernel-enforced exclusion, including on filesystems without hard links."""
    if os.name == 'nt':
        os.rename(src, dst)  # Windows rejects an existing destination.
        return
    if sys.platform == 'darwin':
        symbol, current, flags = 'renameatx_np', -2, 4  # AT_FDCWD, RENAME_EXCL
    elif sys.platform.startswith('linux'):
        symbol, current, flags = 'renameat2', -100, 1  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, 'Exclusive archive rename unavailable')
    rename = getattr(ctypes.CDLL(None, use_errno=True), symbol, None)
    if rename is None:
        raise OSError(errno.ENOTSUP, 'Exclusive archive rename unavailable')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(current if src_fd is None else src_fd, os.fsencode(src),
              current if dst_fd is None else dst_fd, os.fsencode(dst), flags):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))


def _sidecar(path):
    return path.with_name('._' + path.name)


def _check_sidecar(path):
    if not is_plain_file(path.lstat()):
        raise FileExistsError('Unexpected archive sidecar.')
    with path.open('rb') as stream:
        if stream.read(8) != bytes.fromhex('0005160700020000'):
            raise FileExistsError('Unexpected archive sidecar.')


def _children(folder):
    """The private staging tree may contain macOS metadata for its own files."""
    children = {p.name: p for p in folder.iterdir()}
    for name, child in children.items():
        if sys.platform == 'darwin' and name.startswith('._'):
            if name[2:] not in children or name[2:].startswith('._'):
                raise ValueError('Orphan archive sidecar.')
            _check_sidecar(child)
        else:
            yield child


def _inventory(path, *, metadata=False):
    """Capture the whole subtree so rollback never takes back an injected file."""
    result = {}

    def visit(node):
        info = node.lstat()
        result[node.relative_to(path)] = info
        if _directory(info):
            for child in node.iterdir() if metadata else _children(node):
                visit(child)
        elif not is_plain_file(info):
            raise ValueError('Unexpected link or special file in staged archive.')

    visit(path)
    return result


def _unchanged(folder, expected):
    current = _inventory(folder, metadata=True)
    return current.keys() == expected.keys() and all(
        same_file_state(info, current[name]) for name, info in expected.items())


def _copy_exclusive(src, dst, check, owned, parent):
    """exFAT on macOS lacks exclusive rename. Create each name exactly once."""
    check()
    if not os.path.samestat(parent, dst.parent.lstat()):
        raise FileExistsError('Archive parent changed.')
    side = _sidecar(dst)
    if os.path.lexists(side):
        raise FileExistsError('Archive metadata already exists.')
    info = src.lstat()
    if _directory(info):
        dst.mkdir(mode=0o700)
        owned[dst] = dst.lstat()
        if not _directory(owned[dst]):
            raise FileExistsError('Archive folder changed.')
        _record_sidecar(side, owned)
        for child in sorted(_children(src), key=lambda p: (p.suffix == '.lumen', p.name)):
            _copy_exclusive(child, dst / child.name, check, owned, owned[dst])
        finished = dst.lstat()
        if not os.path.samestat(owned[dst], finished):
            raise FileExistsError('Archive folder changed.')
        owned[dst] = finished
    elif is_plain_file(info):
        digest = hashlib.sha256()
        with src.open('rb') as source, dst.open('x+b') as out:
            try:
                _record_sidecar(side, owned)
                if not same_file_state(info, os.fstat(source.fileno())):
                    raise ValueError('Staged archive changed.')
                while chunk := source.read(1024 * 1024):
                    check()
                    out.write(chunk)
                    digest.update(chunk)
                out.flush()
                os.fsync(out.fileno())
                out.seek(0)
                verified = hashlib.sha256()
                while chunk := out.read(1024 * 1024):
                    check()
                    verified.update(chunk)
                if (verified.digest() != digest.digest() or out.tell() != info.st_size
                        or not same_file_state(info, os.fstat(source.fileno()))):
                    raise ValueError('Archive copy verification failed.')
            except BaseException:
                # New exFAT files can have provisional inodes until fsync
                # or close. Synchronize before taking the rollback identity,
                # never authorize deletion from a later path lookup alone.
                try:
                    out.flush()
                    os.fsync(out.fileno())
                except OSError:
                    pass
                raise
            finally:
                owned[dst] = os.fstat(out.fileno())
        if not os.path.samestat(owned[dst], dst.lstat()):
            raise FileExistsError('Archive file changed.')
    else:
        raise ValueError('Unexpected archive entry.')


def _record_sidecar(side, owned):
    if os.path.lexists(side):
        _check_sidecar(side)
        owned[side] = side.lstat()


def _rollback_copies(owned, error):
    # No rmtree, globbing or unconditional sidecar cleanup. Darwin may remove
    # a matching AppleDouble automatically when its associated file goes away.
    for path, before in reversed(owned.items()):
        try:
            if any(parent in owned and not os.path.samestat(owned[parent], parent.lstat())
                   for parent in path.parents):
                continue
            current = path.lstat()
            if _directory(before) and os.path.samestat(before, current):
                path.rmdir()  # Refuses foreign children.
            elif is_plain_file(before) and same_file_state(before, current):
                path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            error.add_note(f'Archive rollback incomplete: {exc.strerror}')


_UNSPECIFIED = object()


def publish_archive(staged: Path, dest: Path, *, as_zip: bool, check=None, selected_at_start=_UNSPECIFIED) -> None:
    """Prefer a single exclusive rename. Preserve a selected empty directory.

    The caller owns cleanup of private staging, including any copies retained
    when the destination volume does not support atomic exclusive rename.
    """
    if check is None:
        check = lambda: None
    check()
    source = staged.lstat()
    if not (is_plain_file(source) if as_zip else _directory(source)):
        raise ValueError('Invalid archive staging path.')
    inventory = _inventory(staged, metadata=True)
    copied = {}

    def transfer(src, dst, directory=None):
        check()
        if sys.platform == 'darwin' and os.path.lexists(_sidecar(dst)):
            raise FileExistsError('Archive metadata already exists.')
        try:
            _move(src, dst if directory is None else dst.name, dst_fd=directory)
        except OSError as exc:
            if sys.platform != 'darwin' or exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
            if not copied:
                required = sum(item.st_size for item in inventory.values() if is_plain_file(item))
                if shutil.disk_usage(dest.parent).free < required:
                    raise OSError(errno.ENOSPC, 'Not enough disk space for the project archive.')
            parent = os.fstat(directory) if directory is not None else dst.parent.lstat()
            _copy_exclusive(src, dst, check, copied, parent)

    try:
        selected = dest.lstat()
    except FileNotFoundError:
        if selected_at_start is not _UNSPECIFIED and selected_at_start is not None:
            raise FileExistsError('Choose an empty folder for project archive.') from None
        try:
            transfer(staged, dest)
            if copied:
                _verify_copy(dest, copied)
        except BaseException as error:
            _rollback_copies(copied, error)
            raise
        return
    if selected_at_start is not _UNSPECIFIED and (selected_at_start is None
                                                  or not os.path.samestat(selected, selected_at_start)):
        raise FileExistsError('Output archive already exists. Choose a new filename.' if as_zip
                              else 'Choose an empty folder for project archive.')
    if as_zip or not _directory(selected):
        raise FileExistsError('Output archive already exists. Choose a new filename.')

    fd = None
    if os.name != 'nt':
        fd = os.open(dest, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    moved = {}
    expected = set()

    def check_target():
        if (not os.path.samestat(selected, dest.lstat())
                or (fd is not None and not os.path.samestat(selected, os.fstat(fd)))
                or set(os.listdir(dest if fd is None else fd)) != expected):
            raise FileExistsError('Choose an empty folder for project archive.')

    try:
        check_target()
        for child in sorted(_children(staged), key=lambda p: (p.suffix == '.lumen', p.name)):
            check_target()
            target = dest / child.name
            transfer(child, target, fd)
            if target in copied:
                if _sidecar(target) in copied:
                    expected.add(_sidecar(target).name)
            else:
                after = target.lstat()
                if not os.path.samestat(inventory[Path(child.name)], after):
                    raise FileExistsError('Archive entry changed during publication.')
                subtree = {name.relative_to(child.name): info for name, info in inventory.items()
                           if name.is_relative_to(child.name)}
                subtree[Path('.')] = after
                moved[target] = subtree
            expected.add(child.name)
        check_target()
        for target, subtree in moved.items():
            if not _unchanged(target, subtree):
                raise FileExistsError('Archive changed during publication.')
        if copied:
            _verify_copy(dest, copied, selected=True)
        else:
            staged.rmdir()
    except BaseException as error:
        try:
            retained = os.path.samestat(selected, dest.lstat())
        except OSError:
            retained = False
        if retained:
            _rollback_copies(copied, error)
            for target, subtree in reversed(moved.items()):
                try:
                    if _unchanged(target, subtree):
                        _move(target if fd is None else target.name, staged / target.name, src_fd=fd)
                except (OSError, ValueError) as rollback_error:
                    error.add_note(f'Archive rollback incomplete: {rollback_error}')
        raise
    finally:
        if fd is not None:
            os.close(fd)


def _verify_copy(dest, owned, *, selected=False):
    """Require exactly our own created names, including verified metadata."""
    for path, info in owned.items():
        if not same_file_state(info, path.lstat()):
            raise FileExistsError('Archive copy changed during publication.')
    if selected or _directory(owned[dest]):
        actual = set(dest.rglob('*'))
        if actual != set(owned) - {dest, _sidecar(dest)}:
            raise FileExistsError('Archive folder changed during publication.')
