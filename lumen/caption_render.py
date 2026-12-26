"""Offline, literal-text caption burn-in with integer frame boundaries.

Font selection is explicit: a matching local face must cover all visible code
points. We never silently substitute a different family or accept missing glyphs.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import shutil
from . import media_process as subprocess
import sys
import math
import struct
import unicodedata
import tempfile
import threading
from collections import OrderedDict


class CaptionRenderError(ValueError):
    pass


def caption_render_padding(font_size: int, outline_width: int, text: str = '') -> int:
    """Reserve the small rasterizer overhang missing from Pillow metrics.

    Pillow measures the selected face, while FFmpeg's drawtext rasterizer can
    add a few pixels of antialiased side ink at the same nominal advance. Keep
    the padding deterministic and proportional to the face size so the measured
    layout and the decoded export share one safe-area contract.
    """
    # CJK faces show a larger drawtext side overhang than Latin faces. Latin
    # captions keep a one-pixel guard so narrow combining-mark cases do not
    # consume an avoidable extra line.
    has_cjk = any(unicodedata.east_asian_width(char) in ('W', 'F') and char.isalnum()
                  for char in text)
    mark_count = sum(1 for char in text if unicodedata.combining(char))
    base_count = sum(1 for char in text if not char.isspace() and not unicodedata.combining(char))
    max_marks_run = 0
    marks_run = 0
    for char in text:
        if unicodedata.combining(char):
            marks_run += 1
            max_marks_run = max(max_marks_run, marks_run)
        else:
            marks_run = 0
    combining_only = mark_count >= max(1, base_count * 0.8) and max_marks_run >= 2
    if has_cjk:
        return max(4, math.ceil(int(font_size) * 0.08) + max(1, int(outline_width) // 2))
    if combining_only:
        return 1
    if any(unicodedata.combining(char) for char in text):
        return 10
    return max(1, int(outline_width) // 2)


def _roots(directory):
    roots = [Path(directory).expanduser()] if directory else []
    if sys.platform == 'win32':
        roots += [Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts',
                  Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'Microsoft/Windows/Fonts']
    elif sys.platform == 'darwin':
        roots += [Path('/System/Library/Fonts'), Path('/Library/Fonts'), Path.home() / 'Library/Fonts']
    else:
        roots += [Path('/usr/share/fonts'), Path('/usr/local/share/fonts'),
                  Path.home() / '.local/share/fonts', Path.home() / '.fonts']
    if directory and not roots[0].is_dir():
        raise CaptionRenderError('Caption font directory does not exist.')
    return roots


@lru_cache(maxsize=4096)
def _faces(path, size, mtime, ctime):
    return _read_faces(path, size, mtime, ctime)


def _read_faces(path, size, mtime, ctime, check=None):
    from fontTools.ttLib import TTFont, TTCollection, TTLibError
    check_failure = None
    def checked():
        nonlocal check_failure
        try:
            check()
        except Exception as exc:
            check_failure = exc
            raise
    try:
        source = path if check is None else _guarded_font_file(path, checked)
        if Path(path).suffix.lower() in ('.ttc', '.otc'):
            collection = TTCollection(source, lazy=True)
            fonts = collection.fonts
        else:
            collection = None
            fonts = [TTFont(source, lazy=True)]
        result = []
        try:
            for index, font in enumerate(fonts):
                if check is not None: checked()
                names = set()
                for record in font['name'].names:
                    if check is not None: checked()
                    if record.nameID in (1, 4, 6, 16):
                        try: names.add(record.toUnicode().casefold())
                        except (UnicodeError, LookupError): pass
                regular = not bool(font['head'].macStyle & 3)
                result.append((index, frozenset(names), regular))
        finally:
            for font in fonts: font.close()
        return tuple(result)
    except (OSError, ValueError, KeyError, TTLibError, ImportError) as exc:
        if check_failure is not None:
            raise check_failure
        if check is not None and isinstance(exc, CaptionRenderError):
            raise
        return ()


def _guarded_font_paths(root, check, budget):
    """Still-preview-only discovery bounds; ordinary exports retain old traversal."""
    paths = []
    pending = [root]
    while pending:
        directory = pending.pop()
        check()
        budget['dirs'] += 1
        if budget['dirs'] > 2048:
            raise CaptionRenderError('Final-frame font discovery exceeds 2048 directories; use Build preview.')
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    check()
                    budget['entries'] += 1
                    if budget['entries'] > 20000:
                        raise CaptionRenderError('Final-frame font discovery exceeds 20000 entries; use Build preview.')
                    path = Path(entry.path)
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(path)
                    if path.suffix.lower() in ('.ttf', '.otf', '.ttc', '.otc'):
                        budget['fonts'] += 1
                        if budget['fonts'] > 4096:
                            raise CaptionRenderError('Final-frame font discovery exceeds 4096 fonts; use Build preview.')
                        paths.append(path)
        except OSError:
            # Match pathlib's legacy inaccessible-directory traversal policy.
            continue
    return sorted(paths, key=lambda p: ('regular' not in p.name.lower(), str(p)))


def _guarded_font_size(path, size, check):
    from .file_identity import is_plain_file
    check()
    if not is_plain_file(Path(path).lstat()):
        raise CaptionRenderError('Final-frame fonts must be regular local files; use Build preview.')
    if size > 64 * 1024 * 1024:
        raise CaptionRenderError('Final-frame font exceeds 64 MiB; use Build preview.')
    check()


def _read_font_bytes(path, check, *, expected_identity=None, maximum=None):
    """Own verified bytes; never parse a path that can change under the parser."""
    from .file_identity import is_plain_file, path_matches_descriptor, same_file_state
    check()
    path = Path(path)
    before = path.lstat()
    if not is_plain_file(before):
        raise CaptionRenderError('Caption fonts and cache entries must be regular local files.')
    if expected_identity is not None and (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != expected_identity[1:4]:
        raise CaptionRenderError('Caption font changed after discovery.')
    if maximum is not None and before.st_size > maximum:
        raise CaptionRenderError('Final-frame font exceeds 64 MiB; use Build preview.'
                                     if maximum == 64 * 1024 * 1024 else
                                     'Caption font cache exceeds its verified output size.')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags)
    try:
        stream = os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise
    with stream:
        opened = os.fstat(stream.fileno())
        if not is_plain_file(opened) or not path_matches_descriptor(before, opened):
            raise CaptionRenderError('Caption font changed while opening.')
        pieces, size = [], 0
        while True:
            check()
            block = stream.read(1024 * 1024)
            if not block: break
            size += len(block)
            if maximum is not None and size > maximum:
                raise CaptionRenderError('Final-frame font exceeds 64 MiB; use Build preview.'
                                     if maximum == 64 * 1024 * 1024 else
                                     'Caption font cache exceeds its verified output size.')
            pieces.append(block)
        after = os.fstat(stream.fileno())
        if not same_file_state(opened, after) or not same_file_state(before, path.lstat()):
            raise CaptionRenderError('Caption font changed while reading.')
    check()
    return b''.join(pieces)


def _guarded_font_file(path, check, *, expected_identity=None):
    """Read bounded verified bytes before a font parser opens its input."""
    data = _read_font_bytes(path, check, expected_identity=expected_identity, maximum=64 * 1024 * 1024)
    magic = data[:4]
    if magic == b'ttcf':
        if len(data) < 12:
            raise CaptionRenderError('Incomplete final-frame font collection; use Build preview.')
        count = struct.unpack('>I', data[8:12])[0]
        if not 1 <= count <= 64 or len(data) < 12 + count * 4:
            raise CaptionRenderError('Final-frame font collection exceeds 64 faces or is incomplete; use Build preview.')
        offsets = struct.unpack(f'>{count}I', data[12:12 + count * 4])
    elif magic in (b'\x00\x01\x00\x00', b'OTTO', b'true', b'typ1'):
        offsets = (0,)
    else:
        raise CaptionRenderError('Final-frame fonts require uncompressed SFNT/TTC, not WOFF or another format; use Build preview.')
    decoded_name_bytes = 0
    for offset in offsets:
        check()
        if offset + 12 > len(data) or data[offset:offset + 4] not in (b'\x00\x01\x00\x00', b'OTTO', b'true', b'typ1'):
            raise CaptionRenderError('Invalid final-frame font header; use Build preview.')
        tables = struct.unpack('>H', data[offset + 4:offset + 6])[0]
        if not 1 <= tables <= 256 or offset + 12 + tables * 16 > len(data):
            raise CaptionRenderError('Final-frame font exceeds 256 tables or is incomplete; use Build preview.')
        for table in range(tables):
            check()
            start = offset + 12 + table * 16
            location, length = struct.unpack('>II', data[start + 8:start + 16])
            if location + length > len(data):
                raise CaptionRenderError('Final-frame font table exceeds its verified file; use Build preview.')
            if data[start:start + 4] == b'cmap':
                _guarded_cmap(data[location:location + length], check)
            elif data[start:start + 4] == b'name':
                if length < 6:
                    raise CaptionRenderError('Incomplete final-frame font names; use Build preview.')
                version, count, strings = struct.unpack_from('>HHH', data, location)
                if version not in (0, 1) or count > 1024 or 6 + count * 12 > length or strings < 6 + count * 12:
                    raise CaptionRenderError('Final-frame font name table exceeds supported bounds; use Build preview.')
                for record in range(count):
                    check()
                    size, relative = struct.unpack_from('>HH', data, location + 6 + record * 12 + 8)
                    decoded_name_bytes += size
                    if strings + relative + size > length or decoded_name_bytes > 4 * 1024 * 1024:
                        raise CaptionRenderError('Final-frame decoded font names exceed 4 MiB or the verified table; use Build preview.')
    check()
    snapshot = io.BytesIO(data)
    # fontTools' save path consults the input object's name even for in-memory
    # readers. It is metadata only; every font read uses these verified bytes.
    snapshot.name = str(path)
    return snapshot


def _guarded_cmap(data, check):
    """Bound range expansion BEFORE fontTools builds Python character maps.

    A tiny format12/13 group can otherwise expand to billions of entries even
    in a tiny valid-size SFNT. Only the known bounded formats are admitted.
    """
    def reject():
        raise CaptionRenderError('Final-frame font character map exceeds its supported bounds; use Build preview.')
    def u16(offset):
        if offset < 0 or offset + 2 > len(data): reject()
        return struct.unpack_from('>H', data, offset)[0]
    def u32(offset):
        if offset < 0 or offset + 4 > len(data): reject()
        return struct.unpack_from('>I', data, offset)[0]
    if len(data) < 4 or u16(0) != 0: reject()
    records = u16(2)
    if not 1 <= records <= 64 or 4 + records * 8 > len(data): reject()
    seen, expanded = set(), 0
    def reserve(count):
        nonlocal expanded
        expanded += count
        if count < 0 or expanded > 1_114_112: reject()
    for index in range(records):
        check()
        offset = u32(4 + index * 8 + 4)
        if offset in seen: continue
        seen.add(offset)
        fmt = u16(offset)
        if fmt in (0, 4, 6):
            length = u16(offset + 2)
        elif fmt in (10, 12, 13):
            length = u32(offset + 4)
        elif fmt == 14:
            length = u32(offset + 2)
        else:
            reject()
        end = offset + length
        if not length or end > len(data): reject()
        if fmt == 0:
            if length < 262: reject()
            reserve(256)
        elif fmt == 6:
            first, count = u16(offset + 6), u16(offset + 8)
            if first + count > 65536 or 10 + count * 2 > length: reject()
            reserve(count)
        elif fmt == 4:
            twice = u16(offset + 6)
            if twice % 2 or not twice: reject()
            count = twice // 2
            if 16 + count * 8 > length: reject()
            previous = -1
            for group in range(count):
                check()
                last = u16(offset + 14 + group * 2)
                first = u16(offset + 16 + count * 2 + group * 2)
                if first <= previous or last < first: reject()
                previous = last
                reserve(last - first + 1)
        elif fmt == 10:
            first, count = u32(offset + 12), u32(offset + 16)
            if first + count > 0x110000 or 20 + count * 2 > length: reject()
            reserve(count)
        elif fmt in (12, 13):
            count = u32(offset + 12)
            if count > 65536 or 16 + count * 12 > length: reject()
            previous = -1
            for group in range(count):
                check()
                first, last = u32(offset + 16 + group * 12), u32(offset + 20 + group * 12)
                if first <= previous or last < first or last > 0x10FFFF: reject()
                previous = last
                reserve(last - first + 1)
        else:  # Format14 variation maps have two independently sized lists.
            count = u32(offset + 6)
            if count > 512 or 10 + count * 11 > length: reject()
            for group in range(count):
                check()
                record = offset + 10 + group * 11
                for delta, stride in ((3, 4), (7, 5)):
                    sub = u32(record + delta)
                    if not sub: continue
                    start = offset + sub
                    size = u32(start)
                    if start + 4 + size * stride > end or size > 1_114_112: reject()
                    for item in range(size):
                        check()
                        pos = start + 4 + item * stride
                        first = int.from_bytes(data[pos:pos + 3], 'big')
                        span = data[pos + 3] + 1 if stride == 4 else 1
                        if first + span > 0x110000: reject()
                        reserve(span)


def _appledouble_font_metadata(path, size, check):
    """Ignore only companion metadata, including on exFAT volumes."""
    from .file_identity import is_plain_file
    if not path.name.startswith('._') or not 26 <= size <= 1024 * 1024:
        return False
    twin = path.with_name(path.name[2:])
    if not twin.exists() or not is_plain_file(twin.lstat()) or not is_plain_file(path.lstat()):
        return False
    data = _read_font_bytes(path, check or (lambda: None), maximum=1024 * 1024)
    return data.startswith(b'\x00\x05\x16\x07\x00\x02\x00\x00')


def font_identity(style, *, check=None, run_process=None):
    """Return a selected absolute local font path, face index, and stat identity."""
    roots = _roots(style.font_directory)
    if check is not None: check()
    paths = []
    budget = {'dirs': 0, 'entries': 0, 'fonts': 0}
    # Fontconfig is a local lookup optimization, never an authority for fallback.
    if not style.font_directory and shutil.which('fc-match'):
        try:
            match = (run_process or subprocess.run)(['fc-match', '-f', '%{file}', style.font_family],
                                   capture_output=True, text=True, timeout=5)
            candidate = Path(match.stdout)
            if match.returncode == 0 and candidate.is_file() and candidate.suffix.lower() in ('.ttf', '.otf', '.ttc', '.otc'): paths.append(candidate)
        except (OSError, subprocess.TimeoutExpired): pass
        if check is not None: check()
    for root in roots:
        if check is not None: check()
        if root.is_dir():
            if check is None:
                paths.extend(sorted((p for p in root.rglob('*') if p.suffix.lower() in
                                     ('.ttf', '.otf', '.ttc', '.otc')), key=lambda p: ('regular' not in p.name.lower(), str(p))))
            else:
                paths.extend(_guarded_font_paths(root, check, budget))
    family = style.font_family.casefold()
    fallback = None
    seen = set()
    for path in paths:
        if check is not None: check()
        try:
            path = path.resolve(strict=True)
            if path in seen: continue
            seen.add(path)
            stat = path.stat()
            identity = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if check is not None:
                _guarded_font_size(path, stat.st_size, check)
            if _appledouble_font_metadata(path, stat.st_size, check):
                continue
            faces = _faces(*identity) if check is None else _read_faces(*identity, check=check)
            if check is not None: check()
            for index, names, regular in faces:
                if check is not None: check()
                if family in names:
                    choice = (*identity, index)
                    if regular: return choice
                    if fallback is None: fallback = choice
        except OSError:
            continue
        except CaptionRenderError:
            if style.font_directory:
                raise
            continue
    if fallback is not None: return fallback
    raise CaptionRenderError(f'Caption font family "{style.font_family}" was not found locally. Install a local font or choose its family and font directory.')


# Hashes only, scoped to an owner cache path; never share font bytes or caches
# between renderers. A new process must independently extract/validate TTC faces.
_FONT_OUTPUTS = OrderedDict()
_FONT_OUTPUTS_LOCK = threading.Lock()
# Distinct cache owners generally proceed independently without an unbounded
# registry of locks. A publisher and its same-process verifier never race a
# Windows replace on the same destination.
_FONT_PUBLICATION_LOCKS = tuple(threading.RLock() for _ in range(64))


@contextmanager
def _font_publication_guard(destination, check):
    key = os.path.normcase(str(destination.resolve(strict=False)))
    lock = _FONT_PUBLICATION_LOCKS[hash(key) % len(_FONT_PUBLICATION_LOCKS)]
    check()
    while not lock.acquire(timeout=.05):
        check()
    try:
        check()
        yield
    finally:
        lock.release()


def _font_cache_matches(destination, digest, size, check):
    with _font_publication_guard(destination, check):
        return _font_cache_matches_owned(destination, digest, size, check)


def _font_cache_matches_owned(destination, digest, size, check):
    from .file_identity import is_plain_file
    try:
        info = destination.lstat()
    except FileNotFoundError:
        return False
    if not is_plain_file(info):
        raise CaptionRenderError('Caption font cache entry must be a regular local file.')
    if info.st_size != size:
        return False
    data = _read_font_bytes(destination, check, maximum=size)
    return hashlib.sha256(data).hexdigest() == digest


def _publish_font_bytes(destination, data, check):
    """Publish only complete validated bytes, with an exclusively owned temporary."""
    with _font_publication_guard(destination, check):
        return _publish_font_bytes_owned(destination, data, check)


def _publish_font_bytes_owned(destination, data, check):
    digest = hashlib.sha256(data).hexdigest()
    if _font_cache_matches(destination, digest, len(data), check):
        return digest
    fd, temporary = tempfile.mkstemp(prefix='.font-', suffix='.tmp', dir=destination.parent)
    try:
        try:
            stream = os.fdopen(fd, 'wb')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            for offset in range(0, len(data), 1024 * 1024):
                check()
                stream.write(data[offset:offset + 1024 * 1024])
            stream.flush()
            os.fsync(stream.fileno())
        check()
        # Another writer may have published the same immutable output meanwhile.
        if not _font_cache_matches(destination, digest, len(data), check):
            try:
                os.replace(temporary, destination)
            except PermissionError:
                # Windows may deny replacement while an identical published font
                # is open. Accept only independently verified complete bytes.
                if not _font_cache_matches(destination, digest, len(data), check):
                    raise
        return digest
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare_font(style, captions, cache_dir, *, check=None, run_process=None):
    from fontTools.ttLib import TTFont
    identity = (font_identity(style, check=check, run_process=run_process) if run_process is not None else
                font_identity(style) if check is None else font_identity(style, check=check))
    checked = check or (lambda: None)
    checked()
    path, size, mtime, ctime, index = identity
    if check is not None:
        with _guarded_font_file(path, check, expected_identity=identity) as source:
            data = source.read()
    else:
        data = _read_font_bytes(path, checked, expected_identity=identity)
    collection = data[:4] == b'ttcf'
    standalone = data[:4] in (b'\x00\x01\x00\x00', b'OTTO', b'true', b'typ1')
    if not collection and (not standalone or index != 0):
        raise CaptionRenderError('Caption font requires a valid SFNT face or collection.')
    font = TTFont(io.BytesIO(data), fontNumber=index, lazy=True)
    try:
        checked()
        names = set()
        for record in font['name'].names:
            if record.nameID in (1, 4, 6, 16):
                try:
                    names.add(record.toUnicode().casefold())
                except (UnicodeError, LookupError):
                    pass
        if style.font_family.casefold() not in names:
            raise CaptionRenderError('Caption font family changed after discovery.')
        cmap = font.getBestCmap() or {}
        checked()
        # Combining marks are shaping controls. A face may intentionally omit
        # standalone mark glyphs while still carrying the precomposed glyphs
        # that HarfBuzz uses for ordinary accents. They must not be rejected as
        # tofu when the base character is covered.
        required = {ord(c) for caption in captions for c in caption.text
                    if not c.isspace() and unicodedata.category(c) != 'Cf'
                    and not unicodedata.combining(c)
                    and not (0xFE00 <= ord(c) <= 0xFE0F or 0xE0100 <= ord(c) <= 0xE01EF)}
        missing = sorted(required - cmap.keys())
        if missing:
            sample = ', '.join(f'U+{cp:04X}' for cp in missing[:8])
            raise CaptionRenderError(f'Caption font "{style.font_family}" is missing glyphs ({sample}). Choose a local font covering this language; no fallback/tofu will be exported.')
        cache = Path(cache_dir)
        if cache.is_symlink() or getattr(cache, 'is_junction', lambda: False)() or not cache.is_dir():
            raise CaptionRenderError('Caption font cache requires an owned directory.')
        key = hashlib.sha256(data + b'\0font-snapshot-v1\0' + str(index).encode()).hexdigest()
        destination = cache / (key + '.ttf')
        owner_key = str(destination.resolve(strict=False))
        if collection:
            with _FONT_OUTPUTS_LOCK:
                prior = _FONT_OUTPUTS.get(owner_key)
            if prior and _font_cache_matches(destination, prior[0], prior[1], checked):
                checked()
                return destination.resolve()
            output = io.BytesIO()
            font.recalcTimestamp = False  # Deterministic selected-face publication.
            font.save(output)  # Only a collection needs selected-face extraction.
            prepared = output.getvalue()
        else:
            prepared = data  # Preserve every original SFNT byte and all names/glyphs.
        digest = _publish_font_bytes(destination, prepared, checked)
        if collection:
            with _FONT_OUTPUTS_LOCK:
                _FONT_OUTPUTS[owner_key] = (digest, len(prepared))
                _FONT_OUTPUTS.move_to_end(owner_key)
                while len(_FONT_OUTPUTS) > 128:
                    _FONT_OUTPUTS.popitem(last=False)
        checked()
        return destination.resolve()
    finally:
        font.close()


def _filter_path(path):
    # Two filter-parser levels: option quoting, then graph escaping. Forward
    # slashes work on Windows and avoid treating Windows separators as escapes.
    value = str(Path(path).resolve()).replace('\\', '/')
    value = value.replace(':', '\\:').replace("'", "'\\\\\\''")
    return "'" + value + "'"


def _write_caption_textfile(cache_dir, text: str) -> Path:
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
    textfile = Path(cache_dir) / (digest + '.txt')
    textfile.write_text(text, encoding='utf-8', newline='\n')
    return textfile


def _drawtext_stage(font, textfile, *, font_size: int, color: str, outline_width: int,
                    outline_color: str, line_spacing: int, x_expr: str, y_expr: str,
                    first: int, stop: int, alpha_expr: str | None = None,
                    style=None, box_size=None) -> str:
    parts = [
        f'drawtext=fontfile={_filter_path(font)}',
        f'textfile={_filter_path(textfile)}',
        'expansion=none',
        f'fontsize={font_size}',
        f'fontcolor={color}',
        f'borderw={outline_width}',
        f'bordercolor={outline_color}',
        f'line_spacing={line_spacing}',
        'tabsize=4',
        f'x={x_expr}',
        f'y={y_expr}',
    ]
    if style is not None and getattr(style, 'box_enabled', False):
        box_hex = getattr(style, 'box_color', '#0B0D14') or '#0B0D14'
        box_alpha = max(0.0, min(1.0, float(getattr(style, 'box_opacity', 0.65))))
        box_pad = max(0, int(getattr(style, 'box_padding', 10)))
        parts.append('box=1')
        parts.append(f'boxcolor={box_hex}@{box_alpha:.2f}')
        parts.append(f'boxborderw={box_pad}')
        if box_size is not None:
            # drawtext's inferred bounds can collapse on empty edge lines.
            parts.extend((f'boxw={box_size[0]}', f'boxh={box_size[1]}'))
    if style is not None and getattr(style, 'shadow_enabled', False):
        sh_hex = getattr(style, 'shadow_color', '#000000') or '#000000'
        sh_off = max(0, int(getattr(style, 'shadow_offset', 3)))
        if sh_off > 0:
            parts.append(f'shadowcolor={sh_hex}@0.80')
            parts.append(f'shadowx={sh_off}')
            parts.append(f'shadowy={sh_off}')
    if alpha_expr is not None:
        parts.append(f"alpha='{alpha_expr}'")
    parts.append(f"enable='gte(n,{first})*lt(n,{stop})'")
    return ':'.join(parts)


def _fade_alpha_expr(first: int, stop: int, fade_in: int, fade_out: int) -> str:
    fi = max(1, int(fade_in))
    fo = max(1, int(fade_out))
    return (
        f'if(lt(n-{first},{fi}),(n-{first}+1)/{fi},'
        f'if(gt(n,{stop}-1-{fo}),({stop}-n)/{fo},1))'
    )


def _caption_tracking_expr(keys, *, first: int, field: str, rate_ratio=1, origin=None) -> str | None:
    """Balanced piecewise expression keeps 128-point cues below parser depth limits."""
    if not keys:
        return None
    rows = sorted(keys, key=lambda item: int(item['frame']))
    local = f'n-{first}' if first >= 0 else f'n+{-first}'
    if rate_ratio != 1:
        local = f'((n-({float(origin if origin is not None else first):.14g}))/{float(rate_ratio):.14g})'

    def segment(i, j):
        if i == j:
            return str(float(rows[i][field]))
        if i + 1 == j:
            a, b = rows[i], rows[j]
            if b['interpolation'] == 'hold':
                return str(float(a[field]))
            slope = (b[field]-a[field]) / (b['frame']-a['frame'])
            return f'({a[field]:.12g}+({slope:.12g})*(({local})-{a["frame"]}))'
        mid = (i+j)//2
        return f'if(lt({local},{rows[mid]["frame"]}),{segment(i,mid)},{segment(mid,j)})'

    expr = segment(0,len(rows)-1)
    start, end = rows[0], rows[-1]
    return (f'if(lt({local},{start["frame"]}),{start[field]:.12g},'
            f'if(gte({local},{end["frame"]}),{end[field]:.12g},{expr}))')


def _slide_remaining(first, fi, easing):
    t = f"((n-{first})/{fi})"
    if easing == 'linear':
        return f"(1-{t})"
    if easing == 'ease-in':
        return f"(1-pow({t},2))"
    if easing == 'ease-in-out':
        return f"(1-pow({t},2)*(3-2*{t}))"
    return f"pow(1-(n-{first})/{fi},2)"


def _karaoke_filters(font, layout, style, cache_dir, *, cue, frame_offset, rate_ratio,
                     base_x, base_y, bottom_margin, check):
    """Draw one color per run. Partial strings must never measure the block.

    Each filter sees one fixed run on one baseline. Integer project boundaries
    are converted to half-open output intervals only after adding the cue
    origin and subtracting the requested window.
    """
    from dataclasses import replace
    from PIL import ImageFont
    from .caption_karaoke import plan

    face = ImageFont.truetype(str(font), style.font_size, layout_engine=ImageFont.Layout.RAQM)
    spec = plan(cue, layout, face, check)

    def clock(local):
        return math.ceil((cue.start + local - frame_offset) * rate_ratio)

    first, stop = clock(0), clock(cue.duration)
    x = base_x.strip("'").replace('text_w', str(spec.width))
    y = (base_y or f'h-text_h-{bottom_margin}').strip("'").replace('text_h', str(spec.height))
    result = []
    # One background for the full cue. Transparent glyphs, no repeated boxes.
    if style.box_enabled:
        result.append(_drawtext_stage(
            font, _write_caption_textfile(cache_dir, layout.text.replace('\t', '    ')),
            font_size=style.font_size, color='#000000@0', outline_width=0,
            outline_color=style.outline_color, line_spacing=layout.line_spacing,
            x_expr=f"'floor({x})'", y_expr=f"'floor({y})'",
            first=first, stop=stop, style=replace(style, shadow_enabled=False),
            box_size=(max(1, spec.width), spec.height)))

    ink = replace(style, box_enabled=False)
    for run in spec.runs:
        if check:
            check()
        textfile = _write_caption_textfile(cache_dir, run.text)
        onset = clock(run.start)
        for begin, end, color in ((first, onset, style.color),
                                  (onset, stop, style.karaoke_highlight_color)):
            if begin < end:
                result.append(_drawtext_stage(
                    font, textfile,
                    font_size=style.font_size, color=color,
                    outline_width=style.outline_width, outline_color=style.outline_color,
                    line_spacing=0, x_expr=f"'floor({x})+{run.x}'",
                    y_expr=f"'floor({y})+{run.baseline}-ascent'",
                    first=begin, stop=end, style=ink))
    return result


def _animated_caption_filters(font, layout, style, cache_dir, *,
                              first: int, stop: int, bottom_margin: int,
                              project_height: int, anim_frames: int,
                              base_x: str = '(w-text_w)/2',
                              base_y: str | None = None,
                              slide_easing: str = 'ease-out') -> list[str]:
    span = stop - first
    anim = getattr(style, 'animation', 'none') or 'none'
    base_textfile = _write_caption_textfile(cache_dir, layout.text)
    y_default = f'h-text_h-{bottom_margin}' if base_y is None else base_y
    if anim == 'none' or span <= 1:
        return [_drawtext_stage(
            font, base_textfile,
            font_size=style.font_size, color=style.color,
            outline_width=style.outline_width, outline_color=style.outline_color,
            line_spacing=layout.line_spacing,
            x_expr=base_x, y_expr=y_default,
            first=first, stop=stop, style=style,
        )]

    fi = max(1, min(anim_frames, span // 2))
    fo = max(1, min(max(2, anim_frames // 2), span - fi)) if span > 2 else 1

    if anim == 'fade':
        fo_sym = max(1, min(anim_frames, span - fi))
        return [_drawtext_stage(
            font, base_textfile,
            font_size=style.font_size, color=style.color,
            outline_width=style.outline_width, outline_color=style.outline_color,
            line_spacing=layout.line_spacing,
            x_expr=base_x, y_expr=y_default,
            first=first, stop=stop,
            alpha_expr=_fade_alpha_expr(first, stop, fi, fo_sym),
        )]

    if anim in ('slide_up', 'slide_down'):
        travel = max(16, min(project_height // 4, round(style.font_size * 0.85)))
        sign = '+' if anim == 'slide_up' else '-'
        y_expr = f"'{y_default}{sign}if(lt(n-{first},{fi}),{travel}*{_slide_remaining(first, fi, slide_easing)},0)'"
        return [_drawtext_stage(
            font, base_textfile,
            font_size=style.font_size, color=style.color,
            outline_width=style.outline_width, outline_color=style.outline_color,
            line_spacing=layout.line_spacing,
            x_expr=base_x, y_expr=y_expr,
            first=first, stop=stop,
            alpha_expr=_fade_alpha_expr(first, stop, fi, fo),
        )]

    if anim in ('slide_left', 'slide_right'):
        travel = max(24, min(project_height // 2, round(style.font_size * 2.2)))
        sign = '+' if anim == 'slide_left' else '-'
        x_expr = f"'{base_x}{sign}if(lt(n-{first},{fi}),{travel}*{_slide_remaining(first, fi, slide_easing)},0)'"
        return [_drawtext_stage(
            font, base_textfile,
            font_size=style.font_size, color=style.color,
            outline_width=style.outline_width, outline_color=style.outline_color,
            line_spacing=layout.line_spacing,
            x_expr=x_expr, y_expr=y_default,
            first=first, stop=stop,
            alpha_expr=_fade_alpha_expr(first, stop, fi, fo),
        )]

    if anim == 'zoom_in':
        # Smooth 4-stage cinematic zoom ramp (0.58x -> 0.76x -> 0.91x -> 1.00x).
        entrance = max(4, min(anim_frames, span - 1)) if span >= 5 else 0
        if entrance < 4:
            return [_drawtext_stage(
                font, base_textfile,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=first, stop=stop,
                alpha_expr=_fade_alpha_expr(first, stop, 1, 1),
            )]
        s0 = max(1, round(entrance * 0.30))
        s1 = max(1, round(entrance * 0.34))
        s2 = max(1, entrance - s0 - s1)
        t0, t1, t2, t3 = first, first + s0, first + s0 + s1, first + s0 + s1 + s2
        stages = [
            (t0, t1, max(1, round(style.font_size * 0.58)), '0.45'),
            (t1, t2, max(1, round(style.font_size * 0.78)), '0.78'),
            (t2, t3, max(1, round(style.font_size * 0.93)), '0.95'),
        ]
        result = []
        for a, b, sz, alpha in stages:
            if b <= a:
                continue
            dy = round((sz - style.font_size) / 2)
            y_pos = max(0, bottom_margin - dy)
            y_stage = f'h-text_h-{y_pos}' if base_y is None else base_y
            result.append(_drawtext_stage(
                font, base_textfile,
                font_size=sz, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_stage,
                first=a, stop=b, alpha_expr=alpha,
            ))
        if t3 < stop:
            tail_fo = max(1, min(fo, stop - t3))
            tail_alpha = f'if(gt(n,{stop}-1-{tail_fo}),({stop}-n)/{tail_fo},1)' if tail_fo > 1 else None
            result.append(_drawtext_stage(
                font, base_textfile,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=t3, stop=stop, alpha_expr=tail_alpha,
            ))
        return result

    if anim == 'glitch_in':
        # Kinetic horizontal jitter + flicker during entrance frames, settling cleanly at center.
        jitter = max(8, min(42, round(style.font_size * 0.45)))
        x_expr = f"'{base_x}+if(lt(n-{first},{fi}),{jitter}*sin((n-{first}+1)*9.5)*(1-(n-{first})/{fi}),0)'"
        alpha_expr = (
            f'if(lt(n-{first},{fi}),if(eq(mod(n-{first},2),0),0.35,0.95),'
            f'if(gt(n,{stop}-1-{fo}),({stop}-n)/{fo},1))'
        )
        return [_drawtext_stage(
            font, base_textfile,
            font_size=style.font_size, color=style.color,
            outline_width=style.outline_width, outline_color=style.outline_color,
            line_spacing=layout.line_spacing,
            x_expr=x_expr, y_expr=y_default,
            first=first, stop=stop,
            alpha_expr=alpha_expr,
        )]

    if anim == 'pop_in':
        # 3 short elastic bounce stages (0.72x -> 1.12x -> 0.96x) into resting 1.0x.
        entrance = max(3, min(anim_frames, span - 1)) if span >= 4 else 0
        if entrance < 3:
            return [_drawtext_stage(
                font, base_textfile,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=first, stop=stop,
                alpha_expr=_fade_alpha_expr(first, stop, 1, 1),
            )]
        s0 = max(1, round(entrance * 0.30))
        s1 = max(1, round(entrance * 0.38))
        s2 = max(1, entrance - s0 - s1)
        t0, t1, t2, t3 = first, first + s0, first + s0 + s1, first + s0 + s1 + s2
        stages = [
            (t0, t1, max(1, round(style.font_size * 0.72)), '0.70'),
            (t1, t2, max(1, min(project_height - 2, round(style.font_size * 1.12))), '1'),
            (t2, t3, max(1, round(style.font_size * 0.96)), '1'),
        ]
        result = []
        for a, b, sz, alpha in stages:
            if b <= a:
                continue
            dy = round((sz - style.font_size) / 2)
            y_pos = max(0, bottom_margin - dy)
            y_stage = f'h-text_h-{y_pos}' if base_y is None else base_y
            result.append(_drawtext_stage(
                font, base_textfile,
                font_size=sz, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_stage,
                first=a, stop=b, alpha_expr=alpha,
            ))
        if t3 < stop:
            tail_fo = max(1, min(fo, stop - t3))
            tail_alpha = f'if(gt(n,{stop}-1-{tail_fo}),({stop}-n)/{tail_fo},1)' if tail_fo > 1 else None
            result.append(_drawtext_stage(
                font, base_textfile,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=t3, stop=stop, alpha_expr=tail_alpha,
            ))
        return result

    if anim == 'typewriter':
        # Progressive reveal preserving layout line breaks, capped to <= 16 steps.
        text = layout.text
        visible_positions = [i + 1 for i, ch in enumerate(text) if not ch.isspace()]
        if len(visible_positions) <= 1 or span < 3:
            return [_drawtext_stage(
                font, base_textfile,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=first, stop=stop,
            )]
        reveal_span = max(2, min(span - 1, max(anim_frames, round(span * 0.65))))
        step_count = min(16, len(visible_positions), reveal_span)
        cut_indices = []
        for s in range(step_count):
            pos_idx = min(len(visible_positions) - 1, int(round((s + 1) * len(visible_positions) / step_count)) - 1)
            cut = visible_positions[pos_idx]
            if not cut_indices or cut > cut_indices[-1]:
                cut_indices.append(cut)
        if cut_indices[-1] != len(text):
            cut_indices[-1] = len(text)

        result = []
        n_steps = len(cut_indices)
        for idx, cut in enumerate(cut_indices):
            seg_start = first + (idx * reveal_span) // n_steps
            seg_end = (first + ((idx + 1) * reveal_span) // n_steps) if idx < n_steps - 1 else stop
            if seg_end <= seg_start:
                continue
            partial = text[:cut]
            tf = base_textfile if idx == n_steps - 1 else _write_caption_textfile(cache_dir, partial)
            tail_alpha = None
            if idx == n_steps - 1 and seg_end - seg_start > 2:
                tail_fo = max(1, min(fo, seg_end - seg_start - 1))
                tail_alpha = f'if(gt(n,{stop}-1-{tail_fo}),({stop}-n)/{tail_fo},1)'
            result.append(_drawtext_stage(
                font, tf,
                font_size=style.font_size, color=style.color,
                outline_width=style.outline_width, outline_color=style.outline_color,
                line_spacing=layout.line_spacing,
                x_expr=base_x, y_expr=y_default,
                first=seg_start, stop=seg_end, alpha_expr=tail_alpha,
            ))
        return result

    return [_drawtext_stage(
        font, base_textfile,
        font_size=style.font_size, color=style.color,
        outline_width=style.outline_width, outline_color=style.outline_color,
        line_spacing=layout.line_spacing,
        x_expr=base_x, y_expr=y_default,
        first=first, stop=stop, style=style,
    )]


def caption_filters(project, cache_dir, *, check=None, frame_offset=0, run_process=None, output_rate=None):
    """Drawtext n is zero-based, unlike ASS's centisecond time quantization."""
    if not project.captions: return []
    style = project.caption_style
    rate_ratio = output_rate / project.fps if output_rate is not None else 1
    anim_frames = max(2, round(getattr(style, 'animation_frames', 8) * rate_ratio))
    font = (prepare_font(style, project.captions, cache_dir, check=check, run_process=run_process)
            if run_process is not None else
            prepare_font(style, project.captions, cache_dir) if check is None else
            prepare_font(style, project.captions, cache_dir, check=check))
    from .caption_layout import layout_caption, CaptionLayoutError
    base_horizontal_margin = math.ceil(project.width * style.safe_margin_percent / 100)
    # Leave room for stroke at every output edge, including a requested zero margin.
    base_horizontal_margin = max(base_horizontal_margin, style.outline_width + 1)
    bottom_margin = max(style.margin_bottom, style.outline_width + 1)
    v_pad = style.outline_width + 1
    default_available_height = project.height - bottom_margin - v_pad
    custom_available_height = project.height - 2 * v_pad
    style_offset_x = int(getattr(style, 'offset_x', 0) or 0)
    filters = []
    for caption in sorted(project.captions, key=lambda c: (c.layer, c.start, c.id)):
        if check is not None: check()
        horizontal_margin = base_horizontal_margin + caption_render_padding(
            style.font_size, style.outline_width, caption.text)
        available_width = project.width - 2 * horizontal_margin
        has_custom_y = caption.pos_y is not None or bool(caption.tracking_keyframes)
        avail_h = custom_available_height if has_custom_y else default_available_height
        try:
            layout = layout_caption(caption.text, font, style.font_size,
                                    available_width, avail_h,
                                    outline_width=style.outline_width, max_lines=style.max_lines,
                                    **({'check': check} if check is not None else {}))
        except CaptionLayoutError as exc:
            raise CaptionRenderError(f'Caption {caption.id} cannot fit safely: {exc}') from exc
        if check is not None: check()
        # The first output-frame start at/after each source endpoint keeps the
        # cue half-open, including fractional delivery ratios. Tracking
        # expressions use this same local clock.
        first = math.ceil((caption.start - frame_offset) * rate_ratio)
        stop = math.ceil((caption.end - frame_offset) * rate_ratio)
        pos_x = getattr(caption, 'pos_x', None)
        pos_y = getattr(caption, 'pos_y', None)
        tracking_x = _caption_tracking_expr(getattr(caption, 'tracking_keyframes', ()), first=first, field='x',
                                            rate_ratio=rate_ratio, origin=(caption.start-frame_offset)*rate_ratio)
        tracking_y = _caption_tracking_expr(getattr(caption, 'tracking_keyframes', ()), first=first, field='y',
                                            rate_ratio=rate_ratio, origin=(caption.start-frame_offset)*rate_ratio)
        if tracking_x is not None:
            base_x = f"'max({horizontal_margin},min(w-text_w-{{margin}},({tracking_x})*w-text_w/2))'".format(margin=horizontal_margin)
        elif pos_x is not None:
            cx_px = round(float(pos_x) * project.width)
            base_x = f"'max({horizontal_margin},min(w-text_w-{horizontal_margin},{cx_px}-text_w/2))'"
        elif style_offset_x != 0:
            sign_ox = f'+{style_offset_x}' if style_offset_x > 0 else str(style_offset_x)
            base_x = f"'max({horizontal_margin},min(w-text_w-{horizontal_margin},(w-text_w)/2{sign_ox}))'"
        else:
            base_x = f"'max({horizontal_margin},min(w-text_w-{horizontal_margin},(w-text_w)/2))'"
        if tracking_y is not None:
            base_y = f"'max({v_pad},min(h-text_h-{v_pad},({tracking_y})*h-text_h/2))'"
        elif pos_y is not None:
            cy_px = round(float(pos_y) * project.height)
            base_y = f"'max({v_pad},min(h-text_h-{v_pad},{cy_px}-text_h/2))'"
        else:
            base_y = None
        # Strip outer quotes when _animated_caption_filters embeds base_x/base_y into an animated expression.
        raw_base_x = base_x[1:-1] if base_x.startswith("'") and base_x.endswith("'") else base_x
        raw_base_y = (base_y[1:-1] if (base_y and base_y.startswith("'") and base_y.endswith("'")) else base_y)
        # Keep exact quoting for static/fade expressions while passing unquoted inner expressions for slide/glitch.
        anim = getattr(style, 'animation', 'none') or 'none'
        if anim == 'karaoke':
            filters.extend(_karaoke_filters(
                font, layout, style, cache_dir, cue=caption, frame_offset=frame_offset,
                rate_ratio=rate_ratio, base_x=base_x, base_y=base_y,
                bottom_margin=bottom_margin, check=check))
            continue
        eff_base_x = raw_base_x if anim in ('slide_left', 'slide_right', 'glitch_in') else base_x
        eff_base_y = raw_base_y if anim in ('slide_up', 'slide_down') else base_y
        filters.extend(_animated_caption_filters(
            font, layout, style, cache_dir,
            first=first, stop=stop, bottom_margin=bottom_margin,
            project_height=project.height, anim_frames=anim_frames,
            base_x=eff_base_x, base_y=eff_base_y, slide_easing=caption.slide_easing,
        ))
    return filters
