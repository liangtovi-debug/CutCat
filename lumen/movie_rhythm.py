"""Opt-in, local-only rhythm analysis for a selected independent soundtrack."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import sys
import time

import numpy as np

from . import media_process as subprocess
from .asr import ASRCancelled, _cancelled
from .audio_timing import compile_audio_timing, SAMPLE_RATE
from .file_identity import is_plain_file, same_file_state
from .media import ffmpeg_binary, ffprobe_binary
from .model import Clip
from .movie_model_plan import _fingerprint, _object_no_duplicates
from .movie_music import MusicPulse, NoReliableBeatError
from .timing import round_half_up, sample_boundary

PICK = 'Enhanced beat analysis requires one selected local audio file.'
CHANGED = 'The selected track changed. Select it again and regenerate the draft.'
FAILED = 'Enhanced analysis failed. Check the licensed folder and audio, or select the built-in detector.'
UNRELIABLE = 'No reliable measured impacts. Select another soundtrack or choose the built-in detector.'
LENGTH = 'The measured cuts cannot fill the requested length. Choose a shorter duration or different shots.'
LARGE = 'The selected track is too large for verified local analysis (512 MiB).'
_RATE = 12000
_LIMIT = 512 * 1024
_ROLES = ('silent', 'build', 'release', 'high', 'steady', 'calm')


def _require(ok):
    if not ok:
        raise ValueError(FAILED)


def _state(path):
    from .rhythm_worker import _check_local_path, _require_local
    from contextlib import ExitStack
    try:
        _check_local_path(path)
        p = Path(path)
        if p.is_absolute() and str(p) == path:
            with ExitStack() as stack:
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                fd = os.open('/', flags)
                stack.callback(os.close, fd)
                for part in p.parts[1:-1]:
                    fd = os.open(part, flags, dir_fd=fd)
                    stack.callback(os.close, fd)
                    _require_local(fd)
                info = os.stat(p.name, dir_fd=fd, follow_symlinks=False)
                if is_plain_file(info):
                    return info
    except (OSError, ValueError, RuntimeError):
        pass
    raise ValueError(CHANGED)


def snapshot(media):
    return tuple((item.id, item.path, _state(item.path)) for item in media)


def check_sources(items):
    if any(not same_file_state(before, _state(path)) for _, path, before in items):
        raise ValueError(CHANGED)


def check_draft_sources(draft):
    """One last non-hashing check on the GUI thread. Never stored in project data."""
    entries = getattr(draft, '_measured_sources', ())
    if not entries or not {(m.id, m.path) for m in draft.media} <= {
            (key, path) for key, path, _ in entries}:
        raise ValueError(CHANGED)
    check_sources(entries)


def _digest(fd, count, cancel):
    digest = hashlib.sha256()
    offset = 0
    deadline = time.monotonic() + 30
    while offset < count:
        _require(time.monotonic() <= deadline)
        _cancelled(cancel)
        part = os.pread(fd, min(count-offset, 1024*1024), offset)
        if not part:
            raise ValueError(CHANGED)
        digest.update(part)
        offset += len(part)
    return digest.hexdigest()


@contextmanager
def _selected(media, cancel):
    from .rhythm_worker import _require_local
    before = _state(media.path)
    if before.st_size > 512 * 1024**2:
        raise ValueError(LARGE)
    fd = os.open(media.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        _require_local(fd)
        if not same_file_state(before, os.fstat(fd)):
            raise ValueError(CHANGED)
        identity = _digest(fd, before.st_size, cancel)
        yield fd, identity
        if (_digest(fd, before.st_size, cancel) != identity
                or not same_file_state(before, os.fstat(fd))
                or not same_file_state(before, _state(media.path))):
            raise ValueError(CHANGED)
    finally:
        os.close(fd)


def _pipe(cmd, payload, cap, cancel, *, pass_fds=(), env=None, seconds=24):
    """No shell, inherited stdin, serial-pipe deadlock, scratch files or unbounded logs."""
    _cancelled(cancel)
    deadline = time.monotonic() + seconds
    data = bytearray()
    with selectors.DefaultSelector() as poll:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if payload else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                pass_fds=pass_fds, cwd='/', bufsize=0)
        try:
            for endpoint in (proc.stdout, proc.stderr):
                poll.register(endpoint, selectors.EVENT_READ)
            if payload:
                pending = memoryview(payload)
                os.set_blocking(proc.stdin.fileno(), False)
                poll.register(proc.stdin, selectors.EVENT_WRITE)
            while poll.get_map() or proc.poll() is None:
                _cancelled(cancel)
                _require(time.monotonic() < deadline)
                for item, _ in poll.select(.04):
                    pipe = item.fileobj
                    if pipe is proc.stdin:
                        n = pipe.write(pending[:32768])
                        if n:
                            pending = pending[n:]
                        if pending:
                            continue
                    else:
                        chunk = pipe.read(65536)
                        if chunk:
                            _require(pipe is proc.stdout and len(data)+len(chunk) <= cap)
                            data.extend(chunk)
                            continue
                    poll.unregister(pipe)
                    pipe.close()
            _require(proc.returncode == 0 and data)
            _cancelled(cancel)
            return bytes(data)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()


def _check_audio_streams(fd, cancel):
    # A source may have changed after import but before the analysis snapshot.
    # Use the same pinned descriptor for probing and decoding, including artwork.
    from .source_viewer import SAFE_INPUT_FORMATS
    cmd = [ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file,pipe',
           '-format_whitelist', SAFE_INPUT_FORMATS, '-show_entries',
           'stream=codec_type:stream_disposition=attached_pic', '-of', 'json', f'/dev/fd/{fd}']
    raw = _pipe(cmd, None, 64 * 1024, cancel, pass_fds=(fd,))
    os.lseek(fd, 0, os.SEEK_SET)
    info = json.loads(raw, object_pairs_hook=_object_no_duplicates)
    _require(type(info) is dict and type(info.get('streams')) is list)
    has_audio = False
    for row in info['streams']:
        _require(type(row) is dict and type(row.get('codec_type')) is str)
        if row['codec_type'] == 'video':
            flags = row.get('disposition')
            if not isinstance(flags, dict) or flags.get('attached_pic') != 1:
                raise ValueError(CHANGED)
        if row['codec_type'] == 'audio':
            has_audio = True
    if not has_audio:
        raise ValueError(CHANGED)


def _decode(fd, timing, cancel):
    from .source_viewer import SAFE_INPUT_FORMATS
    cmd = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-protocol_whitelist', 'file,pipe',
           '-format_whitelist', SAFE_INPUT_FORMATS, '-i', f'/dev/fd/{fd}', '-map', '0:a:0',
           '-af', ','.join(timing.filters), '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
           '-f', 'f32le', 'pipe:1']
    raw = _pipe(cmd, None, timing.sample_count * 4, cancel, pass_fds=(fd,))
    _require(len(raw) % 4 == 0 and np.isfinite(np.frombuffer(raw, '<f4')).all())
    # This is a disposable analysis copy. Only the 48 kHz decode clocks the timeline.
    cmd = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-protocol_whitelist', 'pipe',
           '-f', 'f32le', '-ac', '1', '-ar', str(SAMPLE_RATE), '-i', 'pipe:0',
           '-map', '0:a:0', '-ar', str(_RATE), '-f', 'f32le', 'pipe:1']
    samples = len(raw)//4
    expected = Fraction(samples * _RATE, SAMPLE_RATE)
    pcm = _pipe(cmd, raw, 4*min(math.ceil(expected)+1, 120*_RATE), cancel)
    _require(len(pcm) % 4 == 0 and abs(len(pcm)//4 - expected) <= 1)
    return samples, pcm


def _analyze(root, pcm, cancel):
    if getattr(sys, 'frozen', False):
        cmd = [sys.executable, '--lumen-measured-pulse', root]
    else:
        cmd = [sys.executable, '-IB', str(Path(__file__).with_name('rhythm_worker.py').absolute()), root]
    env = dict(PATH='/usr/bin:/bin', HOME='/var/empty', LANG='en_US.UTF-8',
               VECLIB_MAXIMUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    raw = _pipe(cmd, pcm, _LIMIT, cancel, env=env)
    return json.loads(raw.decode('ascii'), object_pairs_hook=_object_no_duplicates)


def _number(value, lo=0., hi=1.):
    _require(type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi)
    return float(value)


def _measure(report, pcm, fps, available, samples):
    """Translate only evidenced transients, never the supplied tempo grid."""
    _require(type(report) is dict and set(report) == {
        'version', 'source', 'bpm', 'confidence', 'samples', 'pcm_sha256', 'events', 'sections', 'warnings'})
    _require(type(report['version']) is int and report['version'] == 1 and
             type(report['samples']) is int and report['samples'] == len(pcm)//4 and
             report['pcm_sha256'] == hashlib.sha256(pcm).hexdigest() and
             type(report['warnings']) is int and 0 <= report['warnings'] <= 10000)
    confidence = _number(report['confidence'])
    if report['source'] == 'fallback' or confidence < .65:
        raise NoReliableBeatError(UNRELIABLE)
    _require(report['source'] == 'auto' and 1 <= len(report['events']) <= 2048 and
             type(report['events']) is list and type(report['sections']) is list and
             1 <= len(report['sections']) <= 2048)
    bpm = _number(report['bpm'], 30, 300)
    buf = np.frombuffer(pcm, '<f4')
    _require(np.isfinite(buf).all())
    duration = len(buf) / _RATE
    def tick(t):
        return round_half_up(Fraction(str(t)) * fps)

    events = []
    last_grid = last_hit = -1.
    for event in report['events']:
        _require(type(event) is dict and set(event)=={
            'grid','impact','band','band_at','confidence','bpm','strength'})
        grid = _number(event['grid'], 0., duration)
        _require(last_grid < grid < duration)
        last_grid = grid
        strength = _number(event['strength'])
        quality = _number(event['confidence'])
        local = None if event['bpm'] is None else _number(event['bpm'],30,300)
        if event['impact'] is None:
            _require(event['band'] is None and event['band_at'] is None)
            continue
        hit = _number(event['impact'], 0., duration)
        _require(last_hit < hit < duration and event['band'] in ('low','mid','high') and
                 _number(event['band_at'], 0., duration) == hit and abs(hit-grid) <= .09)
        last_hit = hit
        frame = tick(hit)
        if quality < .6 or strength <= 0 or frame >= available or hit*SAMPLE_RATE >= samples:
            continue
        n = round(hit*_RATE)
        if np.max(np.abs(buf[max(0,n-480):n+480]), initial=0.) < 1e-5:
            continue
        # A project frame cannot have two independent cut points.
        if events and events[-1][0] == frame:
            if strength <= events[-1][1]:
                continue
            events.pop()
        events.append((frame, strength, local))
    if len(events) < 3:
        raise NoReliableBeatError(UNRELIABLE)

    sections = []
    cursor = 0.
    for section in report['sections']:
        _require(type(section) is dict and set(section)=={
            'start','end','role','energy','confidence','bpm'})
        left = _number(section['start'], 0., duration)
        right = _number(section['end'], 0., duration)
        _require(cursor == left < right and section['role'] in _ROLES)
        cursor = right
        if section['bpm'] is not None:
            _number(section['bpm'], 30, 300)
        energy, quality = _number(section['energy']), _number(section['confidence'])
        start, end = tick(left), min(available,tick(right))
        if start < end:
            sections.append((start, end, section['role'], energy, quality))
    _require(cursor == duration)
    return bpm, confidence, dict(events=tuple(events), sections=tuple(sections),
                                 warnings=report['warnings'])


def measured_profile(project, explicit, root, cancel, progress):
    from .rhythm_worker import verify_root
    if (len(explicit) != 1 or not explicit[0].has_audio or explicit[0].has_video
            or explicit[0].compound_id or abs(explicit[0].audio_offset) > 120):
        raise ValueError(PICK)
    media, = explicit
    fps = project.fps
    try:
        _require(sys.platform == 'darwin' and type(root) is str)
        _cancelled(cancel)
        verify_root(root)
        _state(media.path)
        before, = _fingerprint([media])
        limit = min(project.media_frames(media), int(120 * fps))
        if limit <= 0:
            raise NoReliableBeatError(UNRELIABLE)
        scan = Clip('measured-scan', media.id, project.audio_tracks[0], 0, 0, limit)
        timing = compile_audio_timing(scan, fps, media.audio_offset, pad_tail=False)
        if timing.silent:
            raise NoReliableBeatError(UNRELIABLE)
        with _selected(media, cancel) as (fd, identity):
            progress(.1)
            _check_audio_streams(fd, cancel)
            count, pcm = _decode(fd, timing, cancel)
            available = limit
            while available and sample_boundary(available, fps, SAMPLE_RATE) > count:
                available -= 1
            if available < 2:
                raise NoReliableBeatError(UNRELIABLE)
            progress(.5)
            report = _analyze(root, pcm, cancel)
            bpm, quality, data = _measure(report, pcm, fps, available, count)
            data.update(sha256=identity, samples=count, analysis_sha256=report['pcm_sha256'])
            verify_root(root)
        progress(1.)
        _cancelled(cancel)
        if before != _fingerprint([media])[0]:
            raise ValueError(CHANGED)
        return MusicPulse(bpm, quality, tuple((p,a) for p,a,_ in data['events']),
                          available, media, before, data)
    except (ASRCancelled, NoReliableBeatError):
        raise
    except (ValueError, OSError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        _cancelled(cancel)
        if isinstance(exc, ValueError) and str(exc) in (CHANGED, LARGE):
            raise
        raise ValueError(FAILED) from None
