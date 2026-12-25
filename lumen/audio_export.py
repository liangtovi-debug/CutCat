"""Audio-only export using the same timeline PCM mix as video."""
from __future__ import annotations

import errno
import os
import sys
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import media_process as subprocess
from .audio_components import clip_emits_source_audio
from .audio_mix import compile_audio_mix
from .audio_timing import compile_audio_timing, ensure_retime_audio_capability, project_audio_offset
from .media import ffmpeg_binary, probe
from .render import ExportCancellation, RenderCancelled, verify_generated_sources


_COLLISION = 'Output already exists. Choose a new filename; overwriting is disabled.'
_UNSUPPORTED_DESTINATION = 'This drive does not support safe audio export. Choose an APFS drive or another location.'
_MP3_UNAVAILABLE = 'The current FFmpeg does not support MP3 export. Choose WAV or use an FFmpeg build with MP3 support.'
_UNSUPPORTED_PUBLICATION = {errno.EXDEV, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP}


def _link_without_replacing(staged, out):
    os.link(staged, out, follow_symlinks=False)


def _preflight_mac_audio_export(parent):
    # Exercise the same atomic publication operation inside a disposable
    # directory. Never create or reserve the requested output during the check.
    with tempfile.TemporaryDirectory(prefix='.cutcat-audio-check-', dir=parent) as directory:
        staged = Path(directory) / 'staged'
        staged.touch(exist_ok=False)
        try:
            _link_without_replacing(staged, Path(directory) / 'published')
        except OSError as exc:
            if exc.errno in _UNSUPPORTED_PUBLICATION:
                raise RuntimeError(_UNSUPPORTED_DESTINATION) from exc
            raise

def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError('Audio export cancelled.')


def _require_mp3_export(binary, *, remaining):
    """Check both output components on the executable that will render the mix."""
    def listing(option):
        timeout = min(5.0, remaining())
        try:
            result = subprocess.run_cancellable(
                [binary, '-hide_banner', '-nostdin', option], check_cancel=remaining,
                timeout=timeout, capture_output=True, text=True,
            )
        except (OSError, subprocess.SubprocessError):
            # Preserve actual job cancellation/deadline rather than reporting a
            # missing capability when the job was interrupted.
            remaining()
            return ()
        remaining()
        return tuple(line.split() for line in result.stdout.splitlines()) if result.returncode == 0 else ()

    has_encoder = any(len(row) >= 2 and len(row[0]) == 6 and row[0].startswith('A')
                      and row[1] == 'libmp3lame' for row in listing('-encoders'))
    if not has_encoder or not any(len(row) >= 2 and row[0] in ('E', 'DE')
                                  and row[1] == 'mp3' for row in listing('-muxers')):
        raise RuntimeError(_MP3_UNAVAILABLE)


def _encode_audio(command, *, remaining):
    """Finish or reap the sole encoder before its staging directory is removed."""
    remaining()
    # A file avoids blocking the worker on a full diagnostic pipe. Read only
    # the tail after exit, retaining FFmpeg's actionable failure message.
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.DEVNULL, stderr=log)
        try:
            while True:
                try:
                    status = process.wait(timeout=min(.05, remaining()))
                    break
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                try:
                    process.kill()
                finally:
                    process.wait()
        log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
        return subprocess.CompletedProcess(command, status, None, log.read(4096))


def export_project_audio(
    project,
    output_path: str | Path,
    *,
    timeout: float = 120.0,
    cancel=None,
) -> Path:
    """Mix all active audio clips across all tracks into a stereo 48 kHz WAV or MP3."""
    requested = Path(output_path).expanduser()
    if requested.suffix.lower() not in ('.wav', '.mp3'):
        raise ValueError('Audio export filename must end in .wav or .mp3.')
    out = requested.parent.resolve(strict=True) / requested.name
    try:
        out.lstat()
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(_COLLISION)
    if any(Path(item.path).expanduser().resolve() == out for item in project.media):
        raise ValueError('An audio export cannot replace an input media path, including an offline source.')
    _check_cancel(cancel)
    deadline = time.monotonic() + timeout

    def remaining():
        _check_cancel(cancel)
        left = deadline - time.monotonic()
        if left <= 0:
            raise RuntimeError('Audio export timed out.')
        return left

    project.validate()
    media_map = {m.id: m for m in project.media}
    active = [c for c in project.clips if clip_emits_source_audio(c, media_map[c.media_id])]
    if not active:
        raise ValueError('No active audio clips to export.')
    audible = [(c, media_map[c.media_id]) for c in active
               if not compile_audio_timing(c, project.fps, media_map[c.media_id].audio_offset).silent]
    if sys.platform == 'darwin':
        remaining()
        _preflight_mac_audio_export(out.parent)
        remaining()
    binary = ffmpeg_binary()
    mp3 = out.suffix.lower() == '.mp3'
    if mp3:
        _require_mp3_export(binary, remaining=remaining)
    used_media = {m.id for _, m in audible}
    from .audio_crossfade import publication_guard
    verify_publication = publication_guard(project)
    verify_generated_sources(replace(project, clips=[c for c, _ in audible]), cancel)
    for mid in used_media:
        remaining()
        item = media_map[mid]
        source = Path(item.path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError('An audio source is not a local file.')
        fresh = probe(source, input_encoding=item.input_encoding,
                      run_process=partial(subprocess.run_cancellable, check_cancel=remaining))
        remaining()
        if not fresh.has_audio:
            raise ValueError('An audio source no longer contains its recorded audio stream.')
        if item.has_video != fresh.has_video:
            raise ValueError('An audio source no longer matches its recorded stream types.')
        exact_pcm = item.sound_provenance or (item.speech_provenance and item.speech_provenance.sample_count)
        offset = project_audio_offset(item, has_video=fresh.has_video, has_audio=fresh.has_audio,
                                      measured=fresh.audio_offset)
        media_map[mid] = replace(item, path=str(source), audio_offset=offset,
                                 decoded_video_end_num=fresh.decoded_video_end_num,
                                 decoded_video_end_den=fresh.decoded_video_end_den,
                                 duration=item.duration if exact_pcm else fresh.duration)
    replace(project, media=list(media_map.values())).validate()
    if project.audio_crossfades:
        from .audio_crossfade import verify_overlap_sources
        verify_overlap_sources(project, media_map, check_cancel=remaining)
    mix = compile_audio_mix(project, media_map)
    if any(c.speed != 1 for c, _ in audible):
        ensure_retime_audio_capability(binary, min(remaining(), 30.0))
    cmd = [binary, '-v', 'error', '-nostdin', '-n', '-xerror',
           '-filter_complex_threads', '1', *mix.inputs]
    codec = ['-map', '[aout]', '-vn', '-sn', '-dn', '-ar', '48000', '-ac', '2']
    if mp3:
        codec += ['-c:a', 'libmp3lame', '-b:a', '320k', '-f', 'mp3']
    else:
        codec += ['-c:a', 'pcm_s16le']

    # Encode to a private name on the destination volume. Neither FFmpeg nor
    # cancellation owns the final path until the atomic no-replace publish.
    with tempfile.TemporaryDirectory(prefix='.cutcat-mixdown-', dir=out.parent,
                                     ignore_cleanup_errors=True) as directory:
        staged = Path(directory) / ('audio' + out.suffix.lower())
        # The same option-file syntax as video avoids Windows command-line
        # length limits on timeline gain and timing filters.
        graph_path = Path(directory) / 'mix.ffgraph'
        graph_path.write_text(mix.graph, encoding='utf-8')
        res = _encode_audio([*cmd, '-/filter_complex', str(graph_path), *codec, str(staged)],
                            remaining=remaining)
        _check_cancel(cancel)
        if res.returncode != 0 or not staged.is_file() or not staged.stat().st_size:
            err = res.stderr.decode('utf-8', errors='replace').strip()
            raise RuntimeError(f'Audio export failed: {err[-240:]}')
        if verify_publication:
            verify_publication()
        # Once publication wins, a later Cancel cannot erase its outcome
        # from the UI, including a collision reported by atomic publication.
        if isinstance(cancel, ExportCancellation):
            try:
                cancel.begin_publication()
            except RenderCancelled as exc:
                raise RuntimeError('Audio export cancelled.') from exc
        else:
            _check_cancel(cancel)
        try:
            if os.name == 'nt':
                os.rename(staged, out)
            else:
                _link_without_replacing(staged, out)
        except FileExistsError as exc:
            raise FileExistsError(_COLLISION) from exc
        except OSError as exc:
            if exc.errno in _UNSUPPORTED_PUBLICATION:
                if sys.platform == 'darwin':
                    raise RuntimeError(_UNSUPPORTED_DESTINATION) from exc
                raise RuntimeError('This disk cannot safely publish a new audio file. Choose a different destination.') from exc
            raise
    return requested
