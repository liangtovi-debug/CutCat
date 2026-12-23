"""Export a selected clip's straight portrait matte, before timeline compositing."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import tempfile

from . import media_process
from .media import ffmpeg_binary, ffprobe_binary
from .model import ClipEffect
from .render import ExportCancellation, RenderEngine, RenderError, _cancel_check

_COLLISION = 'Output already exists. Choose a new filename; overwriting is disabled.'
_ALPHA_FAILURE = 'VP9 transparency verification failed. No file was saved.'
_HASH_OUTPUT = ['-an', '-fps_mode', 'passthrough', '-c:v', 'rawvideo', '-threads', '1',
                '-pix_fmt', 'gray', '-f', 'hash', '-hash', 'sha256', 'pipe:1']


def _encode_and_verify(segment, staged, project, frames, cancel, progress):
    check = _cancel_check(cancel)
    def run(args):
        result = media_process.run_cancellable(
            [args[0], '-v', 'error', '-protocol_whitelist', 'file,pipe', *args[1:]],
            check_cancel=check, capture_output=True, timeout=3600)
        if result.returncode:
            raise RenderError('Transparent WebM requires FFmpeg with the libvpx-vp9 encoder and decoder.')
        return result.stdout

    # Hash the exact alpha plane presented to libvpx. A WebM alpha tag alone
    # is insufficient: some decoders silently return an opaque YUV picture.
    graph = ('[0:V:0]scale=out_color_matrix=bt709:in_range=full:out_range=tv,'
             'format=yuva420p,split[webm][ref];[ref]alphaextract[matte]')
    expected = run([ffmpeg_binary(), '-nostdin', '-n', '-xerror', '-i', str(segment),
                    '-filter_complex_threads', '1', '-filter_complex', graph,
                    '-map', '[webm]', '-an', '-map_metadata', '-1', '-c:v', 'libvpx-vp9',
                    '-lossless', '1', '-auto-alt-ref', '0', '-row-mt', '1', '-threads', '4',
                    '-deadline', 'good', '-cpu-used', '4', '-pix_fmt', 'yuva420p',
                    '-fps_mode', 'passthrough', '-color_range', 'tv', '-colorspace', 'bt709',
                    '-color_trc', 'bt709', '-color_primaries', 'bt709',
                    '-metadata:s:v:0', 'alpha_mode=1', '-f', 'webm', str(staged),
                    '-map', '[matte]', *_HASH_OUTPUT])
    progress(.82)
    actual = run([ffmpeg_binary(), '-nostdin', '-xerror', '-c:v', 'libvpx-vp9',
                  '-i', str(staged), '-map', '0:V:0', '-vf', 'alphaextract', *_HASH_OUTPUT])
    if not re.fullmatch(rb'SHA256=[0-9a-f]{64}', expected.strip()) or actual.strip() != expected.strip():
        raise RenderError(_ALPHA_FAILURE)
    raw = run([ffprobe_binary(), '-count_frames', '-show_entries',
               'stream=codec_name,width,height,avg_frame_rate,nb_read_frames:stream_tags=alpha_mode',
               '-of', 'json', str(staged)])
    try:
        stream, = json.loads(raw)['streams']
        tags = {k.lower(): v for k, v in stream['tags'].items()}
        if (stream['codec_name'] != 'vp9' or tags.get('alpha_mode') != '1'
                or (stream['width'], stream['height']) != (project.width, project.height)
                or Fraction(stream['avg_frame_rate']) != project.fps
                or int(stream['nb_read_frames']) != frames):
            raise RenderError(_ALPHA_FAILURE)
    except (KeyError, ValueError, TypeError, ZeroDivisionError, AttributeError) as exc:
        raise RenderError(_ALPHA_FAILURE) from exc


def export_portrait_webm(project, clip_id, destination, *, cancel=None, progress=None):
    """Use a detached project, retaining original sources and timing. No audio."""
    check = _cancel_check(cancel)
    progress = progress or (lambda _: None)
    check()
    path = Path(destination).expanduser()
    if path.suffix.lower() != '.webm':
        raise RenderError('Choose a .webm filename for the transparent portrait.')
    output = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(output):
        raise RenderError(_COLLISION)
    project.validate()
    clip = next((c for c in project.clips if c.id == clip_id and project.is_video_track(c.track)), None)
    media = next((m for m in project.media if clip and m.id == clip.media_id), None)
    if media is None or not media.has_video or media.compound_id:
        raise RenderError('Select a video clip from a local file first.')
    if project.width % 2 or project.height % 2:
        raise RenderError('Transparent WebM requires even frame dimensions.')
    # This is a reusable foreground asset. Apply a single, full-clip matte,
    # never the background track, time-varying FX layers or other graphics.
    effect = max((e for e in clip.effects if e.kind == 'portrait_cutout' and e.enabled and e.amount > 0),
                 key=lambda e:e.amount, default=ClipEffect('portrait', 'portrait_cutout', 1.))
    selected = replace(clip, effects=[effect])
    view = replace(project, effect_clips=[])
    progress(.04)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.cutcat-alpha-') as directory:
        staged = Path(directory) / 'portrait.webm'
        engine = RenderEngine()
        try:
            segment = engine._graded_segment(media, selected, view, cancel)
            check()
            progress(.6)
            _encode_and_verify(segment, staged, view, clip.duration, cancel, progress)
        finally:
            engine.close()
        progress(.98)
        if isinstance(cancel, ExportCancellation):
            cancel.begin_publication()
        else:
            check()
        try:
            if os.name == 'nt':
                os.rename(staged, output)
            else:
                os.link(staged, output)
        except FileExistsError as exc:
            raise RenderError(_COLLISION) from exc
    progress(1.)
    return output
