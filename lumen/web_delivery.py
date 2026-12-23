"""Deliver the composited timeline, distinct from isolated alpha WebM and title cards."""
from __future__ import annotations

import base64
import hashlib
from html import escape
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import media_process
from .media import ffmpeg_binary, ffprobe_binary
from .timing import sample_boundary
from .render import ExportCancellation, RenderEngine, RenderError, _cancel_check

_EXISTS = 'Output already exists. Choose a new filename; overwriting is disabled.'
_FAILED = 'WebM verification failed. Check FFmpeg VP9 and Opus support.'
# The inline script is fixed and hash-allowed. No project strings become code.
_SCRIPT = """const movie=document.querySelector('video');
const cues=[...document.querySelectorAll('button[data-time]')];
for(const cue of cues)cue.onclick=()=>{movie.currentTime=Number(cue.dataset.time);movie.focus()};
movie.ontimeupdate=()=>{for(const cue of cues)cue.setAttribute('aria-current',
 String(movie.currentTime>=Number(cue.dataset.time)&&movie.currentTime<Number(cue.dataset.end)))};"""
_STYLE = """*{box-sizing:border-box}body{margin:0;background:#101316;color:#eef1f5;font:16px system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:4vw}header{display:flex;align-items:center;gap:12px;margin-bottom:20px}
b{color:#77e6cb;letter-spacing:.05em}small,time{font-variant-numeric:tabular-nums;color:#a0aab5;font-size:13px}
small{margin-left:auto}section{display:flex;gap:16px;flex-wrap:wrap}
video{flex:3 1 560px;min-width:0;width:100%;max-height:78vh;background:#040506;border-radius:12px}
aside{flex:1 1 280px;max-height:78vh;overflow-y:auto;min-width:0}aside:empty{display:none}
button{width:100%;display:grid;grid-template-columns:auto 1fr;align-items:baseline;gap:14px;
white-space:pre-wrap;overflow-wrap:anywhere;text-align:left;color:inherit;background:none;border:0;
padding:12px;border-radius:8px;cursor:pointer;font:inherit;line-height:1.5}
button:hover,button[aria-current=true]{background:#233339}button[aria-current=true] time{color:#77e6cb}
:focus-visible{outline:2px solid #77e6cb;outline-offset:-2px}"""


def _write_player(project, movie, output, check):
    # Stream base64 in complete blocks. Metadata, media paths and API settings
    # are never serialized. The only text from the project is visible captions.
    digest = base64.b64encode(hashlib.sha256(_SCRIPT.encode()).digest()).decode()
    fps = float(project.fps)
    with output.open('xb') as target, movie.open('rb') as source:
        def write(value):
            target.write(value.encode('utf-8'))
        write(f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CutCat Studio</title><style>{_STYLE}</style></head><body><main>
<header><b>CutCat Studio</b><small>{project.width} × {project.height} · {fps:.3f} fps</small></header>
<section><video controls playsinline preload="metadata" src="data:video/mp4;base64,""")
        while True:
            check()
            chunk = source.read(3 * 256 * 1024)
            if not chunk:
                break
            target.write(base64.b64encode(chunk))
        write('"></video><aside>')
        for cue in sorted(project.captions, key=lambda c: (c.start, c.layer, c.id)):
            check()
            seconds = int(cue.start / fps)
            write(f'<button data-time="{cue.start/fps:.9f}" data-end="{cue.end/fps:.9f}">'
                  f'<time>{seconds//60:02}:{seconds%60:02}</time><span>{escape(cue.text)}</span></button>')
        write(f'</aside></section></main><script>{_SCRIPT}</script></body></html>')


def _encode_webm(project, movie, output, check):
    def run(binary, args):
        completed = media_process.run_cancellable([binary, '-v', 'error', '-protocol_whitelist', 'file,pipe', *args],
                                                  check_cancel=check, capture_output=True, timeout=21600)
        if completed.returncode:
            raise RenderError(_FAILED)
        return completed.stdout
    samples = sample_boundary(project.duration_frames, project.fps)
    run(ffmpeg_binary(), ['-nostdin', '-n', '-xerror', '-i', str(movie), '-map', '0:v:0', '-map', '0:a:0',
        '-map_metadata', '-1', '-map_chapters', '-1', '-c:v', 'libvpx-vp9', '-crf', '22', '-b:v', '0',
        '-row-mt', '1', '-deadline', 'good', '-cpu-used', '4', '-threads', '4', '-pix_fmt', 'yuv420p',
        '-fps_mode', 'passthrough', '-af', f'apad=whole_len={samples},atrim=end_sample={samples}',
        '-c:a', 'libopus', '-b:a', '160k', '-ar', '48000', '-ac', '2', str(output)])
    raw = run(ffprobe_binary(), ['-count_frames', '-show_streams', '-show_format', '-of', 'json', str(output)])
    try:
        meta = json.loads(raw)
        video, audio = meta['streams']
        if (video['codec_name'] != 'vp9' or audio['codec_name'] != 'opus'
                or (video['width'], video['height']) != (project.width, project.height)
                or int(video['nb_read_frames']) != project.duration_frames
                or int(audio['sample_rate']) != 48000 or audio['channels'] != 2
                or int(audio['nb_read_frames']) < 1
                or not abs(float(meta['format']['duration']) - project.duration_frames/float(project.fps)) < .08):
            raise RenderError(_FAILED)
    except (ValueError, TypeError, KeyError) as exc:
        raise RenderError(_FAILED) from exc


def export_web(project, destination, *, cancel=None, progress=None):
    """Use the normal source-media render and publish only a verified, completed file."""
    check = _cancel_check(cancel)
    check()
    project.validate()
    progress = progress or (lambda value: None)
    path = Path(destination).expanduser()
    suffix = path.suffix.lower()
    if suffix not in ('.webm', '.html'):
        raise RenderError('Choose a .webm or .html filename.')
    output = path.parent.resolve(strict=True) / path.name
    if os.path.lexists(output):
        raise RenderError(_EXISTS)
    with TemporaryDirectory(dir=output.parent, prefix='.cutcat-web-') as directory:
        staged = Path(directory) / ('published' + suffix)
        # The intermediate encode must never acquire the publication lock.
        token = SimpleNamespace(is_set=cancel.is_set) if cancel is not None else None
        engine = RenderEngine(timeout=21600)
        try:
            movie = engine.render(project, Path(directory) / 'sequence.mp4',
                                  progress=lambda value: progress(value * .72), cancel=token)
        finally:
            engine.close()
        check()
        if suffix == '.html':
            _write_player(project, movie, staged, check)
        else:
            _encode_webm(project, movie, staged, check)
        progress(.99)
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
            raise RenderError(_EXISTS) from exc
    progress(1.)
    return output
