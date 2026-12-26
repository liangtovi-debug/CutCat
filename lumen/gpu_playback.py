"""Optional bounded GL playback proxy with sample-clocked mixed PCM.

Only whole, steady stacks are admitted. One FFmpeg reader and one muxer run
per window, never per frame. Qt plays the verified single-clock movie while
the next window is prepared. The original timeline and export never see it.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
import threading

import numpy as np

from . import media_process as subprocess
from .audio_components import clip_emits_source_audio
from .audio_timing import compile_audio_timing
from .color_picker_source import _source_identity
from .final_frame_preview import project_signature
from .gpu_layers import eligible_layers, _layer_parameters
from .media import ffmpeg_binary, ffprobe_binary
from .range_audio_mix import compile_range_audio_mix
from .range_preview import (RangePreviewIdentity, RangePreviewSnapshot, RangePreviewWork,
                            _guard, validate_range)
from .render import verify_generated_sources, _n
from .source_playback import _is_grade_active, _apply_live_grade_rgb24, _proxy_geometry
from .source_viewer import SAFE_INPUT_FORMATS
from .timing import sample_boundary

STAGE = 'gl_layers_h264_pcm_proxy'
_LIMIT = 128 * 1024**2
_FILE = ['-protocol_whitelist', 'file,pipe', '-format_whitelist', SAFE_INPUT_FORMATS]


def window_layers(project, start, end):
    """A partial picture, a gap or any unsupported edit keeps the CPU route."""
    if not 0 <= start < end <= project.duration_frames or not 1 <= project.fps <= 60:
        return ()
    # This proxy verifies sources only inside the picture window. A handle
    # may come from a clip wholly outside it. Let the CPU range engine own it.
    if project.audio_crossfades:
        from .audio_crossfade import has_overlap
        if has_overlap(project):
            return ()
    layers = eligible_layers(project, start)
    if not layers or any(c.end < end for c in layers):
        return ()
    if (any(start < c.start < end and project.is_video_track(c.track) for c in project.clips)
            or any(c.start < end and c.end > start for c in project.captions)
            or any(c.enabled and c.start < end and c.end > start
                   for c in (*project.overlays, *project.effect_clips))
            or any(c.time_map is not None or c.grade.lut_path
                   for c in project.clips if c.start < end and c.end > start)):
        return ()
    return layers


def _identities(project, start, end):
    used = {c.media_id for c in project.clips if c.start < end and c.end > start}
    return tuple((m.id, _source_identity(m.path)) for m in project.media if m.id in used)


def verify(snapshot, project, cancel):
    record = snapshot.identity
    guard = _guard(cancel, 10)
    try:
        from . import render_work
        render_work.check(snapshot._directory, contents=True)
        if cancel.is_set() or project_signature(project) != record.project_signature:
            return False
        clips = validate_range(project, record.start_frame, record.end_frame)
        verify_generated_sources(replace(project, clips=list(clips)), guard)
        return (_identities(project, record.start_frame, record.end_frame) == record.dependencies
                and _source_identity(snapshot.path) == record.output_identity and not guard.is_set())
    except (OSError, ValueError, RuntimeError):
        return False


def _metadata(path, guard, *, decode=False):
    args = [ffprobe_binary(), '-v', 'error', *_FILE, *(['-count_frames'] if decode else []), '-show_entries',
            'stream=codec_type,codec_name,width,height,pix_fmt,color_range,color_space,color_transfer,'
            'color_primaries,start_time,avg_frame_rate,r_frame_rate,time_base,duration_ts,nb_frames,'
            'nb_read_frames,channels,sample_rate', '-of','json',str(path)]
    p = subprocess.run_cancellable(args, timeout=10, capture_output=True, check=True,
                                   check_cancel=guard.check)
    if p.stderr:
        raise ValueError('Playback stream contains decode errors')
    streams = json.loads(p.stdout)['streams']
    videos = [s for s in streams if s['codec_type']=='video']
    audios = [s for s in streams if s['codec_type']=='audio']
    if len(videos) > 1 or len(audios) > 1:
        raise ValueError('Ambiguous playback streams')
    return videos[0] if videos else None, audios[0] if audios else None


def _checked_media(project, gpu, dependencies, guard):
    media = {m.id:m for m in project.media}
    for key, identity in dependencies:
        guard.check()
        if identity not in gpu.media_proofs:
            if len(gpu.media_proofs) >= 32:
                gpu.media_proofs.clear()
            gpu.media_proofs[identity] = _metadata(identity[0], guard)
        video, audio = gpu.media_proofs[identity]
        m = media[key]
        if bool(video) != m.has_video or bool(audio) != m.has_audio:
            raise ValueError('Stream layout changed')
        if video and (float(video['start_time']) != 0
                      or Fraction(video['avg_frame_rate']) != project.fps
                      or Fraction(video['r_frame_rate']) != project.fps
                      or video['pix_fmt'] != 'yuv420p'
                      or any(video.get(field) != 'bt709' for field in
                             ('color_primaries', 'color_transfer', 'color_space'))
                      or video.get('color_range') != 'tv'):
            raise ValueError('Requires matched Rec.709 CFR inputs')
        if video and audio and abs(float(audio['start_time'])-float(video['start_time'])-m.audio_offset) > 1e-5:
            raise ValueError('Audio offset changed')
    return media


def video_command(project, layers, media, start, end, *, geometry=None, color_filters=None):
    w, h, spatial = geometry or _proxy_geometry(project, *((360,640) if project.height>project.width else (640,360)))
    rate = str(project.fps)
    base = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-filter_complex_threads', '1']
    read = list(base)
    filters = []
    for idx, c in enumerate(layers):
        source_frame = c.source_in + start - c.start
        # Seek into the half-open interval preceding the first requested
        # frame. No fps filter, padding or duplication may hide a short read.
        seek = max(0, (source_frame-Fraction(1,2))/project.fps)
        read.extend([*_FILE, '-threads', '2', '-ss', _n(seek), '-i', media[c.media_id].path])
        # Average rate alone does not prove CFR. Drop any frame whose actual
        # display timestamp is off the expected grid. "shortest" plus the
        # exact pipe length check then rejects the entire window.
        first = _n(source_frame / project.fps - seek)
        fit = spatial if color_filters is None else color_filters[c.media_id]
        filters.append(f'[{idx}:V:0]trim=end_frame={end-start},'
                       f"select='lte(abs(t-({first})-n*{project.fps_den}/{project.fps_num}),0.0001)',"
                       f'settb=expr={project.fps_den}/{project.fps_num},'
                       f'setpts=N,{fit},format=rgba[p{idx}]')
    if len(layers) == 1:
        filters.append('[p0]null[stack]')
    else:
        filters.append(''.join(f'[p{i}]' for i in range(len(layers)))+
                       f'vstack=inputs={len(layers)}:shortest=1[stack]')
    read.extend(['-filter_complex',';'.join(filters), '-map','[stack]','-an',
                 '-fps_mode','passthrough','-threads:v','1','-pix_fmt','rgba','-f','rawvideo','pipe:1'])
    return read, w, h


def _pcm_window_graph(project, mix, start, end):
    """Convert a bounded float mix to the exact window of playback PCM.

    The full mixer follows its anullsrc's 1024-sample packets. FFmpeg can
    round vector and scalar tails differently when a range begins or ends
    inside a packet. Restore that grid at the converter only. No additional
    media is read and neither edge can enter the returned sample interval.
    """
    first = sample_boundary(start, project.fps)
    stop = sample_boundary(end, project.fps)
    total = sample_boundary(project.duration_frames, project.fps)
    if not 0 <= first < stop <= total or mix.end_sample != stop - first:
        raise ValueError('Invalid playback audio interval')
    if project.audio_strips:
        # Stateful bus filters own their own framing and pre-roll.
        return mix.graph + ';[aout]anull[pcm]'
    block = 1024
    lead = first % block
    tail = min(-stop % block, total - stop)
    filters = ['aformat=sample_fmts=fltp']
    if lead:
        filters.append(f'adelay={lead}S:all=1')
    if tail:
        filters.append(f'apad=pad_len={tail}')
    filters.append(f'asetnsamples=n={block}:p=0')
    if tail:
        # Do not let converter context hide a short mix. A final short
        # packet is legal only at the real end of the project.
        final = (stop + tail) % block or block
        filters.append(f"aselect='gte(samples_n,{final})'")
    # amix also ends a packet at each audible input's EOF, even if that
    # falls inside the first or last converter block. This calculation is
    # metadata-only, including for neighbours outside the verified range.
    origin, limit = first - lead, stop + tail
    media = {item.id: item for item in project.media}
    edges = set()
    for clip in project.clips:
        edge = sample_boundary(clip.end, project.fps)
        if origin < edge < limit and edge % block:
            item = media[clip.media_id]
            if (clip_emits_source_audio(clip, item)
                    and not compile_audio_timing(clip, project.fps, item.audio_offset).silent):
                edges.add(edge - origin)
    if edges:
        labels = ''.join(f'[packet{i}]' for i in range(len(edges) + 1))
        cuts = '|'.join(map(str, sorted(edges)))
        filters += [f'asegment=samples={cuts}{labels};{labels}concat=n={len(edges)+1}:a=1:v=0']
    filters += ['aformat=sample_fmts=s16',
                f'atrim=start_sample={lead}:end_sample={lead + mix.end_sample}',
                'asettb=1/48000', 'asetpts=N/SR/TB']
    return mix.graph + ';[aout]' + ','.join(filters) + '[pcm]'


def _commands(project, layers, media, start, end, path, mix):
    read, w, h = video_command(project, layers, media, start, end)
    base = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-filter_complex_threads', '1']
    rate = str(project.fps)
    script = path.with_suffix('.ffgraph')
    n = mix.inputs.count('-i')
    graph = _pcm_window_graph(project, mix, start, end)
    script.write_text(graph + f';[{n}:v:0]scale=out_color_matrix=bt709:in_range=full:out_range=tv,'
                      'format=yuv420p[v]', encoding='utf-8')
    write = [*base, '-n', *mix.inputs, '-f','rawvideo','-pix_fmt','rgba','-video_size',f'{w}x{h}',
             '-framerate',rate,'-i','pipe:0','-/filter_complex',str(script),
             '-map','[v]','-map','[pcm]','-c:v','libx264','-threads:v','2','-preset','ultrafast',
             '-crf','16','-fps_mode','passthrough','-video_track_timescale',str(project.fps_num),
             '-movie_timescale',str(math.lcm(project.fps_num, 48000)),
             '-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
             '-c:a','pcm_s16le','-ar','48000','-ac','2',str(path)]
    return read, write, w, h


def _pump(gpu, project, layers, media, start, end, mix, path, guard, private=None):
    read, write, w, h = _commands(project, layers, media, start, end, path, mix)
    children = []
    finished = threading.Event()
    def stop():
        for process in children:
            if process.poll() is None:
                subprocess.terminate_process_tree(process)
    def watch():
        while not finished.wait(.03):
            try:
                too_large = path.exists() and path.stat().st_size > _LIMIT
            except OSError:
                too_large = True
            if guard.is_set() or too_large:
                stop()
                return
    watcher = None
    try:
        reader = subprocess.Popen(read, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        children.append(reader)
        options = {}
        if private is not None:
            write = private.command(write)
            options['pass_fds'] = (private.fd,)
        writer = subprocess.Popen(write, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, **options)
        children.append(writer)
        watcher = threading.Thread(target=watch,daemon=True)
        watcher.start()
        length = len(layers)*h*w*4
        for frame in range(start, end):
            guard.check()
            raw = reader.stdout.read(length)
            guard.check()
            if len(raw) != length:
                raise ValueError('Incomplete layer decode')
            pictures = np.frombuffer(raw,np.uint8).reshape(len(layers),h,w,4)
            batch = []
            for c, pixels in zip(layers,pictures):
                if _is_grade_active(c.grade):
                    import cv2
                    rgb = cv2.cvtColor(pixels,cv2.COLOR_RGBA2RGB)
                    graded = _apply_live_grade_rgb24(rgb.tobytes(),w,h,c.grade)
                    pixels = cv2.cvtColor(np.frombuffer(graded,np.uint8).reshape(h,w,3),cv2.COLOR_RGB2RGBA)
                batch.append((pixels,*_layer_parameters(c,frame,w/project.width,h/project.height)))
            try:
                image = gpu.device.render(batch)
            except Exception:
                gpu.disabled = True
                raise
            guard.check()
            writer.stdin.write(memoryview(image).cast('B'))
        writer.stdin.close()
        if reader.stdout.read(1) or reader.wait() or writer.wait():
            raise ValueError('Unclean playback proxy')
        guard.check()
    finally:
        finished.set()
        if watcher is not None:
            watcher.join()
        stop()
        for child in children:
            child.wait()
            for stream in (child.stdin, child.stdout):
                if stream and not stream.closed:
                    try:
                        stream.close()
                    except BrokenPipeError:
                        pass
    return w,h


def capture(gpu, project, start, end, cancel):
    """Return a verified proxy, or None to retain the normal range renderer."""
    guard = _guard(cancel, 45)
    folder = None
    try:
        guard.check()
        layers = window_layers(project,start,end)
        if not layers or not gpu.ensure_device():
            return None
        project.validate()
        clips = validate_range(project,start,end)
        signature = project_signature(project)
        before = _identities(project,start,end)
        media = _checked_media(project,gpu,before,guard)
        verify_generated_sources(replace(project,clips=list(clips)),guard)
        mix = compile_range_audio_mix(project,media,start,end)
        from . import render_work
        folder = render_work.temporary('cutcat-gl-play-', {'proxy.mov', 'proxy.ffgraph'}.__contains__)
        path = Path(folder.name)/'proxy.mov'
        if render_work.current() is None:
            size = _pump(gpu,project,layers,media,start,end,mix,path,guard)
        else:
            with render_work.PrivateVideo(folder, path) as private:
                size = _pump(gpu,project,layers,media,start,end,mix,path,guard,private)
                private.finish()
        v,a = _metadata(path,guard,decode=True)
        samples = sample_boundary(end,project.fps)-sample_boundary(start,project.fps)
        if (path.stat().st_size > _LIMIT or not v or not a
                or v['codec_name']!='h264' or a['codec_name']!='pcm_s16le'
                or (v['width'],v['height']) != size or int(v['nb_frames']) != end-start
                or int(v['nb_read_frames']) != end-start
                or Fraction(v['avg_frame_rate']) != project.fps or float(v['start_time']) != 0
                or float(a['start_time']) != 0 or a['channels'] != 2 or a['sample_rate'] != '48000'
                or int(a['duration_ts'])*Fraction(a['time_base']) != Fraction(samples,48000)
                or int(v['duration_ts'])*Fraction(v['time_base']) != (end-start)/project.fps
                or _identities(project,start,end) != before or project_signature(project) != signature):
            return None
        guard.check()
        render_work.check(folder, contents=True)
        record = RangePreviewIdentity(signature,start,end,before,_source_identity(path))
        work = RangePreviewWork(tuple(c.id for c in clips),len(layers)*(end-start),
                                0,end-start,samples,path.stat().st_size)
        result = RangePreviewSnapshot(path,record,work,folder,stage=STAGE)
        folder = None
        gpu.playback_frames += end-start
        return result
    except Exception:
        if cancel.is_set():
            guard.check()
        return None
    finally:
        if folder is not None:
            folder.cleanup()
