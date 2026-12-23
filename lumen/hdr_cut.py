"""HDR hard cuts, with optional color-managed Rec.2100 output trims."""
from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile
import time

from . import hdr_static, media_process
from .color_picker_source import _source_identity
from .media import ffmpeg_binary, ffprobe_binary, _stream_rotation_degrees
from .model import Grade
from .render import ExportCancellation, RenderError, _cancel_check
from .timing import sample_boundary
from .video_transition_sources import CONTAINERS, _decoded_count, _probe

_UNSUPPORTED = 'HDR hard cuts need a single continuous video track without effects, grades, titles, transitions, speed changes or audio edits.'
_FORMAT = 'Use matching progressive BT.2020 limited-range HLG or PQ 4:2:0 sources at the original size and project frame rate.'
_AUDIO = 'Use sources with matching 48 kHz stereo audio aligned to video, or all silent sources.'
_VERIFY = 'HDR output verification failed. No file was saved.'
_COLLISION = 'Output already exists. Choose a new filename; overwriting is disabled.'
_TRANSFERS = {'arib-std-b67': 18, 'smpte2084': 16}
_TAGS = ('color_range', 'color_space', 'color_primaries', 'color_transfer')
_VIDEO_HASH = ['-c:v', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-threads:v', '1',
               '-fps_mode', 'passthrough', '-an', '-f', 'hash', '-hash', 'sha256']
_AUDIO_HASH = ['-vn', '-c:a', 'pcm_s16le', '-f', 'hash', '-hash', 'sha256']


def _timeline(project, *, allow_captions=False):
    project.validate()
    clips = sorted(project.clips, key=lambda c: c.start)
    if project.captions and not allow_captions:
        raise RenderError('For subtitles on a single continuous HDR track, choose Export HDR with OCIO exposure and saturation and set subtitle white.')
    if (not clips or len({c.track for c in clips}) != 1 or not project.is_video_track(clips[0].track)
            or project.video_transitions or project.overlays or project.effect_clips
            or project.master_gain_db or project.solo_track_id is not None or project.muted_tracks
            or project.audio_strips):
        raise RenderError(_UNSUPPORTED)
    media = {m.id: m for m in project.media}
    cursor = 0
    for c in clips:
        if (c.start != cursor or c.time_map is not None or c.grade != Grade(enabled=c.grade.enabled)
                or c.motion_keyframes or not c.transform.is_identity() or not c.composite.is_legacy()
                or c.mask.is_active() or c.spatial_key.is_active() or c.beauty.is_active()
                or c.restoration.enabled or c.stabilization.enabled or c.frame_interpolation != 'none'
                or any(e.enabled and e.amount for e in c.effects)
                or c.muted or not c.source_audio_enabled or c.gain_db or c.fade_in or c.fade_out
                or c.audio_preset or c.audio_gain_keyframes or media[c.media_id].compound_id
                or media[c.media_id].input_encoding != 'rec709'):
            raise RenderError(_UNSUPPORTED)
        cursor = c.end
    if project.captions:
        from .hdr_captions import check_captions
        check_captions(project, cursor)
    return clips, media


def _run(args, check):
    result = media_process.run_cancellable(args, check_cancel=check, timeout=3600, capture_output=True)
    if result.returncode:
        raise RenderError('Cannot process the HDR cut. Check the source files, free space and 10-bit libx265 support.')
    return result.stdout


def _metadata(path, check):
    raw = _run([ffprobe_binary(), '-v', 'error', '-protocol_whitelist', 'file',
                '-format_whitelist', CONTAINERS, '-show_entries',
                'stream=codec_type,codec_name,codec_tag_string,profile,width,height,pix_fmt,color_range,color_space,'
                'color_primaries,color_transfer,avg_frame_rate,sample_aspect_ratio,field_order,'
                'start_time,sample_rate,channels,nb_frames,time_base,duration_ts:stream_side_data=rotation,' +
                hdr_static.FIELDS,
                '-of', 'json', str(path)], check)
    streams = json.loads(raw)['streams']
    videos = [v for v in streams if v['codec_type'] == 'video']
    audio = [v for v in streams if v['codec_type'] == 'audio']
    if len(videos) != 1 or len(audio) > 1:
        raise RenderError(_FORMAT)
    return videos[0], (audio[0] if audio else None)


def _reject_auxiliary(data, *, original_cut=False):
    if str(data.get('codec_tag_string', '')).lower() in ('dvhe', 'dvh1', 'dvav', 'dva1', 'dav1'):
        raise RenderError(hdr_static.DYNAMIC)
    static = hdr_static.read_metadata(data)
    if static is not None and not original_cut:
        raise RenderError(hdr_static.RESTRICTED)
    return static


def _inspect(path, project, check, cancel, *, original_cut=False, output_metadata=None):
    v, a = _metadata(path, check)
    declared = _reject_auxiliary(v, original_cut=original_cut)
    if output_metadata is not None and declared != output_metadata:
        raise RenderError(hdr_static.UNVERIFIED)
    transfer = v.get('color_transfer')
    tags = ('tv', 'bt2020nc', 'bt2020', transfer)
    angle = _stream_rotation_degrees(v) % 360
    size = v['width'], v['height']
    display = size[::-1] if angle in (90,270) else size
    if (tuple(v.get(k) for k in _TAGS) != tags or transfer not in _TRANSFERS
            or v.get('pix_fmt') not in ('yuv420p', 'yuv420p10le')
            or v.get('field_order') not in ('progressive', 'unknown', None)
            or v.get('sample_aspect_ratio') not in (None, '1:1')
            or angle % 90 or display != (project.width, project.height)
            or any(n % 2 for n in size) or Fraction(v['avg_frame_rate']) != project.fps):
        raise RenderError(_FORMAT)
    if a and (a.get('sample_rate') != '48000' or a.get('channels') != 2
              or a['codec_name'] not in ('pcm_s16be','pcm_s16le','aac')
              or abs(float(v.get('start_time', 0)) - float(a.get('start_time', 0))) > 1/48000):
        raise RenderError(_AUDIO)
    # Actual frame timestamps, not container duration, prove every trim and
    # check that the declared colour space does not switch mid-source.
    deadline = time.monotonic() + 3600
    data = _probe(path, deadline, cancel, entries=(
        'frame=best_effort_timestamp,pix_fmt,color_space,color_range,color_primaries,'
        'color_transfer,width,height,interlaced_frame:frame_side_data=' + hdr_static.FIELDS + ':stream=time_base'))
    count = _decoded_count(data, project.fps, deadline, cancel)
    static = declared
    for index, frame in enumerate(data['frames']):
        check()
        frame_metadata = _reject_auxiliary(frame, original_cut=original_cut)
        if index == 0 and declared is None:
            static = frame_metadata
        if frame_metadata != static:
            raise RenderError(hdr_static.INVALID)
        if (tuple(frame.get(k) for k in _TAGS) != tags or frame.get('interlaced_frame')
                or frame['pix_fmt'] != v['pix_fmt'] or (frame['width'],frame['height']) != size):
            raise RenderError(_FORMAT)
    if static is not None:
        if (not original_cut or angle or v['codec_name'] != 'hevc' or v.get('profile') != 'Main 10'
                or v['pix_fmt'] != 'yuv420p10le'):
            raise RenderError(hdr_static.RESTRICTED)
        hdr_static.read_metadata(v, strict=True)
        del data  # Release the container report before a second decode of the elementary stream.
        hdr_static.verify_elementary(path, static, count, project, transfer, check)
    return (transfer, v['pix_fmt'], size, angle, static, a['codec_name'] if a else None), count


def _encode(project, clips, paths, transfer, audio, staged, check, grade=None, *,
            cancel=None, progress=None, static=None):
    # Some FFmpeg versions open the MOV muxer from the first audio packet,
    # before the video decoder has supplied static metadata. Finish the
    # lossless picture first, then stream-copy that verified sample entry.
    picture = None
    if static is not None and audio:
        picture = staged.parent / 'picture.mov'
        expected = _encode(project, clips, paths, transfer, False, picture, check, static=static)
        hdr_static.verify_mov(picture, static)
        check()
    args = [ffmpeg_binary(), '-v', 'error', '-xerror', '-nostdin', '-n', '-filter_complex_threads', '1']
    header = list(args)
    graph = []
    audio_graph = []
    for i, (clip, path) in enumerate(zip(clips, paths)):
        args.extend(['-threads', '1', '-protocol_whitelist', 'file', '-format_whitelist', CONTAINERS, '-i', str(path)])
        if picture is None:
            graph.append(f'[{i}:V:0]trim=start_frame={clip.source_in}:end_frame={clip.source_in + clip.duration},'
                         f'setpts=PTS-STARTPTS,format=yuv420p10le[v{i}]')
        if audio:
            start = sample_boundary(clip.source_in, project.fps)
            samples = sample_boundary(clip.end, project.fps) - sample_boundary(clip.start, project.fps)
            sound = audio_graph if project.captions else graph
            sound.append(f'[{i}:a:0]atrim=start_sample={start}:end_sample={start+samples},'
                         f'asetpts=N/SR/TB,aformat=sample_fmts=s16[a{i}]')
    transform = ''
    if grade is not None:
        from .hdr_grade import output_filter
        transform = output_filter(grade, transfer, staged.parent, check)
    n = len(clips)
    clock = f'settb=expr={project.fps_den}/{project.fps_num},setpts=N,'
    timeline = ''.join(f'[v{i}]' for i in range(n)) + f'concat=n={n}:v=1:a=0,' + clock + transform
    if picture is not None:
        args.extend(['-threads', '1', '-protocol_whitelist', 'file', '-format_whitelist', CONTAINERS,
                     '-i', str(picture)])
    elif project.captions:
        # Split the graph only for captioned exports. Pipe original 10-bit
        # picture codes through the linear-light compositor and back into
        # the same lossless encoder, PCM edit and independent hash checks.
        from .hdr_captions import encode_with_captions
        graph.append(timeline.rstrip(',') + '[picture]')
        source_script = staged.parent / 'picture.ffgraph'
        source_script.write_text(';'.join(graph), encoding='utf8')
        decode = args + ['-/filter_complex', str(source_script), '-map', '[picture]',
                         '-an', '-c:v', 'rawvideo', '-threads:v', '1', '-pix_fmt', 'yuv420p10le',
                         '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
        if not audio:
            args = header
        args += ['-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le',
                 '-s', f'{project.width}x{project.height}', '-framerate', str(project.fps),
                 '-color_range', 'tv', '-colorspace', 'bt2020nc', '-color_primaries', 'bt2020',
                 '-color_trc', transfer, '-i', 'pipe:0']
        graph = [f'[{n if audio else 0}:v:0]' + clock + 'split[out][checkv]']
    else:
        graph.append(timeline + 'split[out][checkv]')
    graph.extend(audio_graph)
    if audio:
        graph.append(''.join(f'[a{i}]' for i in range(n)) +
                     f'concat=n={n}:v=0:a=1,asetpts=N/SR/TB,asplit[sound][checka]')
    script = staged.parent/'cut.ffgraph'
    script.write_text(';'.join(graph), encoding='utf-8')
    if picture is not None:
        args += ['-/filter_complex', str(script), '-map', f'{n}:V:0', '-map', '[sound]',
                 '-map_metadata', '-1', '-map_chapters', '-1', '-c:v', 'copy', '-tag:v', 'hvc1',
                 '-video_track_timescale', str(project.fps_num), '-c:a', 'pcm_s16le',
                 '-movflags', '+write_colr', str(staged), '-map', '[checka]',
                 *_AUDIO_HASH, str(staged.parent/'sound.sha256')]
        if os.name == 'nt' and len(media_process.list2cmdline(args)) > 31000:
            raise RenderError('Too many source paths for a single HDR export. Export a shorter timeline.')
        _run(args, check)
        return expected
    args += ['-/filter_complex', str(script), '-map', '[out]']
    if audio:
        args += ['-map', '[sound]', '-c:a', 'pcm_s16le']
    args += ['-map_metadata', '-1', '-map_chapters', '-1', '-c:v', 'libx265', '-preset', 'ultrafast',
             '-x265-params', 'lossless=1:log-level=error:pools=2:frame-threads=1:bframes=0:'
             f'colorprim=9:transfer={_TRANSFERS[transfer]}:colormatrix=9' +
             (static.x265() if static is not None else ''),
             '-tag:v', 'hvc1', '-pix_fmt', 'yuv420p10le', '-r', str(project.fps),
             '-fps_mode', 'cfr', '-video_track_timescale', str(project.fps_num),
             '-color_range','tv','-colorspace','bt2020nc','-color_primaries','bt2020',
             '-color_trc', transfer, '-movflags', '+write_colr', str(staged),
             '-map', '[checkv]', *_VIDEO_HASH, 'pipe:1']
    if audio:
        args += ['-map', '[checka]', *_AUDIO_HASH, str(staged.parent/'sound.sha256')]
    if os.name == 'nt' and (len(media_process.list2cmdline(args)) > 31000 or
                            (project.captions and len(media_process.list2cmdline(decode)) > 31000)):
        raise RenderError('Too many source paths for a single HDR export. Export a shorter timeline.')
    if project.captions:
        return encode_with_captions(project, transfer, grade.caption_white_nits, decode, args,
                                    cancel, check, progress)
    return _run(args, check)


def _verify(project, staged, expected, transfer, audio, check):
    v, a = _metadata(staged, check)
    if (v['codec_name'] != 'hevc' or v['pix_fmt'] != 'yuv420p10le'
            or (v['width'],v['height']) != (project.width,project.height)
            or tuple(v.get(k) for k in _TAGS) != ('tv','bt2020nc','bt2020',transfer)
            or Fraction(v['avg_frame_rate']) != project.fps or int(v['nb_frames']) != project.duration_frames
            or Fraction(v['time_base'])*int(v['duration_ts']) != project.duration_frames/project.fps
            or _stream_rotation_degrees(v) or float(v.get('start_time',0)) != 0
            or bool(a) != bool(audio)):
        raise RenderError(_VERIFY)
    args = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-xerror', '-protocol_whitelist', 'file',
            '-i', str(staged), '-map', '0:V:0', *_VIDEO_HASH, 'pipe:1']
    if audio:
        if (a['codec_name'] != 'pcm_s16le' or int(a['sample_rate']) != 48000 or a['channels'] != 2
                or float(a.get('start_time',0)) != 0
                or int(a['duration_ts'])*Fraction(a['time_base'])*48000 != sample_boundary(project.duration_frames,project.fps)):
            raise RenderError(_VERIFY)
        args += ['-map','0:a:0', *_AUDIO_HASH, str(staged.parent/'decoded.sha256')]
    if not expected.startswith(b'SHA256=') or _run(args, check) != expected:
        raise RenderError(_VERIFY)
    if audio and (staged.parent/'sound.sha256').read_bytes() != (staged.parent/'decoded.sha256').read_bytes():
        raise RenderError(_VERIFY)


def export_hdr_cut(project, destination, *, cancel=None, progress=None, grade=None):
    """Validate each source, encode lossless Main10, then verify decoded YUV and PCM."""
    check = _cancel_check(cancel)
    progress = progress or (lambda _: None)
    check()
    clips, media = _timeline(project, allow_captions=getattr(grade, 'caption_white_nits', None) is not None)
    target = Path(destination).expanduser()
    if target.suffix.lower() != '.mov':
        raise RenderError('Choose a .mov filename for HDR delivery.')
    output = target.parent.resolve(strict=True) / target.name
    if os.path.lexists(output):
        raise RenderError(_COLLISION)
    proofs = {}
    paths = []
    profile = None
    for i, clip in enumerate(clips):
        check()
        item = media[clip.media_id]
        path = Path(item.path).expanduser().resolve(strict=True)
        if path not in proofs:
            identity = _source_identity(path)
            fmt, count = _inspect(path, project, check, cancel,
                                  original_cut=grade is None and not project.captions)
            proofs[path] = identity, fmt, count
        _, fmt, count = proofs[path]
        if profile and fmt != profile:
            if fmt[-2] != profile[-2]:
                raise RenderError(hdr_static.INVALID)
            raise RenderError(_FORMAT)
        if bool(fmt[-1]) != item.has_audio or item.audio_offset:
            raise RenderError(_AUDIO)
        if clip.source_in + clip.duration > count:
            raise RenderError('A cut extends beyond the decoded HDR video.')
        profile = fmt
        paths.append(path)
        progress(.30 * (i+1) / len(clips))
    transfer, _, _, _, static, audio = profile
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.cutcat-hdr-') as directory:
        staged = Path(directory)/'master.mov'
        expected = _encode(project, clips, paths, transfer, audio, staged, check, grade,
                           cancel=cancel, progress=progress, static=static)
        progress(.78)
        _verify(project, staged, expected, transfer, audio, check)
        if static is not None:
            check()
            hdr_static.verify_mov(staged, static)
            verified, count = _inspect(staged, project, check, cancel,
                                       original_cut=True, output_metadata=static)
            if count != project.duration_frames or verified[-2] != static:
                raise RenderError(hdr_static.UNVERIFIED)
        if any(_source_identity(path) != identity for path, (identity, _, _) in proofs.items()):
            raise RenderError('An HDR source changed during export. Try again.')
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
