"""Video-only two-source transition bridge; never extends live clips or audio.

Both immutable source windows are graded independently, then effected and
transformed before full-chroma Rec.709 encoded-domain RGB16 mixing. The exact
integer project clock is essential: independently trimmed millisecond clocks
can cause framesync to silently repeat a neighboring frame.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from . import media_process as subprocess
import tempfile
import time

TRANSITION_ALGORITHM = 'decoded-cfr-two-source-rgb16-retime-v2'


def validate_transition_sources(project, timeout=30, cancel=None):
    from .video_transition_sources import validate_transition_sources as validate
    return validate(project, timeout=timeout, cancel=cancel)


def _run(command, timeout, cancel):
    from .render import RenderError, RenderCancelled
    process = None
    started = time.monotonic()
    with tempfile.TemporaryFile() as log:
        try:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=log)
            while process.poll() is None:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled('Render cancelled.')
                if time.monotonic() - started > timeout:
                    raise RenderError('Video transition rendering timed out.')
                if log.tell() > 8 * 1024**2:
                    raise RenderError('Video transition diagnostics exceeded the safe limit.')
                time.sleep(.025)
            if cancel is not None and cancel.is_set():
                raise RenderCancelled('Render cancelled.')
            log.seek(0)
            detail = log.read(8192).decode(errors='replace').strip()
            if process.returncode or detail:
                raise RenderError('Video transition rendering failed: ' + detail)
        except OSError as exc:
            raise RenderError('Cannot run the video transition renderer.') from exc
        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()


def picture_filters(clip, project, high_bit, *, pad_prefix=''):
    from .clip_transform import transform_filters
    # Effects retain their explicit profile precision boundary. There is never
    # YUV/chroma subsampling between the two sources and the dissolve operation.
    filters = ['format=gbrp16le']
    if high_bit:
        from .highbit_effects import highbit_effect_filters
        filters += highbit_effect_filters(clip.effects)
    elif any(e.enabled and e.amount > 0 for e in clip.effects):
        from .overlay_render import effect_filters
        filters += ['format=gbrp']
        for item in effect_filters([e for e in clip.effects if e.enabled and e.amount > 0],
                                   pad_prefix=pad_prefix):
            filters += ['format=rgb24', item, 'format=gbrp'] if item.startswith('vignette=') else [item]
    filters += transform_filters(clip.transform, project.width, project.height)
    return filters + ['format=gbrp16le']


def blend_filter(duration, kind='cross_dissolve'):
    if type(duration) is not int or duration < 2:
        raise ValueError('Video transition duration must be at least two frames.')
    d = duration - 1
    if kind == 'cross_dissolve':
        expr = f'A*(1-(N-1)/{d})+B*((N-1)/{d})'
    elif kind == 'dip_to_black':
        expr = f'if(lte((N-1)/{d},0.5),A*(1-2*(N-1)/{d}),B*(2*(N-1)/{d}-1))'
    elif kind == 'dip_to_white':
        expr = f'if(lte((N-1)/{d},0.5),A+(65535-A)*(2*(N-1)/{d}),65535-(65535-B)*(2*(N-1)/{d}-1))'
    elif kind == 'flash_cut':
        t = f'((N-1)/{d})'
        f_in = f'(2*{t})*(2*{t})*(2*{t})'
        f_out = f'(2*(1-{t}))*(2*(1-{t}))*(2*(1-{t}))'
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte({t},0.5),A+(65535-A)*{f_in},B+(65535-B)*{f_out})))'
    elif kind == 'glitch_cut':
        t = f'((N-1)/{d})'
        c0 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(mod(floor(Y/max(2,H/18))+N*5,7),4),B,if(lte({t},0.5),A,B))))'
        c1 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(mod(floor(Y/max(2,H/18))+N*3+2,7),3),B,if(lte({t},0.5),A,B))))'
        c2 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(mod(floor(Y/max(2,H/18))+N*7+4,7),4),A,if(lte({t},0.5),A,B))))'
        return f"blend=c0_expr='{c0}':c1_expr='{c1}':c2_expr='{c2}':shortest=1:repeatlast=0"
    elif kind == 'wipe_left':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(X/W,1-(N-1)/{d}),B,A)))'
    elif kind == 'wipe_right':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(X/W,(N-1)/{d}),B,A)))'
    elif kind == 'wipe_up':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(Y/H,1-(N-1)/{d}),B,A)))'
    elif kind == 'wipe_down':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(Y/H,(N-1)/{d}),B,A)))'
    elif kind == 'iris_open':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(hypot((X-W/2)/(W/2),(Y-H/2)/(H/2)),1.42*(N-1)/{d}),B,A)))'
    elif kind == 'iris_close':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(hypot((X-W/2)/(W/2),(Y-H/2)/(H/2)),1.42*(1-(N-1)/{d})),B,A)))'
    elif kind == 'barn_door_open':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(abs(X-W/2)/(W/2),(N-1)/{d}),B,A)))'
    elif kind == 'curtain_open':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte(abs(X-W/2)/(W/2),1-(N-1)/{d}),B,A)))'
    elif kind == 'diamond_wipe':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(abs(X-W/2)/(W/2)+abs(Y-H/2)/(H/2),2*(N-1)/{d}),B,A)))'
    elif kind == 'clock_wipe':
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(mod(atan2(Y-H/2,X-W/2)+1.570796+6.283185,6.283185)/6.283185,(N-1)/{d}),B,A)))'
    elif kind == 'luma_fade':
        t = f'((N-1)/{d})'
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte(A/65535,{t}),B,A*(1-{t})+B*{t})))'
    elif kind == 'light_leak_warm':
        t = f'((N-1)/{d})'
        env = f'(4*{t}*(1-{t}))'
        base = f'(A*(1-{t})+B*{t})'
        c0 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+46000*{env}*(0.5+0.5*sin(X/max(1,W)*3.14159)))))'
        c1 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+26000*{env}*(0.4+0.6*sin(Y/max(1,H)*3.14159)))))'
        c2 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+9000*{env})))'
        return f"blend=c0_expr='{c0}':c1_expr='{c1}':c2_expr='{c2}':shortest=1:repeatlast=0"
    elif kind == 'light_leak_cool':
        t = f'((N-1)/{d})'
        env = f'(4*{t}*(1-{t}))'
        base = f'(A*(1-{t})+B*{t})'
        c0 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+10000*{env})))'
        c1 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+30000*{env}*(0.5+0.5*cos(X/max(1,W)*3.14159)))))'
        c2 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,{base}+48000*{env}*(0.5+0.5*sin(Y/max(1,H)*3.14159)))))'
        return f"blend=c0_expr='{c0}':c1_expr='{c1}':c2_expr='{c2}':shortest=1:repeatlast=0"
    elif kind == 'film_burn':
        t = f'((N-1)/{d})'
        env = f'(4*{t}*(1-{t}))'
        c0 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,(A*(1-{t})+B*{t})+58000*{env}*{env})))'
        c1 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,(A*(1-{t})+B*{t})+34000*{env}*{env})))'
        c2 = f'if(eq(N,1),A,if(eq(N,{duration}),B,min(65535,(A*(1-{t})+B*{t})+8000*{env}*{env})))'
        return f"blend=c0_expr='{c0}':c1_expr='{c1}':c2_expr='{c2}':shortest=1:repeatlast=0"
    elif kind in ('rgb_split_cut', 'chromatic_zoom'):
        t = f'((N-1)/{d})'
        c0 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte({t},0.38),A,B)))'
        c1 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte({t},0.50),A,B)))'
        c2 = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(lte({t},0.62),A,B)))'
        return f"blend=c0_expr='{c0}':c1_expr='{c1}':c2_expr='{c2}':shortest=1:repeatlast=0"
    elif kind == 'page_curl':
        t = f'((N-1)/{d})'
        diag = '((X/W+Y/H)*0.5)'
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if(gte({diag},1-{t}),B,if(gte({diag},1-{t}-0.05),A*0.65+22000,A))))'
    elif kind in ('flip_horizontal', 'flip_vertical', 'spin_cw', 'spin_ccw', 'radial_blur', 'pixelate_cut', 'morph_smooth'):
        t = f'((N-1)/{d})'
        smooth = f'({t}*{t}*(3-2*{t}))'
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,A*(1-{smooth})+B*{smooth}))'
    else:
        raise ValueError('Unsupported video transition kind')
    return f"blend=all_expr='{expr}':shortest=1:repeatlast=0"


def transition_filter_graph(duration, width, height, kind='cross_dissolve',
                            left_label='side0', right_label='side1', out_label='out'):
    """Build pure-gbrp16le filtergraph stages joining two equal-duration clips.

    Frame 0 is guaranteed to match left_label exactly and frame (duration-1)
    to match right_label exactly, with zero 8-bit conversion or chroma subsampling.
    """
    if type(duration) is not int or duration < 2:
        raise ValueError('Video transition duration must be at least two frames.')
    if type(width) is not int or type(height) is not int or width < 2 or height < 2:
        raise ValueError('Invalid transition frame dimensions.')
    d = duration - 1
    # Quintic smooth-step for snappy whip acceleration at the midpoint (crop uses 0-based n).
    nt = f'(n/{d})'
    whip_p = f'(10*{nt}*{nt}*{nt}-15*{nt}*{nt}*{nt}*{nt}+6*{nt}*{nt}*{nt}*{nt}*{nt})'
    if kind == 'whip_left':
        x_expr = f'min({width},max(0,round({width}*{whip_p})))'
        return [f"[{left_label}][{right_label}]hstack=inputs=2,crop=w={width}:h={height}:x='{x_expr}':y=0[{out_label}]"]
    if kind == 'whip_right':
        x_expr = f'min({width},max(0,round({width}*(1-{whip_p}))))'
        return [f"[{right_label}][{left_label}]hstack=inputs=2,crop=w={width}:h={height}:x='{x_expr}':y=0[{out_label}]"]
    if kind == 'whip_up':
        y_expr = f'min({height},max(0,round({height}*{whip_p})))'
        return [f"[{left_label}][{right_label}]vstack=inputs=2,crop=w={width}:h={height}:x=0:y='{y_expr}'[{out_label}]"]
    if kind == 'whip_down':
        y_expr = f'min({height},max(0,round({height}*(1-{whip_p}))))'
        return [f"[{right_label}][{left_label}]vstack=inputs=2,crop=w={width}:h={height}:x=0:y='{y_expr}'[{out_label}]"]
    if kind in ('zoom_in', 'flash_zoom'):
        # scale(eval=frame) uses 1-based n; crop uses 0-based n; blend uses 1-based N.
        peak = '0.95' if kind == 'flash_zoom' else '0.85'
        ts = f'max(0,(n-1)/{d})'
        tr_s = f'max(0,1-(n-1)/{d})'
        tc = f'(n/{d})'
        tr_c = f'(1-n/{d})'
        w0_s = f'max({width},trunc({width}*(1+{peak}*{ts}*{ts})/2)*2)'
        h0_s = f'max({height},trunc({height}*(1+{peak}*{ts}*{ts})/2)*2)'
        w0_c = f'max({width},trunc({width}*(1+{peak}*{tc}*{tc})/2)*2)'
        h0_c = f'max({height},trunc({height}*(1+{peak}*{tc}*{tc})/2)*2)'
        w1_s = f'max({width},trunc({width}*(1+{peak}*{tr_s}*{tr_s})/2)*2)'
        h1_s = f'max({height},trunc({height}*(1+{peak}*{tr_s}*{tr_s})/2)*2)'
        w1_c = f'max({width},trunc({width}*(1+{peak}*{tr_c}*{tr_c})/2)*2)'
        h1_c = f'max({height},trunc({height}*(1+{peak}*{tr_c}*{tr_c})/2)*2)'
        z0 = f'{out_label}_z0'
        z1 = f'{out_label}_z1'
        blend_kind = 'flash_cut' if kind == 'flash_zoom' else 'cross_dissolve'
        return [
            f"[{left_label}]scale=w='{w0_s}':h='{h0_s}':eval=frame:flags=bicubic,"
            f"crop=w={width}:h={height}:x='({w0_c}-{width})/2':y='({h0_c}-{height})/2'[{z0}]",
            f"[{right_label}]scale=w='{w1_s}':h='{h1_s}':eval=frame:flags=bicubic,"
            f"crop=w={width}:h={height}:x='({w1_c}-{width})/2':y='({h1_c}-{height})/2'[{z1}]",
            f"[{z0}][{z1}]" + blend_filter(duration, blend_kind) + f"[{out_label}]",
        ]
    if kind == 'zoom_out':
        ts = f'max(0,(n-1)/{d})'
        tr_s = f'max(0,1-(n-1)/{d})'
        tr_c = f'(1-n/{d})'
        w0_s = f'min({width},max(4,trunc({width}*(1-0.46*{ts}*{ts})/2)*2))'
        h0_s = f'min({height},max(4,trunc({height}*(1-0.46*{ts}*{ts})/2)*2))'
        w1_s = f'max({width},trunc({width}*(1+0.45*{tr_s}*{tr_s})/2)*2)'
        h1_s = f'max({height},trunc({height}*(1+0.45*{tr_s}*{tr_s})/2)*2)'
        w1_c = f'max({width},trunc({width}*(1+0.45*{tr_c}*{tr_c})/2)*2)'
        h1_c = f'max({height},trunc({height}*(1+0.45*{tr_c}*{tr_c})/2)*2)'
        t = f'((N-1)/{d})'
        inner_x = f'lte(abs(X-W/2),max(0,(W/2)*(1-0.46*{t}*{t})-2))'
        inner_y = f'lte(abs(Y-H/2),max(0,(H/2)*(1-0.46*{t}*{t})-2))'
        expr = f'if(eq(N,1),A,if(eq(N,{duration}),B,if({inner_x}*{inner_y},A*(1-{t}*{t})+B*{t}*{t},B)))'
        z0 = f'{out_label}_z0'
        z1 = f'{out_label}_z1'
        return [
            f"[{left_label}]scale=w='{w0_s}':h='{h0_s}':eval=frame:flags=bicubic,"
            f"pad=w={width}:h={height}:x='({width}-iw)/2':y='({height}-ih)/2':eval=frame:color=black[{z0}]",
            f"[{right_label}]scale=w='{w1_s}':h='{h1_s}':eval=frame:flags=bicubic,"
            f"crop=w={width}:h={height}:x='({w1_c}-{width})/2':y='({h1_c}-{height})/2'[{z1}]",
            f"[{z0}][{z1}]blend=all_expr='{expr}':shortest=1:repeatlast=0[{out_label}]",
        ]
    return [f'[{left_label}][{right_label}]' + blend_filter(duration, kind) + f'[{out_label}]']


@dataclass(frozen=True)
class PreparedTransition:
    plan: object
    path: Path
    fingerprint: str


def verify_transition_support(engine, decoder, cancel=None):
    """Probe actual low-bit blend arithmetic before publishing a new cache."""
    import numpy as np
    from .media import ffmpeg_binary
    from .render import RenderError
    key = (TRANSITION_ALGORITHM, tuple(decoder))
    if key in getattr(engine, '_transition_support', set()):
        return
    width, height, duration = 1024, 2, 3
    ramp = np.arange(width, dtype=np.uint16) * 64
    left = np.broadcast_to(ramp, (duration, 3, height, width)).copy()
    right = left + 1
    with tempfile.TemporaryDirectory(prefix='cutcat-blend-probe-', dir=engine._cache_dir.name) as directory:
        root = Path(directory)
        (root / 'left.raw').write_bytes(left.astype('<u2').tobytes())
        (root / 'right.raw').write_bytes(right.astype('<u2').tobytes())
        output = root / 'out.raw'
        inputs = []
        for side in ('left', 'right'):
            inputs += ['-f', 'rawvideo', '-pix_fmt', 'gbrp16le', '-s', '1024x2', '-r', '30',
                       '-protocol_whitelist', 'file,pipe', '-i', str(root / (side + '.raw'))]
        _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-noauto_conversion_filters',
              '-filter_complex_threads', '1', *inputs,
              '-filter_complex', '[0:v][1:v]' + blend_filter(duration) + '[out]',
              '-map', '[out]', '-an', '-fps_mode', 'passthrough', '-threads', '1',
              '-pix_fmt', 'gbrp16le', '-f', 'rawvideo', str(output)], engine.timeout, cancel)
        raw = output.read_bytes()
        if len(raw) != left.nbytes:
            raise RenderError('This FFmpeg build cannot preserve precise RGB16 video transitions.')
        got = np.frombuffer(raw, dtype='<u2').reshape(left.shape)
        if (not np.array_equal(got[0], left[0]) or not np.array_equal(got[-1], right[-1])
                or np.max(np.abs(got[1].astype(np.float64) - (left[1].astype(np.float64) + .5))) > .5):
            raise RenderError('This FFmpeg build cannot preserve precise RGB16 video transitions.')
    if not hasattr(engine, '_transition_support'):
        engine._transition_support = set()
    engine._transition_support.add(key)


def prepare_video_transitions(engine, project, high_bit=False, cancel=None):
    from .timing import ClipTimeMap
    from .video_transition import plan_video_transitions
    from .video_transition_sources import prepare_transition_sources
    from .media import ffmpeg_binary
    from .color_media import decoder_identity
    from .render import RenderError, RenderCancelled, _lut_fingerprint
    plans = plan_video_transitions(project)
    if not plans:
        return [], {}
    cache = Path(engine._cache_dir.name) / 'video-transitions'
    cache.mkdir(exist_ok=True)
    try:
        proofs = prepare_transition_sources(project, cache, timeout=engine.timeout, cancel=cancel)
    except Exception as exc:
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.') from exc
        raise RenderError(str(exc)) from exc
    decoder = decoder_identity(cancel, RenderError, RenderCancelled)
    verify_transition_support(engine, decoder, cancel)
    media = {m.id: m for m in project.media}
    prepared = []
    for plan in plans:
        if cancel is not None and cancel.is_set():
            raise RenderCancelled('Render cancelled.')
        windows, identities = [], []
        for clip, start in ((plan.left, plan.left_source_start), (plan.right, plan.right_source_start)):
            proof = proofs[clip.media_id]
            source = replace(media[clip.media_id], path=str(proof.path))
            mapping = ClipTimeMap(start, start + plan.duration * clip.speed, clip.speed)
            virtual = replace(clip, start=plan.start, source_in=start, duration=plan.duration,
                              time_map=mapping, muted=True, fade_in=0, fade_out=0)
            windows.append(engine._graded_segment(source, virtual, project, cancel, exact_video_frames=True))
            identity = dict(clip=asdict(virtual), source=proof.sha256)
            if clip.grade.enabled and clip.grade.lut_path and clip.grade.lut_strength > 0:
                identity['lut'] = _lut_fingerprint(clip.grade.lut_path)
            identities.append(identity)
        fp_payload = dict(
            algorithm=TRANSITION_ALGORITHM, decoder=decoder, sources=identities,
            width=project.width, height=project.height, fps_num=project.fps_num,
            fps_den=project.fps_den, high_bit=high_bit, duration=plan.duration)
        if plan.transition.kind != 'cross_dissolve':
            fp_payload['kind'] = plan.transition.kind
        fingerprint = hashlib.sha256(json.dumps(fp_payload,
            sort_keys=True, default=str).encode()).hexdigest()
        target = cache / (fingerprint + '.mkv')
        with engine._cache_lock:
            if not target.exists():
                fd, name = tempfile.mkstemp(dir=cache, suffix='.partial.mkv')
                os.close(fd)
                temporary = Path(name)
                try:
                    graph = []
                    for index, clip in enumerate((plan.left, plan.right)):
                        filters = [f'settb=expr={project.fps_den}/{project.fps_num}', 'setpts=N',
                                   *picture_filters(clip, project, high_bit, pad_prefix=f'side{index}_')]
                        graph.append(f'[{index}:V:0]' + ','.join(filters) + f'[side{index}]')
                    graph.extend(transition_filter_graph(
                        plan.duration, project.width, project.height, plan.transition.kind,
                        left_label='side0', right_label='side1', out_label='out'))
                    _run([ffmpeg_binary(), '-v', 'error', '-nostdin', '-y', '-cpuflags', '0',
                          '-filter_complex_threads', '1',
                          '-protocol_whitelist', 'file,pipe', '-i', str(windows[0]),
                          '-protocol_whitelist', 'file,pipe', '-i', str(windows[1]),
                          '-filter_complex', ';'.join(graph), '-map', '[out]', '-an',
                          '-fps_mode', 'passthrough',
                          '-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'gbrp16le', '-threads', '1',
                          '-color_range', 'pc', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                          '-colorspace', 'rgb', str(temporary)], engine.timeout, cancel)
                    # Decode the completed immutable bridge and verify its exact
                    # frame count; no encoder timestamp/fps padding is accepted.
                    from .video_transition_sources import decoded_frame_count
                    count = decoded_frame_count(temporary, project.fps, timeout=engine.timeout, cancel=cancel)
                    if count != plan.duration:
                        raise RenderError('Video transition output has an unexpected frame count.')
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)
        prepared.append(PreparedTransition(plan, target, fingerprint))
    return prepared, {key: proof.path for key, proof in proofs.items()}


def transition_overlay_graph(prepared, input_index, video, name, project, high_bit):
    plan = prepared.plan
    pix_fmt = 'yuv422p10le' if high_bit else 'yuv420p'
    conversion = ('zscale=matrixin=gbr:rangein=full:matrix=709:range=limited:dither=none'
                  if high_bit else 'scale=in_color_matrix=bt709:out_color_matrix=bt709:in_range=full:out_range=tv')
    filters = [f'settb=expr={project.fps_den}/{project.fps_num}', 'setpts=N', 'format=gbrp16le',
               conversion, f'format={pix_fmt}', f'setpts=PTS+{plan.start}']
    overlay_format = 'format=yuv422p10:' if high_bit else ''
    return [f'[{input_index}:V:0]' + ','.join(filters) + f'[{name}layer]',
            f'[{video}][{name}layer]overlay={overlay_format}eof_action=pass:repeatlast=0:shortest=0:'
            f"enable='gte(n,{plan.start})*lt(n,{plan.end})'[{name}]"]
