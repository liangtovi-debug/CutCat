"""Studio Qt optical-flow export, with a real encoder and decoded picture/audio."""
import json
import subprocess
from fractions import Fraction
from math import ceil

import numpy as np
import pytest

from lumen.media import ffmpeg_binary, ffprobe_binary
from test_studio_export_fps import decode, source
from test_studio_export_resolution import app, export
from test_studio_playback_integration import make_editor

PROJECT_FPS = Fraction(30000, 1001)
DELIVERY_FPS = Fraction(60000, 1001)


def moving_source(page, root, count):
    n = source(page, root, PROJECT_FPS, count)
    width, height = 160, 96
    frames = np.full((count+4,height,width,3), 16, np.uint8)
    for i in range(count):
        left = 20+6*i
        for row in range(28,60):
            for col in range(28):
                frames[i,row,left+col] = 230 if (row//5+col//4)%2 else 130
        if i == count-1:
            frames[i,72:88,12:40] = (16,30,230)
    # If trim/lookahead reads a source frame after Out, this green corner leaks.
    frames[count:,:26,:50] = (16,236,16)
    subprocess.run([ffmpeg_binary(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                    '-s',f'{width}x{height}','-r',str(PROJECT_FPS),'-i','pipe:0',
                    '-pix_fmt','yuv420p','-c:v','libx264','-threads:v','1','-crf','12',
                    str(root/'source.mp4')],input=frames.tobytes(),check=True,timeout=20)
    from lumen.media import probe
    page.project.media[0] = probe(root/'source.mp4')
    page.project.clips[0].media_id = page.project.media[0].id
    page.project.width, page.project.height = width, height
    page.project.validate()
    page.refresh()
    return n


def select(dialog, flow=False, profile='h264_8bit', uhd=False):
    choice = dialog.optical_flow_choice
    assert not choice.isChecked() and not choice.isEnabled()
    dialog.profile_choice.setCurrentIndex(dialog.profile_choice.findData(profile))
    rate = dialog.output_rate_choice
    rate.setCurrentIndex(rate.findData(str(DELIVERY_FPS)))
    if uhd:
        sizes = dialog.output_size_choice
        sizes.setCurrentIndex(sizes.findData('3840x2160'))
    assert choice.isEnabled()
    if flow:
        choice.click()
    assert choice.isChecked() is flow


@pytest.mark.parametrize('count,profile,uhd', [
    (12,'h264_8bit',False), (1,'av1_8bit',False), (3,'hevc_8bit',True),
])
def test_qt_export_optical_flow(app,make_editor,monkeypatch,tmp_path,count,profile,uhd):
    page = make_editor()
    n = moving_source(page,tmp_path,count)
    before, revision = page.project.to_dict(), page.revision
    base, flow = tmp_path/'repeat.mp4', tmp_path/'optical.mp4'
    export(app,page,monkeypatch,base,lambda d:select(d,False,profile,uhd))
    video, audio, _ = export(app,page,monkeypatch,flow,lambda d:select(d,True,profile,uhd))
    assert video['nb_read_frames'] == str(count*2)
    assert Fraction(video['avg_frame_rate']) == DELIVERY_FPS
    if uhd:
        assert (video['width'],video['height']) == (3840,2160)
    assert int(audio['duration_ts'])*Fraction(audio['time_base']) == Fraction(n,48000)
    frames = json.loads(subprocess.check_output([
        ffprobe_binary(),'-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=pts','-of','json',str(flow)],timeout=30))['frames']
    assert [int(f['pts'])*Fraction(video['time_base']) for f in frames] == [
        Fraction(i)/DELIVERY_FPS for i in range(count*2)]
    opts = ('-map','0:v:0','-vf','crop=iw*15/16:ih,scale=150:96' if uhd else 'scale=160:96',
            '-pix_fmt','rgb24','-threads:v','1','-fps_mode','passthrough','-f','rawvideo')
    width = 150 if uhd else 160
    def pixels(path):
        return np.frombuffer(decode(path,*opts),np.uint8).reshape(count*2,96,width,3)
    actual, repeated = pixels(flow), pixels(base)
    assert actual[-1,80,24,2] > 155 and actual[-1,80,24,0] < 70
    assert int(actual[:,:20,:32,1].max()) < 100
    if count == 12:
        def center(frame):
            y,x = np.nonzero(frame[28:60,:,0]>90)
            assert len(x)>520
            return np.mean(x)
        previous, midpoint, following = map(center,(actual[2],actual[3],actual[4]))
        assert previous + 1 < midpoint < following - 1, (previous,midpoint,following)
        assert abs(center(repeated[2])-center(repeated[3])) < 0.5
    pcm = ('-map','0:a:0','-ac','1','-c:a','pcm_s16le','-f','s16le')
    flow_pcm = decode(flow,*pcm)
    assert flow_pcm == decode(base,*pcm)
    assert np.max(np.abs(np.frombuffer(flow_pcm,'<i2')[n-350:n-60])) > 3000
    assert page.project.to_dict() == before and page.revision == revision


def test_optical_flow_guard_and_qt_selection(app,make_editor,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from lumen import export_timing
    from lumen.render import RenderEngine, RenderError
    from lumen.ui_color_export import ExportProfileDialog

    page = make_editor()
    source(page,tmp_path,PROJECT_FPS,4)
    p = page.project
    dialog = ExportProfileDialog(p,include_resolution=True)
    choice, rate, profile = dialog.optical_flow_choice, dialog.output_rate_choice, dialog.profile_choice
    select(dialog,True)
    rate.setCurrentIndex(rate.findData(str(PROJECT_FPS)))
    assert not choice.isChecked() and not choice.isEnabled()
    rate.setCurrentIndex(rate.findData(str(DELIVERY_FPS)))
    assert choice.isChecked() and choice.isEnabled()
    profile.setCurrentIndex(profile.findData('prores_422_hq_10bit'))
    assert not choice.isChecked() and not choice.isEnabled()
    profile.setCurrentIndex(profile.findData('h264_8bit'))
    assert choice.isChecked() and choice.isEnabled()
    choice.click()
    rate.setCurrentIndex(rate.findData(str(PROJECT_FPS)))
    rate.setCurrentIndex(rate.findData(str(DELIVERY_FPS)))
    assert not choice.isChecked() and choice.isEnabled()
    dialog.reject()
    assert dialog.selected_settings is None

    original = export_timing.subprocess.run
    def reject_filter(args,*a,**kw):
        if 'filter=minterpolate' in args:
            return SimpleNamespace(stdout=b"Unknown filter 'minterpolate'.")
        return original(args,*a,**kw)

    path=tmp_path/'must-not-publish.mp4'
    engine=RenderEngine()
    try:
        for rate_value,fmt in [(None,'h264_8bit'),(Fraction(25),'h264_8bit'),
                               (DELIVERY_FPS,'prores_422_hq_10bit'),(DELIVERY_FPS,'h264_hw_8bit')]:
            with pytest.raises(RenderError,match='higher export frame rate and a supported 8-bit'):
                engine.render(p,path,output_rate=rate_value,optical_flow=True,export_profile=fmt)
        p.width,p.height=7680,4320
        with pytest.raises(RenderError,match='up to 4K UHD'):
            engine.render(p,path,output_rate=DELIVERY_FPS,optical_flow=True,output_size=(3840,2160))
        p.width,p.height=64,48
        with pytest.raises(RenderError,match='only available for export'):
            engine.render(p,path,preview=True,output_rate=DELIVERY_FPS,optical_flow=True)
        monkeypatch.setattr(export_timing.subprocess,'run',reject_filter)
        with pytest.raises(RenderError,match='does not support optical-flow'):
            engine.render(p,path,output_rate=DELIVERY_FPS,optical_flow=True)
        assert not path.exists() and not list(tmp_path.glob('.lumen-render-*'))
    finally:
        engine.close()


def test_qt_export_keeps_custom_settings_after_exploring_formats(app,make_editor,monkeypatch,tmp_path):
    from lumen import render
    page = make_editor()
    samples = moving_source(page, tmp_path, 4)
    original = render.subprocess.Popen
    encodes = []

    def record(args, *a, **kw):
        if '-progress' in args:
            encodes.append(list(args))
        return original(args, *a, **kw)

    monkeypatch.setattr(render.subprocess, 'Popen', record)

    def choose(dlg):
        select(dlg, True)
        dlg.video_bitrate.setText('1.4')
        codec, size = dlg.profile_choice, dlg.output_size_choice
        codec.setCurrentIndex(codec.findData('prores_422_hq_10bit'))
        assert not dlg.video_bitrate.isEnabled() and not dlg.optical_flow_choice.isEnabled()
        codec.setCurrentIndex(codec.findData('hevc_8bit'))
        size.setCurrentIndex(size.findData('7680x4320'))
        assert not dlg.video_bitrate.isEnabled() and not dlg.optical_flow_choice.isEnabled()
        size.setCurrentIndex(size.findData('custom'))
        dlg.custom_width.clear()
        assert not dlg.optical_flow_choice.isEnabled()
        dlg.custom_width.setText('160')
        dlg.custom_height.setText('96')
        codec.setCurrentIndex(codec.findData('h264_8bit'))
        assert dlg.video_bitrate.text() == '1.4'
        assert dlg.optical_flow_choice.isEnabled() and dlg.optical_flow_choice.isChecked()

    video, audio, _ = export(app,page,monkeypatch,tmp_path/'delivery.mp4',choose)
    assert video['nb_read_frames'] == '8' and Fraction(video['avg_frame_rate']) == DELIVERY_FPS
    assert int(audio['duration_ts'])*Fraction(audio['time_base']) == Fraction(samples,48000)
    assert len(encodes) == 1
    args = encodes[0]
    assert args[args.index('-b:v')+1] == '1400k'
    assert any('minterpolate=' in value for value in args)


@pytest.mark.parametrize('rate,target,with_dissolve,with_caption', [
    (Fraction(24), Fraction(48), False, False),
    (Fraction(24000, 1001), Fraction(60), True, False),
    (Fraction(24), Fraction(48), False, True),
])
def test_qt_flow_preserves_similar_shot_hard_cut(
        app, make_editor, monkeypatch, tmp_path, rate, target, with_dissolve, with_caption):
    from lumen.media import probe
    from lumen.model import Caption, CaptionStyle, Clip
    from lumen.video_transition import VideoTransition

    count, size = 12, 128
    shots = 3 if with_dissolve else 2
    page = make_editor()
    n = source(page, tmp_path, rate, count * shots)
    project = page.project
    project.clips.remove(project.clips[0])
    project.media.remove(project.media[0])
    project.width = project.height = size
    for shot in range(shots):
        pixels = np.full((count+4, size, size, 3), 35, np.uint8)
        y, x = np.indices((24, 24))
        texture = np.where((x//4 + y//4) % 2, 220, 128).astype(np.uint8)
        for frame in range(count+4):
            i = min(count-1, max(0, frame-2))
            left = (14 + 2*i, 86 + i, 43 + i)[shot]
            top = (38, 50, 77)[shot]
            pixels[frame, top:top+24, left:left+24] = texture[..., None]
        path = tmp_path / f'shot-{shot}.mp4'
        subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{size}x{size}',
            '-r', str(rate), '-i', 'pipe:0', '-c:v', 'libx264', '-crf', '12',
            '-pix_fmt', 'yuv420p', '-threads:v', '1', '-color_primaries', 'bt709',
            '-color_trc', 'bt709', '-colorspace', 'bt709', str(path)],
            input=pixels.tobytes(), check=True, timeout=20)
        media = probe(path)
        project.media.append(media)
        project.clips.append(Clip(f'shot-{shot}', media.id, project.video_tracks[0], shot*count, 2, count))
    if with_dissolve:
        project.video_transitions.append(VideoTransition('dissolve', 'shot-1', 'shot-2', 4))
    if with_caption:
        import sys
        from types import SimpleNamespace
        from lumen import caption_layout

        monkeypatch.setattr(caption_layout, 'layout_caption',
                            lambda text, *args, **kw: SimpleNamespace(text=text, line_spacing=0))
        project.caption_style = CaptionStyle(
            font_family='Arial' if sys.platform in ('win32', 'darwin') else 'DejaVu Sans',
            font_size=18, margin_bottom=6)
        project.captions.append(Caption('tag', count, 2, 'CUT'))
    project.validate()
    page.refresh()
    before, revision = project.to_dict(), page.revision
    repeat, flow = tmp_path / 'repeat-cut.mp4', tmp_path / 'flow-cut.mp4'

    def choose(dialog, use_flow):
        rates = dialog.output_rate_choice
        rates.setCurrentIndex(rates.findData(str(target)))
        assert dialog.optical_flow_choice.isEnabled()
        if use_flow:
            dialog.optical_flow_choice.click()
        assert dialog.optical_flow_choice.isChecked() is use_flow

    export(app, page, monkeypatch, repeat, lambda dlg: choose(dlg, False))
    video, audio, _ = export(app, page, monkeypatch, flow, lambda dlg: choose(dlg, True))
    total = ceil(count * shots * target / rate)
    first, cut, stop = (ceil(i * target / rate) for i in (count-1, count, count+1))
    assert int(video['nb_read_frames']) == total and Fraction(video['avg_frame_rate']) == target
    frames = json.loads(subprocess.check_output([
        ffprobe_binary(), '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=pts', '-of', 'json', str(flow)], timeout=20))['frames']
    assert [int(f['pts'])*Fraction(video['time_base']) for f in frames] == [
        Fraction(i)/target for i in range(total)]
    assert int(audio['duration_ts']) * Fraction(audio['time_base']) == Fraction(n, 48000)
    pcm = ('-map', '0:a:0', '-ac', '1', '-c:a', 'pcm_s16le', '-f', 's16le')
    assert decode(flow, *pcm) == decode(repeat, *pcm)
    assert page.project.to_dict() == before and page.revision == revision
    rgb = ('-map', '0:v:0', '-pix_fmt', 'rgb24', '-threads:v', '1', '-f', 'rawvideo')
    got, control = [np.frombuffer(decode(path, *rgb), np.uint8).reshape(total, size, size, 3)
                    for path in (flow, repeat)]
    diffs = np.abs(got.astype(np.int16)-control.astype(np.int16))
    left = diffs[first:cut, 38:62, 36:60].mean(axis=(1, 2, 3))
    right = diffs[first:stop, 50:74, 86:110].mean(axis=(1, 2, 3))
    assert float(diffs[9, 38:62, 14:60].mean()) > 1.0  # Still interpolate within a shot.
    assert left.max() < 5.0 and right.max() < 5.0, (left, right)
    if with_dissolve:
        # The compositor has already faded the two shots using the intended
        # opacity weights. Motion estimation must not erase those contributions.
        start, end = (ceil(t * target / rate) for t in (22, 26))
        rois = ((slice(56, 69), slice(102, 111)), (slice(82, 95), slice(53, 68)))
        for source_frame, expected in [(23, (129, 78)), (24, (82, 121))]:
            first_frame, stop_frame = (ceil(i * target / rate)
                                       for i in (source_frame, source_frame + 1))
            for (rows, cols), luma in zip(rois, expected):
                actual = got[first_frame:stop_frame, rows, cols].mean(axis=(1, 2, 3))
                assert np.max(np.abs(actual - luma)) < 8, (source_frame, luma, actual.tolist())
        for rows, cols in rois:
            assert diffs[start:end, rows, cols].mean(axis=(1, 2, 3)).max() < 8
    if with_caption:
        # Glyphs start on the cut and end after precisely two project frames.
        score = (got[:, 97:125, 35:95, 0] > 180).sum(axis=(1, 2))
        assert np.flatnonzero(score > 20).tolist() == list(range(cut, cut + 4))


def test_hard_cut_gate_merges_adjacent_guards_and_scales(tmp_path):
    from types import SimpleNamespace
    from lumen.clip_transform import ClipTransform
    from lumen.export_timing import _frame_gate, _protected_spans

    def clip(i, start, end, media=None, source_in=0, track=0):
        return SimpleNamespace(id=str(i), track=track, start=start, end=end,
                               media_id=str(i if media is None else media),
                               source_in=source_in, source_out=source_in + end-start,
                               transform=ClipTransform())
    count = 600
    p = SimpleNamespace(
        clips=[clip(i, 5*i, 5*i+5) for i in range(count)],
        media=[SimpleNamespace(id=str(i), has_video=True) for i in range(count)],
        video_tracks=[0, 1], video_transitions=[])
    spans = _protected_spans(p, Fraction(2), count * 10)
    assert len(spans) == count-1 and spans[:2] == [(8, 12), (18, 22)]
    expression = _frame_gate(spans)
    assert len(expression) > 12_000
    # Parse and evaluate the large gate on actual FFmpeg, including last leaf.
    graph = tmp_path/'guard.ffgraph'
    graph.write_text(
        f"[0:v][1:v]blend=all_expr=B:enable='{expression}':shortest=1[out]", encoding='utf-8')
    raw = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-filter_complex_threads', '1', '-f', 'lavfi', '-i', 'color=black:s=16x16:r=60',
        '-f', 'lavfi', '-i', 'color=white:s=16x16:r=60', '-/filter_complex', str(graph),
        '-map', '[out]', '-frames:v', str(count*10), '-pix_fmt', 'yuv420p',
        '-c:v', 'rawvideo', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1'], timeout=30)
    assert len(raw) == count * 10 * 384
    assert [i for i, pixel in enumerate(raw[::384]) if pixel > 127] == [
        i for a, b in spans for i in range(a, b)]
    p.clips = [clip(0, 0, 4), clip(1, 4, 5), clip(2, 5, 9)]
    assert _protected_spans(p, Fraction(2), 18) == [(6, 12)]
    p.clips[1] = clip(1, 4, 5, media=0, source_in=4)
    assert _protected_spans(p, Fraction(2), 18) == [(8, 12)]
    p.clips[1].transform = ClipTransform(mirror_y=True)
    assert _protected_spans(p, Fraction(2), 18) == [(6, 12)]
    p.clips[0].transform = ClipTransform(mirror_y=True)
    assert _protected_spans(p, Fraction(2), 18) == [(8, 12)]
    p.clips.append(clip(3, 0, 9, track=1))
    assert _protected_spans(p, Fraction(2), 18) == []
    p.clips[-1] = clip(3, 0, 4, track=1)
    assert _protected_spans(p, Fraction(2), 18) == [(8, 12)]  # Ends at the window start.
    p.clips[-1] = clip(3, 6, 9, track=1)
    assert _protected_spans(p, Fraction(2), 18) == [(8, 12)]  # Starts at the window stop.
    p.clips[-1] = clip(3, 5, 9, track=1)
    assert _protected_spans(p, Fraction(2), 18) == []  # One of the two frames is stacked.
    p.clips = [clip(0, 0, 6), clip(1, 6, 12), clip(2, 12, 18)]
    p.video_transitions = [SimpleNamespace(right_clip_id='1', duration_frames=5, kind='cross_dissolve')]
    assert _protected_spans(p, Fraction(5, 2), 45) == [(10, 23), (28, 33)]
    p.video_transitions[0].kind = 'wipe_left'
    assert _protected_spans(p, Fraction(5, 2), 45) == [(28, 33)]


@pytest.mark.parametrize('scenario', ['continuous', 'mirror', 'remote_layer', 'occluded'])
def test_qt_optical_flow_preserves_visible_color_cut(app, make_editor, monkeypatch, tmp_path, scenario):
    """A color-only jump needs protection unless another track is under or over it."""
    from lumen.clip_transform import ClipTransform
    from lumen.media import probe
    from lumen.model import Clip

    page = make_editor()
    size_w, size_h, count, cut = 128, 96, 36, 12
    source(page, tmp_path, Fraction(30), count)
    y, x = np.indices((size_h, size_w))
    symmetric_x = np.minimum(x, size_w - 1 - x)
    colors = np.where((x < size_w // 2)[..., None], (84, 131, 228), (172, 125, 28))
    frames = np.stack([
        (colors + (12 * ((symmetric_x // 6 + (y + n) // 10) % 2) - 6)[..., None]).astype(np.uint8)
        for n in range(count + 4)
    ])

    def encode(name, rgb):
        footage = tmp_path / (name + '.mkv')
        subprocess.run([ffmpeg_binary(), '-v', 'error', '-nostdin',
                        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{size_w}x{size_h}',
                        '-r', '30', '-i', 'pipe:0',
                        '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv444p',
                        '-c:v', 'ffv1', '-threads:v', '1', '-color_range', 'tv',
                        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                        str(footage)], input=rgb.tobytes(), check=True, timeout=20)
        return probe(footage)

    project = page.project
    project.width, project.height = size_w, size_h
    media = encode('left-source', frames)
    project.media[0] = media
    track = project.video_tracks[0]
    upper_span = {'remote_layer': (28, 32), 'occluded': (8, 17)}.get(scenario)
    if upper_span:
        right_media = encode('right-source', frames[:, :, ::-1, :])
        assert right_media.id != media.id
        upper_frames = np.full_like(frames, 60)
        texture = np.where((y[:24, :24] // 4 + x[:24, :24] // 4) % 2, 200, 130)
        for n in range(14):
            upper_frames[n, 30:54, 12+5*n:36+5*n] = texture[..., None]
        upper = encode('upper', upper_frames)
        project.media.extend([right_media, upper])
        start, stop = upper_span
        project.clips.append(Clip('upper', upper.id, project.video_tracks[1], start, 0, stop - start))
    else:
        right_media = media
    project.clips[:1] = [
        Clip('left', media.id, track, 0, 0, cut),
        Clip('right', right_media.id, track, cut, cut, count - cut,
             transform=ClipTransform(mirror_x=(scenario == 'mirror'))),
    ]
    project.validate()
    page.refresh()
    before, revision = project.to_dict(), page.revision

    def choose(dialog, use_flow):
        rate = dialog.output_rate_choice
        rate.setCurrentIndex(rate.findData('60'))
        assert dialog.optical_flow_choice.isEnabled()
        if use_flow:
            dialog.optical_flow_choice.click()
        assert dialog.optical_flow_choice.isChecked() is use_flow

    repeat, flow = tmp_path / 'repeat.mp4', tmp_path / 'flow.mp4'
    export(app, page, monkeypatch, repeat, lambda dialog: choose(dialog, False))
    video, _, _ = export(app, page, monkeypatch, flow, lambda dialog: choose(dialog, True))
    assert int(video['nb_read_frames']) == 2 * count and Fraction(video['avg_frame_rate']) == 60
    pcm = ('-map', '0:a:0', '-ac', '1', '-c:a', 'pcm_s16le', '-f', 's16le')
    assert decode(flow, *pcm) == decode(repeat, *pcm)
    assert project.to_dict() == before and page.revision == revision
    raw = ('-map', '0:v:0', '-pix_fmt', 'yuv444p', '-threads:v', '1', '-f', 'rawvideo')
    actual, reference = [
        np.frombuffer(decode(path, *raw), np.uint8).reshape(-1, 3, size_h, size_w).astype(np.int16)
        for path in (flow, repeat)
    ]
    pre, post = 2 * cut - 1, 2 * cut
    control = reference[:, 1:, 20:76, 16:48]
    jump = np.abs(control[pre].mean(axis=(1, 2)) - control[post].mean(axis=(1, 2))).max()
    if scenario in ('mirror', 'remote_layer'):
        assert jump > 50  # Visible color cut with little luma change.
        assert np.abs(reference[pre, 0] - reference[post, 0]).mean() < 3
    else:
        assert jump < 2
    if scenario == 'remote_layer':
        assert reference[58, 0, 30:54, 10:86].mean() < 105  # Upper footage actually rendered.
    if scenario == 'occluded':
        assert control[pre].mean() == pytest.approx(128, abs=2)
        # The moving, opaque upper clip should still interpolate here.
        assert np.abs(actual[pre, 0] - reference[pre, 0]).mean() > 1.5
    defect = np.abs(actual[:, 1:, 20:76, 16:48] - control)
    assert defect[pre - 1:post + 2].mean(axis=(1, 2, 3)).max() < 5
