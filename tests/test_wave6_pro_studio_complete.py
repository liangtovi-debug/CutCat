"""Comprehensive Wave 6 Pro Studio verification suite (P0, P1 & P2 complete)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import py_compile

import cv2
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from lumen import media_process as subprocess
from lumen.ai_auto_sfx import apply_auto_sfx_to_editor, plan_auto_sfx_placements
from lumen.ai_diarize_filler import (
    apply_filler_cleanup_to_editor, detect_filler_captions, diarize_project_captions,
)
from lumen.ai_inpaint import inpaint_frame_rgb, inpaint_video_region
from lumen.ai_upscale import upscale_frame_detail, upscale_video_clip
from lumen.audio_fx_rack import (
    AudioEqBand, AudioFxRack, compile_audio_fx_rack, compute_audio_fft_spectrum,
    discover_external_audio_plugins,
)
from lumen.audio_mix import compile_audio_mix
from lumen.audio_scrub import apply_hann_edge_taper, extract_audio_scrub_grain
from lumen.bezier_mask import BezierMaskKeyframe, BezierMaskPoint, rasterize_bezier_mask
from lumen.clip_mask import ClipMask
from lumen.color import apply_grade
from lumen.color_node_graph import ColorGraphNode, evaluate_color_node_graph
from lumen.hdr_master import (
    compute_hdr_nit_scope, export_hdr_master, hlg_signal_to_nits, pq_signal_to_nits,
)
from lumen.live_preview_cache import LiveCompositeCache, render_live_composite_frame
from lumen.media import ffmpeg_binary, ffprobe_binary, probe
from lumen.model import Caption, Editor, Grade, Project, VideoTransition
from lumen.motion_blur import motion_blur_filters, validate_motion_blur_shutter
from lumen.planar_tracker import render_planar_corner_pin_composite, track_planar_quad
from lumen.render import RenderEngine
from lumen.rich_text import parse_rich_markup, render_rich_text_png
from lumen.timeline_edit_tools import (
    roll_adjacent_cut, slide_clip_between_neighbors, slip_clip_source,
    three_point_insert, three_point_overwrite,
)
from lumen.timeline_import import (
    export_otio, import_edl, import_fcpxml, import_timeline_file,
)
from lumen.vector_graphics import VECTOR_GRAPHIC_KINDS, render_vector_graphic_png
from lumen.video_transition import TRANSITION_KINDS
from lumen.video_transition_render import transition_filter_graph


def _make_video(path: Path, *, color='0x3050a0', duration=2.0, width=160, height=90, fps=30, tone_hz=440) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'color=c={color}:s={width}x{height}:r={fps}:d={duration}',
        '-f', 'lavfi', '-i', f'sine=frequency={tone_hz}:sample_rate=48000:duration={duration}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return path


def _make_moving_quad_video(path: Path, frames=12, width=160, height=120, fps=30) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    rng = np.random.default_rng(7)
    texture = rng.integers(30, 230, (44, 60, 3), dtype=np.uint8)
    for idx in range(frames):
        frame = np.full((height, width, 3), 24, dtype=np.uint8)
        x0 = 26 + idx * 3
        y0 = 32 + idx
        frame[y0:y0 + 44, x0:x0 + 60] = texture
        cv2.rectangle(frame, (x0, y0), (x0 + 60, y0 + 44), (240, 240, 255), 1)
        writer.write(frame)
    writer.release()
    # Re-mux with H.264 so probe/FFmpeg handles it identically to real clips
    out = path.with_name('tracked_h264.mp4')
    res = subprocess.run([
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-i', str(path), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'ultrafast', str(out),
    ], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return out


# ── Wave A (P0): Roll / Slip / Slide / F9 / F10 / Audio Scrub / Live Preview ──

def test_roll_slip_slide_and_three_point_insert_overwrite(tmp_path):
    v1 = _make_video(tmp_path / 'a.mp4', color='0xaa3030', duration=3.0)
    v2 = _make_video(tmp_path / 'b.mp4', color='0x30aa30', duration=3.0)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m1 = ed.add_media(probe(v1))
    m2 = ed.add_media(probe(v2))
    c1 = ed.add_clip(m1.id, 0, 0)
    ed.update_clip(c1.id, source_in=15, duration=30)
    c2 = ed.add_clip(m2.id, 0, 30)
    ed.update_clip(c2.id, source_in=15, duration=30)
    c3 = ed.add_clip(m1.id, 0, 60)
    ed.update_clip(c3.id, source_in=15, duration=30)

    # Roll cut +10 frames (1 Undo)
    roll_adjacent_cut(ed, c1.id, c2.id, 10)
    assert ed._clip(c1.id).duration == 40
    assert ed._clip(c2.id).start == 40 and ed._clip(c2.id).duration == 20
    ed.undo()
    assert ed._clip(c1.id).duration == 30 and ed._clip(c2.id).start == 30

    # Slip source +10 frames (1 Undo)
    slip_clip_source(ed, c2.id, 10)
    assert ed._clip(c2.id).start == 30 and ed._clip(c2.id).duration == 30
    assert int(ed._clip(c2.id).source_in) == 25
    ed.undo()
    assert int(ed._clip(c2.id).source_in) == 15

    # Slide c2 right by +5 frames between c1 & c3 (1 Undo)
    slide_clip_between_neighbors(ed, c2.id, 5)
    assert ed._clip(c1.id).duration == 35
    assert ed._clip(c2.id).start == 35 and ed._clip(c2.id).duration == 30
    assert ed._clip(c3.id).start == 65 and ed._clip(c3.id).duration == 25
    ed.undo()
    assert ed._clip(c2.id).start == 30 and ed._clip(c3.id).start == 60

    # 3-Point Insert (F9) inside c1 at frame 15
    ins = three_point_insert(ed, m2.id, 0, 15, 0, 12)
    assert ins.start == 15 and ins.duration == 12
    assert ed._clip(c2.id).start == 42
    ed.undo()
    assert ed._clip(c2.id).start == 30

    # 3-Point Overwrite (F10) spanning across cut 20..40
    ov = three_point_overwrite(ed, m2.id, 0, 20, 0, 20)
    assert ov.start == 20 and ov.duration == 20
    ordered = sorted(ed.project.clips, key=lambda x: x.start)
    assert all(a.end <= b.start for a, b in zip(ordered, ordered[1:]))


def test_audio_scrub_hann_taper_and_grain_extract(tmp_path):
    pcm = np.full(4096, 12000, dtype=np.int16).tobytes()
    tapered = np.frombuffer(apply_hann_edge_taper(pcm, taper_samples=64), dtype=np.int16)
    assert abs(int(tapered[0])) <= 10 and abs(int(tapered[-1])) <= 10
    assert int(tapered[len(tapered) // 2]) == 12000

    v = _make_video(tmp_path / 'tone.mp4', duration=1.5, tone_hz=880)
    grain = extract_audio_scrub_grain(v, 0.4, duration_ms=65)
    assert grain is not None and len(grain) > 2000


def test_live_composite_cache_multi_track_mask_and_grade(tmp_path):
    v1 = _make_video(tmp_path / 'bg.mp4', color='0x1020c0', duration=1.0)
    v2 = _make_video(tmp_path / 'fg.mp4', color='0xe02020', duration=1.0)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m1 = ed.add_media(probe(v1))
    m2 = ed.add_media(probe(v2))
    ed.add_clip(m1.id, 0, 0)
    top = ed.add_clip(m2.id, 1, 0)
    ed.update_clip(top.id, mask=ClipMask(
        shape='bezier',
        bezier_points=[
            BezierMaskPoint(0.25, 0.25), BezierMaskPoint(0.75, 0.25),
            BezierMaskPoint(0.75, 0.75), BezierMaskPoint(0.25, 0.75),
        ],
        feather=0.0,
    ))
    ed.add_adjustment_layer(start=0, duration=30, grade=Grade(linear_exposure=0.5))
    cache = LiveCompositeCache(max_entries=16)
    try:
        frame = cache.render_frame(ed.project, 5, max_width=160)
        assert frame is not None and frame.shape == (90, 160, 3)
        # Center is red foreground; corner (2,2) is blue background
        assert int(frame[45, 80, 0]) > int(frame[45, 80, 2]) + 40
        assert int(frame[4, 4, 2]) > int(frame[4, 4, 0]) + 40
    finally:
        cache.clear()


# ── Wave B (P1): Bezier Mask Render, Planar Tracker, Color Node Graph ──

@pytest.mark.parametrize('job', ['direct', 'preview', 'export', 'cancel'])
def test_bezier_mask_serialization_rotoscope_and_ffmpeg_render(tmp_path, monkeypatch, job):
    import threading
    from lumen import bezier_mask
    from lumen.render import ExportCancellation, RenderCancelled
    bg = _make_video(tmp_path / 'bg.mp4', color='0x10b030', duration=0.8)
    fg = _make_video(tmp_path / 'fg.mp4', color='0xd02020', duration=0.8)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m_bg = ed.add_media(probe(bg))
    m_fg = ed.add_media(probe(fg))
    c_bg = ed.add_clip(m_bg.id, 0, 0)
    c_fg = ed.add_clip(m_fg.id, 1, 0)
    ed.update_clip(c_bg.id, duration=12)
    ed.update_clip(c_fg.id, duration=12)

    pts0 = [
        BezierMaskPoint(0.1, 0.2), BezierMaskPoint(0.4, 0.2),
        BezierMaskPoint(0.4, 0.8), BezierMaskPoint(0.1, 0.8),
    ]
    pts1 = [
        BezierMaskPoint(0.6, 0.2), BezierMaskPoint(0.9, 0.2),
        BezierMaskPoint(0.9, 0.8), BezierMaskPoint(0.6, 0.8),
    ]
    mask = ClipMask(
        shape='bezier', feather=0.0,
        bezier_points=pts0,
        bezier_keys=[BezierMaskKeyframe(0, pts0), BezierMaskKeyframe(10, pts1)],
    )
    a0 = rasterize_bezier_mask(mask, 100, 100, local_frame=0)
    a5 = rasterize_bezier_mask(mask, 100, 100, local_frame=5)
    assert a0[50, 25] > 0.9 and a0[50, 75] < 0.1
    assert a5[50, 50] > 0.9

    ed.update_clip(c_fg.id, mask=mask)
    raw = ed.project.to_dict()
    reloaded = Project.from_dict(raw)
    assert reloaded.clips[1].mask.shape == 'bezier'
    assert len(reloaded.clips[1].mask.bezier_keys) == 2

    # Real FFmpeg render with animated rotoscope Bezier mask
    out_mp4 = tmp_path / 'bezier_out.mp4'
    engine = RenderEngine()
    cancel = None if job == 'direct' else threading.Event() if job == 'preview' else ExportCancellation()
    try:
        if job == 'cancel':
            children = []
            spawn = subprocess.Popen
            rasterize = bezier_mask.rasterize_bezier_mask

            def record_child(command, *args, **kwargs):
                child = spawn(command, *args, **kwargs)
                if 'ffv1' in command and 'gray' in command and 'pipe:0' in command:
                    children.append(child)
                return child

            def interrupt(*args, **kwargs):
                frame = rasterize(*args, **kwargs)
                if kwargs.get('local_frame') == 2:
                    cancel.set()
                return frame

            monkeypatch.setattr(subprocess, 'Popen', record_child)
            monkeypatch.setattr(bezier_mask, 'rasterize_bezier_mask', interrupt)
            with pytest.raises(RenderCancelled):
                engine.render(reloaded, out_mp4, cancel=cancel)
            assert len(children) == 1 and children[0].returncode is not None
            assert children[0].stdin.closed and children[0].stderr.closed
            assert not list(Path(engine._cache_dir.name).glob('bmask_*'))
            assert not out_mp4.exists()
            return
        engine.render(reloaded, out_mp4, cancel=cancel, preview=(job == 'preview'))
    finally:
        engine.close()
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    cap = cv2.VideoCapture(str(out_mp4))
    ok, bgr0 = cap.read()
    cap.release()
    assert ok and bgr0 is not None
    # Frame 0: left side (x=36) shows red foreground, right side (x=130) shows green background
    assert int(bgr0[45, 36, 2]) > int(bgr0[45, 36, 1]) + 40
    assert int(bgr0[45, 130, 1]) > int(bgr0[45, 130, 2]) + 40


def test_planar_4_corner_pin_tracker_and_composite(tmp_path):
    vid = _make_moving_quad_video(tmp_path / 'quad_raw.mp4', frames=10)
    init_quad = ((26.0 / 160.0, 32.0 / 120.0), (86.0 / 160.0, 32.0 / 120.0),
                 (86.0 / 160.0, 76.0 / 120.0), (26.0 / 160.0, 76.0 / 120.0))
    tracked = track_planar_quad(vid, init_quad, start_frame=0, max_frames=8)
    assert len(tracked) >= 6
    # Verify horizontal right-shift tracked cleanly
    assert tracked[-1].corners[0][0] > tracked[0].corners[0][0] + 0.03

    insert_png = tmp_path / 'insert.png'
    img = np.full((64, 64, 4), (40, 220, 255, 255), dtype=np.uint8)
    cv2.imwrite(str(insert_png), img)
    out_vid = tmp_path / 'corner_pin_out.mp4'
    render_planar_corner_pin_composite(vid, insert_png, tracked, out_vid)
    assert out_vid.is_file() and out_vid.stat().st_size > 1000


def test_color_node_graph_serial_parallel_layer_outside_and_roundtrip(tmp_path):
    nodes = [
        ColorGraphNode(id='n1', name='Base', kind='serial', exposure=0.4,
                       mask_shape='ellipse', mask_cx=0.5, mask_cy=0.5, mask_rx=0.35, mask_ry=0.35),
        ColorGraphNode(id='n2', name='OutsideCool', kind='outside', temperature=-0.4),
        ColorGraphNode(id='n3', name='ParallelWarm', kind='parallel', temperature=0.35),
        ColorGraphNode(id='n4', name='LayerBoost', kind='layer', contrast=1.15, blend_weight=0.6),
    ]
    img = np.full((64, 64, 3), 0.4, dtype=np.float32)
    out = evaluate_color_node_graph(img, nodes)
    assert out.shape == img.shape and np.all(np.isfinite(out))
    # Center (inside ellipse) brighter than corner (outside node)
    assert float(out[32, 32].mean()) > float(out[2, 2].mean()) + 0.03

    grade = Grade(node_graph=nodes)
    graded = apply_grade(img, grade)
    assert np.allclose(graded, out, atol=1e-4)

    # Serialization roundtrip & omission when empty
    v = _make_video(tmp_path / 'g.mp4', duration=0.5)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    assert 'node_graph' not in ed.project.to_dict()['clips'][0]['grade']
    ed.update_clip(c.id, grade=grade)
    raw = ed.project.to_dict()
    assert len(raw['clips'][0]['grade']['node_graph']) == 4
    reloaded = Project.from_dict(raw)
    assert len(reloaded.clips[0].grade.node_graph) == 4
    assert reloaded.clips[0].grade.node_graph[1].kind == 'outside'


# ── Wave C (P1): HDR10/HLG 10-bit, Pro Audio DSP Rack, FCPXML/EDL/OTIO ──

def test_hdr10_nit_scope_and_real_10bit_export(tmp_path):
    assert abs(float(pq_signal_to_nits(np.array([0.0]))[0])) < 1e-3
    assert abs(float(pq_signal_to_nits(np.array([1.0]))[0]) - 10000.0) < 1.0
    assert float(hlg_signal_to_nits(np.array([1.0]))[0]) == pytest.approx(1000.0, rel=1e-3)

    frame = np.full((64, 64, 3), 0.58, dtype=np.float32)
    scope = compute_hdr_nit_scope(frame, standard='pq_hdr10', columns=64)
    assert len(scope.column_max_nits) == 64
    assert scope.peak_nits > 100.0

    v = _make_video(tmp_path / 'hdr_in.mp4', duration=0.6)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    ed.update_clip(c.id, duration=12)
    out = tmp_path / 'hdr10_master.mp4'
    export_hdr_master(ed.project, out, standard='pq_hdr10', max_cll=1000, max_fall=300)
    assert out.is_file() and out.stat().st_size > 1000
    info = json.loads(subprocess.run(
        [ffprobe_binary(), '-v', 'error', '-show_streams', '-of', 'json', str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    vstream = next(s for s in info['streams'] if s['codec_type'] == 'video')
    assert '10' in vstream.get('pix_fmt', '')
    assert vstream.get('color_primaries') == 'bt2020'
    assert vstream.get('color_transfer') == 'smpte2084'


def test_pro_audio_fx_rack_compile_fft_and_roundtrip(tmp_path):
    rack = AudioFxRack(
        enabled=True,
        eq_bands=[
            AudioEqBand(80.0, 3.0, 1.0),
            AudioEqBand(250.0, -2.5, 1.4),
            AudioEqBand(1000.0, 1.5, 1.2),
            AudioEqBand(4000.0, 2.0, 1.5),
            AudioEqBand(10000.0, 2.5, 0.9),
        ],
        deesser_amount=0.45,
        noise_gate_db=-45.0,
        reverb_preset='hall',
        reverb_mix=0.35,
        voice_effect='robot',
    )
    compiled = compile_audio_fx_rack(rack)
    assert any('equalizer=' in f or 'bass=' in f for f in compiled)
    assert any('aecho=' in f for f in compiled)
    assert any('agate=' in f for f in compiled)

    v = _make_video(tmp_path / 'dsp.mp4', duration=1.0, tone_hz=1000)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    assert 'audio_fx_rack' not in ed.project.to_dict()['clips'][0]
    ed.update_clip(c.id, audio_fx_rack=rack)
    raw = ed.project.to_dict()
    assert raw['clips'][0]['audio_fx_rack']['reverb_preset'] == 'hall'
    reloaded = Project.from_dict(raw)
    mix = compile_audio_mix(reloaded, {m.id: m})
    assert 'aecho=' in mix.graph and 'agate=' in mix.graph

    freqs, mags = compute_audio_fft_spectrum(v, time_sec=0.0, duration_sec=0.5, bins=32)
    assert len(freqs) == 32 and len(mags) == 32
    assert isinstance(discover_external_audio_plugins(), list)


def test_timeline_import_fcpxml_edl_otio_roundtrip(tmp_path):
    v = _make_video(tmp_path / 'clip_src.mp4', duration=2.0)
    ed = Editor(Project(name='RoundtripDemo', width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    ed.update_clip(c.id, duration=30)
    ed.add_timeline_marker('Intro Beat', 15)

    otio_path = tmp_path / 'seq.otio'
    export_otio(ed.project, otio_path)
    imp = import_timeline_file(otio_path)
    assert 'otio' in imp.format_name.lower() or 'opentimelineio' in imp.format_name.lower()
    assert len(imp.project.clips) == 1 and imp.project.clips[0].duration == 30
    assert len(imp.project.timeline_markers) == 1

    # CMX 3600 EDL import
    edl_path = tmp_path / 'edit.edl'
    edl_path.write_text(
        'TITLE: TEST_SEQ\nFCM: NON-DROP FRAME\n'
        '001  AX       V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00\n'
        f'* FROM CLIP NAME: {v.name}\n',
        encoding='utf-8',
    )
    edl_res = import_edl(edl_path)
    assert 'edl' in edl_res.format_name.lower() and len(edl_res.project.clips) == 1

    # FCPXML v1.10 import
    xml_path = tmp_path / 'edit.fcpxml'
    xml_path.write_text(
        f'''<?xml version="1.0" encoding="UTF-8"?>
<fcpxml version="1.10">
  <resources>
    <format id="r1" frameDuration="1/30s" width="160" height="90"/>
    <asset id="r2" name="clip_src.mp4" src="{v.as_uri()}" duration="60/30s" hasVideo="1" hasAudio="1"/>
  </resources>
  <library><event name="E"><project name="FcpDemo">
    <sequence format="r1" duration="30/30s"><spine>
      <asset-clip name="clip_src" ref="r2" offset="0/30s" start="0/30s" duration="30/30s">
        <marker start="10/30s" duration="1/30s" value="Hit"/>
      </asset-clip>
    </spine></sequence>
  </project></event></library>
</fcpxml>''',
        encoding='utf-8',
    )
    fcp_res = import_fcpxml(xml_path)
    assert 'fcpxml' in fcp_res.format_name.lower() and len(fcp_res.project.clips) == 1
    assert len(fcp_res.project.timeline_markers) == 1


# ── Wave D (P2): Rich Text, Vector Graphics, Motion Blur, 36 Transitions ──

def test_rich_text_vector_graphics_and_motion_blur(tmp_path):
    spans = parse_rich_markup('CutCat [b][color=#FF5588]Pro[/color][/b] [size=64]Studio[/size]')
    assert len(spans) >= 3 and any(s.bold and s.color.lower() == '#ff5588' for s in spans)

    rt_png = tmp_path / 'rich.png'
    render_rich_text_png(
        'CutCat [b][color=#38BDF8]Studio[/color][/b]', rt_png,
        width=480, height=160, default_color='#FFFFFF', gradient_bottom='#8B5CF6',
        glow_color='#38BDF8', glow_radius=6, extrude_depth=4, arc_degrees=24.0,
    )
    img = cv2.imread(str(rt_png), cv2.IMREAD_UNCHANGED)
    assert img is not None and img.shape == (160, 480, 4) and int(img[:, :, 3].max()) > 200

    for kind in VECTOR_GRAPHIC_KINDS:
        vp = tmp_path / f'vec_{kind}.png'
        render_vector_graphic_png(kind, vp, width=320, height=140, text='CutCat', subtext='Pro', progress_pct=72.0)
        vi = cv2.imread(str(vp), cv2.IMREAD_UNCHANGED)
        assert vi is not None and vi.shape == (140, 320, 4) and int(vi[:, :, 3].max()) > 150

    validate_motion_blur_shutter(180.0)
    assert motion_blur_filters(0.0) == []
    assert any('tmix=' in f for f in motion_blur_filters(180.0))

    v = _make_video(tmp_path / 'mb.mp4', duration=0.5)
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    c = ed.add_clip(m.id, 0, 0)
    assert 'motion_blur_shutter' not in ed.project.to_dict()['clips'][0]
    ed.update_clip(c.id, motion_blur_shutter=180.0)
    assert ed.project.to_dict()['clips'][0]['motion_blur_shutter'] == 180.0
    out_mb = tmp_path / 'mb_out.mp4'
    RenderEngine().render(ed.project, out_mb)
    assert out_mb.is_file() and out_mb.stat().st_size > 1000


def test_all_36_video_transitions_compile_filters():
    assert len(TRANSITION_KINDS) == 36
    for kind in TRANSITION_KINDS:
        stages = transition_filter_graph(12, 160, 90, kind)
        assert isinstance(stages, list) and len(stages) >= 1 and all(isinstance(s, str) and len(s) > 8 for s in stages), kind


# ── Wave E (P2): Offline AI Suite & Installers ──

def test_offline_ai_inpaint_upscale_diarize_filler_autosfx(tmp_path):
    v = _make_video(tmp_path / 'ai_src.mp4', color='0x406080', duration=0.5, width=128, height=72)
    # 1. Inpaint frame & video
    rgb = np.full((72, 128, 3), 100, dtype=np.uint8)
    rgb[20:35, 40:60] = 250
    cleaned, _patch = inpaint_frame_rgb(rgb, (38 / 128.0, 18 / 72.0, 62 / 128.0, 37 / 72.0))
    assert abs(float(cleaned[25, 50].mean()) - 100.0) < 25.0

    inp_out = tmp_path / 'inpainted.mp4'
    inpaint_video_region(v, (0.2, 0.2, 0.5, 0.5), inp_out)
    assert inp_out.is_file() and inp_out.stat().st_size > 500

    # 2. 2x Super-Resolution
    up_img = upscale_frame_detail(rgb, scale=2)
    assert up_img.shape == (144, 256, 3)
    up_out = tmp_path / 'upscaled.mp4'
    upscale_video_clip(v, up_out, scale=2)
    up_meta = probe(up_out)
    assert up_meta.width == 256 and up_meta.height == 144

    # 3. Speaker Diarization & Filler Word Cleanup
    ed = Editor(Project(width=160, height=90, fps_num=30, fps_den=1))
    m = ed.add_media(probe(v))
    ed.add_clip(m.id, 0, 0)
    ed.add_caption(0, 15, '嗯 那个 今天我们来剪片')
    ed.add_caption(15, 15, 'uh um')
    hits = detect_filler_captions(ed.project.captions)
    assert len(hits) == 2
    rem, cln = apply_filler_cleanup_to_editor(ed)
    assert rem == 1 and cln == 1
    assert '今天我们来剪片' in ed.project.captions[0].text
    speaker_map = diarize_project_captions(ed.project, num_speakers=2)
    assert isinstance(speaker_map, dict) and len(speaker_map) >= 1

    # 4. Smart Auto-SFX
    ed.add_clip(m.id, 0, 15)
    plans = plan_auto_sfx_placements(ed.project)
    assert len(plans) >= 1
    placed = apply_auto_sfx_to_editor(ed, plans)
    assert placed >= 1

    # 5. Turnkey installer scripts valid
    root = Path(__file__).resolve().parent.parent
    assert (root / 'packaging' / 'CutCatSetup.iss').is_file()
    py_compile.compile(str(root / 'scripts' / 'build_windows_installer.py'), doraise=True)
    py_compile.compile(str(root / 'scripts' / 'build_macos_dmg.py'), doraise=True)


# ── Headless MainWindow UI Wiring & All New Dialogs ──

def test_mainwindow_wave6_ui_wiring_tools_dual_monitors_and_dialogs(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    from lumen.ui import MainWindow
    from lumen.ui_ai_suite import AISuiteDialog
    from lumen.ui_audio_fx_rack import AudioFxRackDialog
    from lumen.ui_bezier_mask import BezierPenMaskDialog
    from lumen.ui_color_node_graph import ColorNodeGraphDialog
    from lumen.ui_command_palette import collect_palette_actions
    from lumen.ui_hdr_master import HDRMasterDialog
    from lumen.ui_motion_graphics import MotionGraphicsDialog
    from lumen.ui_planar_tracker import PlanarTrackerDialog

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **kw: QMessageBox.StandardButton.Ok)
    monkeypatch.setattr(QMessageBox, 'information', lambda *a, **kw: QMessageBox.StandardButton.Ok)

    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    sc_settings = QSettings(str(tmp_path / 'sc.ini'), QSettings.Format.IniFormat)
    win = MainWindow(
        workspace_settings=settings,
        shortcut_settings=sc_settings,
        recovery_root=tmp_path / 'rec',
        ui_language='zh-CN',
    )
    try:
        v = _make_video(tmp_path / 'ui_clip.mp4', duration=1.5)
        m = win.editor.add_media(probe(v))
        c = win.editor.add_clip(m.id, 0, 0)
        win.changed()
        win.select_clip(c.id)

        # Tool modes N / Y / U
        for mode in ('roll', 'slip', 'slide', 'razor', 'select'):
            win.set_timeline_tool_mode(mode)
            assert win.timeline.tool_mode == mode

        # Direct fade & gain drag commits
        win.on_timeline_fade_drag(c.id, 'in', 8)
        assert win.editor._clip(c.id).fade_in == 8
        win.on_timeline_gain_drag(c.id, -6.0)
        assert win.editor._clip(c.id).gain_db == -6.0

        # Shutter motion blur control
        win.apply_motion_blur_shutter(180.0)
        assert win.editor._clip(c.id).motion_blur_shutter == 180.0

        # Audio scrub toggle & Dual Source/Program monitors toggle
        assert not win.audio_scrubber.enabled
        win.toggle_audio_scrub()
        assert win.audio_scrubber.enabled
        win.toggle_audio_scrub()
        assert not win.audio_scrubber.enabled

        assert win.docked_source_monitor.isHidden()
        win.toggle_dual_monitors()
        assert not win.docked_source_monitor.isHidden()
        win.toggle_dual_monitors()
        assert win.docked_source_monitor.isHidden()

        # Command palette includes all new commands
        labels = [row[0] for row in collect_palette_actions(win)]
        assert len(labels) >= 60

        # Every new dialog constructs cleanly headless
        for dlg in (
            BezierPenMaskDialog(win, c.id),
            PlanarTrackerDialog(win, c.id),
            ColorNodeGraphDialog(win, c.id),
            HDRMasterDialog(win),
            AudioFxRackDialog(win, c.id),
            MotionGraphicsDialog(win),
            AISuiteDialog(win),
        ):
            dlg.close()
            dlg.deleteLater()
        app.processEvents()
    finally:
        win.dirty = False
        win.close()
        win.deleteLater()
        app.processEvents()
