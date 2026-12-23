"""Real RGB behavior across the interactive, inspection, range and export paths."""
from copy import deepcopy
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

from lumen.clip_mask import ClipMask, SpatialKeySettings
from lumen.final_frame_preview import capture_final_frame_preview, verify_final_frame_preview
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, ClipEffect, Editor, Media, Project
from lumen.overlay_render import effect_filters
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from lumen.source_playback import (
    capture_scrub_frame, capture_crisp_still_frame, clear_realtime_caches,
    crisp_still_cached, scrub_frame_cached, needs_composite_still,
)
from lumen.ui_effects import EffectsPanelMixin


def ff(*args):
    return subprocess.check_output([ffmpeg_binary(), '-nostdin', '-v', 'error', *map(str, args)], timeout=30)


def rgb(raw):
    return np.frombuffer(raw, dtype=np.uint8).reshape(90, 160, 3).astype(np.int16)


def decode(path):
    return rgb(ff('-i', path, '-frames:v', 1, '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'))


@pytest.fixture
def ed(tmp_path):
    def media(colour):
        path = tmp_path / (colour + '.mp4')
        ff('-f', 'lavfi', '-i', f'color=c={colour}:s=160x90:r=24:d=1',
           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709',
           '-color_trc', 'bt709', '-colorspace', 'bt709', path)
        return probe(path)

    red = media('red')
    editor = Editor(Project(width=160, height=90, fps_num=24, media=[red, media('blue')]))
    editor.add_clip(red.id, 0)
    return editor


@pytest.mark.parametrize('kind', ['negative', 'mirror_split'])
def test_effect_strength_changes_real_pixels(kind):
    def frame(amount):
        filters = effect_filters([ClipEffect('id', kind, amount)])
        graph = ','.join(['format=gbrp', *filters, 'format=rgb24'])
        return rgb(ff('-f', 'lavfi', '-i', 'testsrc2=size=160x90:rate=24',
                      '-vf', graph, '-frames:v', 1, '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'))

    zero, half, full = map(frame, (0, .5, 1))
    assert np.abs(full - zero).mean() > 20
    assert np.abs(half - (zero + full) / 2).max() <= 1
    if kind == 'mirror_split':
        np.testing.assert_array_equal(full, full[:, ::-1])
    else:
        np.testing.assert_array_equal(full, 255 - zero)


@pytest.mark.parametrize('placement', ['clip', 'fx'])
def test_negative_five_views_and_undo(ed, placement, tmp_path):
    clear_realtime_caches()
    p = ed.project
    original = capture_scrub_frame(p, 0)
    capture_crisp_still_frame(p, 0)
    fx = ClipEffect('id', 'negative', 1)
    if placement == 'clip':
        ed.add_effect(p.clips[0].id, fx)
    else:
        ed.add_effect_clip([fx], start=0, duration=12)
        assert not needs_composite_still(ed.project, 12)
    p = ed.project
    assert needs_composite_still(p, 0)
    # A raw frame cached before the edit must not trigger GUI-side compositing.
    assert not scrub_frame_cached(p, 0) and not crisp_still_cached(p, 0)
    snapshot = capture_final_frame_preview(p, 0)
    inspection = rgb(snapshot.rgb_bytes)
    assert np.abs(inspection - rgb(original[2])).mean() > 150
    for capture in (capture_scrub_frame, capture_crisp_still_frame):
        assert capture(p, 0)[2] == snapshot.rgb_bytes
    preview = capture_range_preview(p, 0, 12)
    try:
        assert np.abs(decode(preview.path) - inspection).mean() < 5
    finally:
        preview.close()
    engine = RenderEngine()
    try:
        output = tmp_path / 'export.mp4'
        engine.render(p, output)
        assert np.abs(decode(output) - inspection).mean() < 5
    finally:
        engine.close()
    ed.undo()
    assert not verify_final_frame_preview(snapshot, ed.project, 0)
    assert capture_scrub_frame(ed.project, 0) == original


@pytest.mark.parametrize('operation', ['mask', 'spatial_key', 'blend'])
def test_complex_picture_uses_lower_track_and_ignores_unavailable_soundtrack(ed, operation, tmp_path):
    ed.add_clip(ed.project.media[1].id, 1)
    p = ed.project
    p.media.append(Media('sound', str(tmp_path / 'missing.wav'), 'sound', 1,
                         has_video=False, has_audio=True))
    p.clips.append(Clip('audio', 'sound', 2, 0, 0, 24))
    top = p.clips[1]
    if operation == 'mask':
        top.mask = ClipMask(shape='ellipse')
    elif operation == 'spatial_key':
        top.spatial_key = SpatialKeySettings(mode='color_key', key_color='#0000ff')
    else:
        top.composite.blend_mode = 'screen'
    before = deepcopy(p)
    image = rgb(capture_final_frame_preview(p, 5).rgb_bytes)
    assert image[3, 3, 0] > 180
    if operation == 'mask':
        assert image[45, 80, 2] > 180 and image[3, 3, 2] < 60
    if operation == 'blend':
        assert image[3, 3, 2] > 180
    assert p == before


def test_fx_at_tail_does_not_extend_movie(ed):
    class Panel(EffectsPanelMixin):
        timeline = SimpleNamespace(playhead=20)
        project = ed.project
        editor = ed
        effect_kind = SimpleNamespace(currentData=lambda: 'negative')

        def edit(self, fn):
            return fn()

        def select_effect_track_clip(self, clip_id):
            self.selected = clip_id

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *a: None)

    panel = Panel()
    panel.add_effect_to_fx_track()
    fx = ed.project.effect_clips[0]
    assert fx.id == panel.selected
    assert (fx.start, fx.duration, ed.project.duration_frames) == (20, 4, 24)
    ed.undo()
    assert not ed.project.effect_clips


def test_disabled_cutout_has_no_filter_and_does_not_trigger_inference(ed):
    clip = ed.project.clips[0]
    before = capture_final_frame_preview(ed.project, 0)
    ed.add_effect(clip.id, ClipEffect('cutout', 'portrait_cutout', 1, enabled=False))
    assert not needs_composite_still(ed.project, 0)
    assert capture_final_frame_preview(ed.project, 0).yuv420p == before.yuv420p


def test_uhd_monitor_mask_and_fx_without_loosening_range_export(ed):
    from lumen.range_preview import validate_range, RangePreviewError
    p = ed.project
    p.width, p.height = 3840, 2160
    p.clips[0].mask = ClipMask(shape='ellipse')
    ed.add_effect_clip([ClipEffect('fx', 'negative', 1)], start=0, duration=1)
    p = ed.project
    with pytest.raises(RangePreviewError, match='1920'):
        validate_range(p, 0, 1)
    with pytest.raises(RangePreviewError, match='1920'):
        validate_range(p, 0, 11, monitor_still=True)
    assert validate_range(p, 0, 1, monitor_still=True) == (p.clips[0],)
    for frame in (0, 1):
        w, h, pixels = capture_scrub_frame(p, frame)
        assert (w, h) == (640, 360)
        image = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
        assert image[:8, :8].mean() > 230 if frame == 0 else image[:8, :8].mean() < 20
        assert not scrub_frame_cached(p, frame)
    w, h, pixels = capture_crisp_still_frame(p, 0)
    assert (w, h) == (3840, 2160)
    image = np.frombuffer(pixels, np.uint8).reshape(h, w, 3)
    assert image[:8, :8].mean() > 230 and image[h//2, w//2, 0] < 40


def test_complex_monitor_schedules_only_latest_picture_work(ed, monkeypatch):
    from lumen import ui_quick_monitor as monitor
    from threading import Event
    ed.add_effect_clip([ClipEffect('id', 'negative', 1)], start=0, duration=8)
    state = SimpleNamespace(project=ed.project, preview_mode='graded', timeline=SimpleNamespace(playhead=4),
                            closing=False, jobs=set())
    work = []
    fake = SimpleNamespace(window=state, active=False, closed=False, enabled=lambda: True,
                           stop=lambda **kw: None, _context=lambda: 'context',
                           _queue=lambda *args, **kw: work.append(args))
    captured = []
    sentinel = object()
    def capture(project, frame, **kwargs):
        captured.append((frame, kwargs['bypass_adjustments']))
        return sentinel
    monkeypatch.setattr(monitor.backend, 'capture_crisp_still_frame', capture)
    assert monitor.QuickMonitor.refresh_live_frame(fake, force_bypass=True)
    assert len(work) == 1 and not captured
    assert monitor._decode(ed.project, *work[0], Event()) is sentinel
    assert captured == [(4, True)]
