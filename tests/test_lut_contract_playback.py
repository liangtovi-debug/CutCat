"""Scrub and paused stills must never silently replace a rejected look with raw RGB."""
import subprocess

import pytest

from lumen import source_playback as playback
from lumen.final_frame_preview import (
    FinalFramePreviewError, capture_final_frame_preview, verify_final_frame_preview,
)
from lumen.lut_contract import LUTDomainError
from lumen.media import ffmpeg_available, ffmpeg_binary
from test_lut_contract_cache import _replace, _timeline


pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')
captures = (playback.capture_scrub_frame, playback.capture_crisp_still_frame)


def _assert_gray(picture, expected):
    width, height, rgb = picture
    assert len(rgb) == width * height * 3
    low, high = min(rgb), max(rgb)
    assert (low, high) == (expected, expected)


def _assert_layer_display(picture, level):
    # The layer graph crosses a TV-range 8-bit YUV boundary before display.
    # Author that signal directly at exact RGB8 knots and decode independently.
    width, height, rgb = picture
    count = width * height
    yuv = bytes([round(16 + 219 * level)]) * count + bytes([128]) * (count // 2)
    reference = subprocess.check_output([
        ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv420p',
        '-s', f'{width}x{height}', '-color_range', 'tv', '-colorspace', 'bt709', '-i', 'pipe:0',
        '-vf', 'scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24',
        '-frames:v', '1', '-threads:v', '1', '-f', 'rawvideo', 'pipe:1',
    ], input=yuv, timeout=10)
    assert len(reference) == count * 3
    matches = rgb == reference
    assert matches, (min(rgb), max(rgb), min(reference), max(reference))


@pytest.mark.parametrize('capture,cached', [
    (captures[0], playback.scrub_frame_cached),
    (captures[1], playback.crisp_still_cached),
])
def test_raw_cache_rechecks_replaced_look_without_swallowing_domain_error(tmp_path, capture, cached):
    cube = tmp_path / 'look.cube'
    _replace(cube)
    project, _ = _timeline(tmp_path, cube, layer=False, nested=False)
    _assert_gray(capture(project, 0), 64)
    assert cached(project, 0)
    raw = capture(project, 0, bypass_adjustments=True)
    _replace(cube, camera=True)
    with pytest.raises(LUTDomainError, match=r'Rec\.709'):
        capture(project, 0)
    assert capture(project, 0, bypass_adjustments=True) == raw
    _replace(cube, level='.75')
    _assert_gray(capture(project, 0), 191)
    cube.unlink()
    # Preserve the pre-existing quick preview fallback for ordinary I/O failures.
    assert capture(project, 0) == raw


@pytest.mark.parametrize('capture', captures)
def test_layer_lut_requires_the_real_composite_even_for_reduced_scrub(tmp_path, capture):
    cube = tmp_path / 'layer.cube'
    _replace(cube, level='.20')
    project, _ = _timeline(tmp_path, cube, layer=True, nested=False)
    project.width, project.height = 800, 600
    _assert_layer_display(capture(project, 0), .20)
    _replace(cube, camera=True, level='.20')
    with pytest.raises(FinalFramePreviewError, match=r'Rec\.709'):
        capture(project, 0)
    _replace(cube, level='.80')
    _assert_layer_display(capture(project, 0), .80)


def test_final_frame_identity_includes_only_current_active_layer_luts(tmp_path):
    cube = tmp_path / 'layer.cube'
    _replace(cube)
    project, _ = _timeline(tmp_path, cube, layer=True, nested=False)
    layer, = project.effect_clips
    layer.duration = 1
    first = capture_final_frame_preview(project, 0)
    assert verify_final_frame_preview(first, project, 0)
    _replace(cube, camera=True)
    current = verify_final_frame_preview(first, project, 0)
    assert not current
    with pytest.raises(FinalFramePreviewError, match=r'Rec\.709'):
        capture_final_frame_preview(project, 0)
    cube.unlink()
    assert not playback.needs_composite_still(project, 1)
    later = capture_final_frame_preview(project, 1)
    for enabled, grade_on, strength in [(False, True, 1), (True, False, 1), (True, True, 0)]:
        layer.enabled, layer.grade.enabled, layer.grade.lut_strength = enabled, grade_on, strength
        assert not playback.needs_composite_still(project, 0)
        assert capture_final_frame_preview(project, 0).rgb_bytes == later.rgb_bytes


def test_range_preview_revalidates_adjustment_lut(tmp_path):
    from lumen.range_preview import capture_range_preview, verify_range_preview, RangePreviewError
    cube = tmp_path / 'range.cube'
    _replace(cube)
    project, _ = _timeline(tmp_path, cube, layer=True, nested=False)
    snapshot = capture_range_preview(project, 0, 2)
    try:
        assert verify_range_preview(snapshot, project)
        _replace(cube, camera=True)
        assert not verify_range_preview(snapshot, project)
        with pytest.raises(RangePreviewError, match='Rec.709'):
            capture_range_preview(project, 0, 2)
    finally:
        snapshot.close()
