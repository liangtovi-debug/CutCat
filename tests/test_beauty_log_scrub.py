"""Apple Log monitor ingress uses real FFV1 samples, including on warm cache hits."""
from copy import deepcopy
from fractions import Fraction
import subprocess
from threading import Event

import numpy as np
import pytest

from lumen import color, source_playback as playback
from lumen.beauty import BeautySettings
from lumen.final_frame_preview import FinalFramePreviewError
from lumen.frame_grade_preview import capture_grade_preview_snapshot
from lumen.lut_contract import LUTDomainError
from lumen.media import ffmpeg_available, ffmpeg_binary, probe
from lumen.model import ClipEffect
from lumen.range_preview import RangePreviewCancelled, RangePreviewError
from lumen.render import RenderEngine
from lumen.source_viewer import SourceViewerError
from lumen.timing import ClipTimeMap
from test_apple_log_media import ENCODING, WIDTH, HEIGHT, _fixture, _project
from test_lut_contract_cache import _replace

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason='FFmpeg/ffprobe required')


@pytest.fixture(params=[
    (playback.capture_scrub_frame, playback.scrub_frame_cached),
    (playback.capture_crisp_still_frame, playback.crisp_still_cached),
], ids=['scrub', 'paused'])
def monitor(request):
    playback.clear_realtime_caches()
    yield request.param
    playback.clear_realtime_caches()


def _display(frame):
    return WIDTH, HEIGHT, np.rint(np.clip(frame, 0, 1) * 255).astype(np.uint8).tobytes()


def test_rgb16_only_quantized_after_grade_and_normalization(tmp_path, monitor):
    capture, cached = monitor
    path, raw = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    original = deepcopy(project)
    expected = _display(color.normalize_input(raw, ENCODING))
    assert expected != _display(color.normalize_input(np.rint(raw * 255) / 255, ENCODING))
    assert not cached(project, 0)
    assert capture(project, 0) == expected
    assert cached(project, 0)
    assert project == original
    clip = project.clips[0]
    clip.grade.exposure = .33
    clip.grade.lift = [.04, .01, -.02]
    styled = _display(color.apply_grade(raw, clip.grade))
    assert styled != expected and capture(project, 0) == styled
    assert capture(project, 0, bypass_adjustments=True) == expected
    clip.grade.enabled = False
    assert capture(project, 0) == expected
    canceled = Event()
    canceled.set()
    with pytest.raises(RangePreviewCancelled):
        capture(project, 0, cancel=canceled)


def test_assignment_and_replaced_source_are_rechecked_on_cache_hit(tmp_path, monitor):
    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    capture(project, 0)
    assert cached(project, 0)
    clip = project.clips[0]
    clip.grade.input_encoding = 'rec709'
    assert not cached(project, 0)
    with pytest.raises(ValueError, match='Apple Log'):
        capture(project, 0, bypass_adjustments=True)
    clip.grade.input_encoding = ENCODING
    project.media[0].input_encoding = 'rec709'
    with pytest.raises(ValueError, match='Apple Log'):
        capture(project, 0)
    project.media[0].input_encoding = ENCODING
    replacement, _ = _fixture(tmp_path, transfer='bt709')
    replacement.replace(path)
    assert not cached(project, 0)
    with pytest.raises(ValueError, match='Apple Log'):
        capture(project, 0)


def test_cache_never_conflates_ordinary_import_with_explicit_log(tmp_path, monitor):
    capture, cached = monitor
    path, _ = _fixture(tmp_path, 'yuv444p10le', 'tv')
    sdr = _project(probe(path))
    sdr.clips[0].grade.input_encoding = 'rec709'
    log = _project(probe(path, input_encoding=ENCODING))
    ordinary = capture(sdr, 1)
    assert not cached(log, 1)
    assert capture(log, 1) != ordinary
    assert cached(sdr, 1) and cached(log, 1)
    assert capture(sdr, 1) == ordinary
    playback.clear_realtime_caches()
    assert not cached(log, 1)


def test_cached_source_does_not_hide_failed_look_or_beauty(tmp_path, monitor):
    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    expected = capture(project, 0)
    cube = tmp_path / 'look.cube'
    _replace(cube)
    clip = project.clips[0]
    clip.grade.lut_path = str(cube)
    clip.grade.lut_strength = 1.
    assert cached(project, 0) and capture(project, 0) != expected
    _replace(cube, camera=True)
    with pytest.raises(LUTDomainError, match=r'Rec\.709'):
        capture(project, 0)
    assert capture(project, 0, bypass_adjustments=True) == expected
    clip.grade.lut_path = ''
    bad = BeautySettings(enabled=True, smooth=2.)
    with pytest.raises(ValueError, match='smooth'):
        capture(project, 0, beauty_override=bad, beauty_clip_id=clip.id)
    assert capture(project, 0, beauty_override=bad, beauty_clip_id='other') == expected


def _steps(tmp_path, codes, native=30, origin=0):
    path = tmp_path / 'steps.mkv'
    tags = ['-colorspace', 'rgb', '-color_range', 'pc', '-color_primaries', 'bt2020']
    raw = b''.join(code.to_bytes(2, 'little') * (WIDTH * HEIGHT * 3) for code in codes)
    subprocess.run([ffmpeg_binary(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gbrp16le',
                    '-s', f'{WIDTH}x{HEIGHT}', '-r', str(native), *tags, '-i', 'pipe:0',
                    '-c:v', 'ffv1', '-level', '3', '-threads', '1', *tags,
                    '-output_ts_offset', str(origin), str(path)], input=raw, check=True, timeout=10)
    return _project(probe(path, input_encoding=ENCODING))


def test_log_samples_follow_trim_speed_and_project_rate(tmp_path, monitor):
    capture, cached = monitor
    codes = [20001, 25002, 30003, 35004]
    project = _steps(tmp_path, codes)
    clip = project.clips[0]
    clip.start, clip.source_in, clip.duration = 10, 1, 6
    clip.time_map = ClipTimeMap(1, 4, Fraction(1, 2))
    for frame, code in enumerate(codes[1:]):
        expected = np.full((HEIGHT, WIDTH, 3), code / 65535, dtype=np.float32)
        first = 10 + frame * 2
        assert not cached(project, first)
        assert capture(project, first) == _display(color.normalize_input(expected, ENCODING))
        assert cached(project, first + 1)
        assert capture(project, first + 1) == capture(project, first)
    project.fps_num = 24
    assert not cached(project, 10)


def test_log_monitor_keeps_stabilization_and_indirect_input_guards(tmp_path, monitor):
    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    capture(project, 0)
    project.clips[0].stabilization.enabled = True
    with pytest.raises(RangePreviewError, match='stabilization'):
        capture(project, 0, bypass_adjustments=True)
    project.clips[0].stabilization.enabled = False
    project.clips[0].effects.append(ClipEffect('fx', 'negative', 1.))
    assert not cached(project, 0)
    with pytest.raises(FinalFramePreviewError, match='Apple Log'):
        capture(project, 0)
    project.clips[0].effects.clear()
    manifest = tmp_path / 'indirect.ffconcat'
    manifest.write_text(f'ffconcat version 1.0\nfile {path.name}\n', encoding='ascii')
    project.media[0].path = str(manifest)
    assert not cached(project, 0)
    with pytest.raises(SourceViewerError):
        capture(project, 0)


@pytest.mark.parametrize('native,rate,trim,origin', [
    (30, 24, 1, 0), (24, 30, 1, 0), (60, 24, 1, 2.25), (30, 24, 121, 2.25),
])
def test_monitor_matches_integral_trim_before_fps(tmp_path, native, rate, trim, origin):
    project = _steps(tmp_path, [20000 + 1000 * (i % 24) for i in range(180)], native, origin)
    project.fps_num = rate
    clip = project.clips[0]
    clip.start, clip.source_in, clip.duration = 7, trim, 4
    project.validate()
    engine = RenderEngine(timeout=15)
    try:
        stage = engine._graded_segment(project.media[0], clip, project, None)
        data = subprocess.check_output([ffmpeg_binary(), '-v', 'error', '-i', str(stage),
                                        '-f', 'rawvideo', '-pix_fmt', 'rgb48le', 'pipe:1'], timeout=10)
        frames = np.frombuffer(data, '<u2').reshape(-1, HEIGHT, WIDTH, 3)
        expected = np.rint(frames[:4, 0, 0, 0] / 257).astype(int).tolist()
    finally:
        engine.close()
    times = range(clip.start, clip.end)
    assert len(expected) == 4
    if trim < 5 * rate:
        assert [round(float(capture_grade_preview_snapshot(project, clip.id, t).frame[0, 0, 0]) * 255)
                for t in times] == expected
    for capture in (playback.capture_scrub_frame, playback.capture_crisp_still_frame):
        assert [capture(project, t)[2][0] for t in times] == expected


def test_monitor_separates_local_and_global_sampling_phase(tmp_path, monitor):
    capture, cached = monitor
    project = _steps(tmp_path, range(20000, 44000, 1000))
    project.fps_num = 24
    clip = project.clips[0]
    clip.source_in, clip.duration = 1, 4
    local = capture(project, 0)
    clip.time_map = ClipTimeMap(1, 3, Fraction(1, 2))
    assert not cached(project, 0)
    global_frame = capture(project, 0)
    assert global_frame != local
    assert global_frame == _display(capture_grade_preview_snapshot(project, clip.id, 0).frame)
    clip.time_map = None
    assert cached(project, 0) and capture(project, 0) == local


def test_source_replaced_during_warm_evaluation_is_never_displayed(tmp_path, monitor, monkeypatch):
    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    replacement, _ = _fixture(tmp_path, transfer='bt709')
    project = _project(probe(path, input_encoding=ENCODING))
    capture(project, 0)
    assert cached(project, 0)
    # Replace the file after real grading; no clock races and no decoder substitutes.
    original = color.apply_grade

    def replace_after_grade(*args, **kwargs):
        result = original(*args, **kwargs)
        if replacement.exists():
            replacement.replace(path)
        return result

    monkeypatch.setattr(color, 'apply_grade', replace_after_grade)
    with pytest.raises(RangePreviewError, match='changed'):
        capture(project, 0)
    assert not cached(project, 0)


def test_cancellation_after_cold_capture_starts_is_a_preview_cancel(tmp_path, monitor):
    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))

    class CancelAfterStart:
        checks = 0

        def is_set(self):
            self.checks += 1
            return self.checks >= 2

    with pytest.raises(RangePreviewCancelled):
        capture(project, 0, cancel=CancelAfterStart())
    assert not cached(project, 0)


@pytest.mark.parametrize('spatial', [False, True])
def test_log_grade_tiles_only_nonspatial_work_and_preserves_lut_order(tmp_path, monkeypatch, spatial):
    from lumen import apple_log

    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    project.width, project.height = 480, 360
    grade = project.clips[0].grade
    grade.exposure = .23
    grade.lift = [.04, .01, -.02]
    if spatial:
        cube = tmp_path / 'look.cube'
        _replace(cube)
        grade.lut_path = str(cube)
        grade.lut_before_grade = True
        grade.lut_strength = .25
        grade.qualifier.enabled = True
        grade.qualifier.hue_enabled = False
        grade.qualifier.window_shape = 'ellipse'
        grade.qualifier.matte_smoothing = .6
        grade.qualifier.exposure = .4
    original = deepcopy(grade)
    reference = capture_grade_preview_snapshot(project, project.clips[0].id, 0).frame
    expected = np.rint(np.clip(reference, 0, 1) * 255).astype(np.uint8).tobytes()
    if spatial:
        assert reference[180, 240, 0] > reference[0, 0, 0] + .05
    convert = apple_log.apple_log_to_rec709
    pixels = []

    def record(block):
        pixels.append(block.size // 3)
        return convert(block)

    monkeypatch.setattr(apple_log, 'apple_log_to_rec709', record)
    assert playback.capture_crisp_still_frame(project, 0) == (480, 360, expected)
    assert sum(pixels) == 480 * 360 and max(pixels) <= 65536
    assert grade == original


def test_log_cancellation_between_real_probe_and_decode(tmp_path, monitor, monkeypatch):
    from lumen import source_viewer

    capture, cached = monitor
    path, _ = _fixture(tmp_path)
    project = _project(probe(path, input_encoding=ENCODING))
    cancel = Event()
    probe_source = source_viewer._probe

    def cancel_after_probe(*args):
        result = probe_source(*args)
        cancel.set()
        return result

    monkeypatch.setattr(source_viewer, '_probe', cancel_after_probe)
    with pytest.raises(RangePreviewCancelled):
        capture(project, 0, cancel=cancel)
    assert not cached(project, 0)
