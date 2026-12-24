"""Negative controls for the MP4 publishing boundary. No device required for policy tests."""
from contextlib import closing
from fractions import Fraction
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from lumen import color_output as output
from lumen import main10
from lumen.model import Project
from lumen.render import RenderEngine, RenderError, RenderCancelled


def result():
    pixels = dict(width=256, height=128, pix_fmt='yuv420p10le', color_range='tv',
                  color_space='bt709', color_transfer='bt709', color_primaries='bt709')
    return {'streams': [dict(pixels, codec_type='video', codec_name='hevc', codec_tag_string='hvc1',
                             profile='Main 10', nb_frames='3'),
                        dict(codec_type='audio', codec_name='aac', sample_rate='48000')],
            'frames': [dict(pixels, media_type='video') for _ in range(3)]}


@pytest.mark.parametrize('section,index,field,bad', [
    ('streams', 0, 'codec_name', 'h264'), ('streams', 0, 'codec_tag_string', 'hev1'),
    ('streams', 0, 'profile', 'Main'), ('streams', 0, 'nb_frames', '2'),
    ('streams', 0, 'pix_fmt', 'yuv420p'), ('streams', 0, 'color_range', 'pc'),
    ('streams', 0, 'color_transfer', 'smpte2084'), ('streams', 0, 'width', 128),
    ('streams', 0, 'color_primaries', 'bt2020'), ('streams', 1, 'codec_name', 'pcm'),
    ('streams', 1, 'sample_rate', '44100'), ('frames', 0, 'color_space', 'bt2020nc'),
    ('frames', 1, 'pix_fmt', 'yuv420p'), ('frames', 2, 'height', 126),
    ('frames', 2, 'color_transfer', 'unknown'), ('frames', 1, 'color_range', 'pc'),
])
def test_invalid_or_missing_evidence(section, index, field, bad):
    data = result()
    assert main10.valid_result(data, (256, 128), 3, audio=True)
    item = data[section][index]
    item[field] = bad
    assert not main10.valid_result(data, (256, 128), 3, audio=True)
    del item[field]
    assert not main10.valid_result(data, (256, 128), 3, audio=True)


@pytest.mark.parametrize('bad', [None, [], {}, ['frames'], {'streams': None}, dict(result(), frames=[]),
                                 dict(result(), frames=[{'media_type': 'audio'}]), dict(result(), streams=[None])])
def test_no_evidence_no_main10(bad):
    assert not main10.valid_result(bad, (256, 128), 3, audio=True)


@pytest.mark.parametrize('profile', ['hevc_main10_vt', 'hevc_main10_sw'])
def test_no_ambiguous_bitrate_rate_size_or_low_bit_compound(profile):
    project = Project()
    selected = output.validate_export_profile(project, profile)
    assert selected.suffixes == ('.mp4',) and selected.high_bit and selected.pixel_format == 'yuv420p10le'
    assert output.validate_export_profile(project) is output.H264_8BIT
    assert output.validate_export_profile(project, output.PRORES_10BIT.key) is output.PRORES_10BIT
    for size in [(32, 33), (32, 30), (3840, 2162), (7680, 4320)]:
        with pytest.raises(ValueError):
            output.validate_export_profile(project, profile, output_size=size)
        with pytest.raises(ValueError, match='Main 10 requires even'):
            output.validate_export_profile(Project(width=size[0], height=size[1]), profile)
    with pytest.raises(ValueError, match='bitrate'):
        output.validate_video_bitrate(profile, 1500)
    for invalid in (0, -1, Fraction(60001, 1000)):
        with pytest.raises(ValueError, match='60 fps'):
            output.validate_main10_rate(invalid)
    project.media = [SimpleNamespace(id='c', compound_id='nested')]
    assert output.validate_export_profile(project, profile) is selected  # Library-only record.
    project.clips = [SimpleNamespace(media_id='c')]
    with pytest.raises(ValueError, match='8-bit compound'):
        output.validate_export_profile(project, profile)


@pytest.mark.parametrize('profile', ['hevc_main10_vt', 'hevc_main10_sw'])
def test_refuse_unsupported_settings_before_encode(tmp_path, monkeypatch, profile):
    project = Project()
    dest = tmp_path / 'out.mp4'
    monkeypatch.setattr(output, 'detect_main10_encoder', lambda *a, **kw: pytest.fail('unexpected probe'))
    with closing(RenderEngine()) as engine:
        for options, reason in [({'optical_flow': True, 'output_rate': Fraction(60)}, 'Optical flow'),
                                ({'video_bitrate_kbps': 1500}, 'bitrate'), ({'preview': True}, 'export only'),
                                ({'frame_window': (0, 0)}, 'range')]:
            with pytest.raises(RenderError, match=reason):
                engine.render(project, dest, export_profile=profile, **options)
        with pytest.raises(RenderError, match='mp4'):
            engine.render(project, dest.with_suffix('.mov'), export_profile=profile)
    assert not list(tmp_path.iterdir())


def test_platform_and_cancellation_guard(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(output, 'sys', SimpleNamespace(platform='linux'))
        assert output.detect_main10_encoder('unused') is None
        assert output.detect_main10_encoder('unused', software=True) is None

    def cancel():
        raise RenderCancelled('cancelled')

    with pytest.raises(RenderCancelled):
        main10.probe_encoder('unused', software=False, check_cancel=cancel)


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS encoder path')
@pytest.mark.parametrize('profile', ['hevc_main10_vt', 'hevc_main10_sw'])
def test_no_silent_encoder_change_or_publication_on_bad_verification(tmp_path, monkeypatch, profile):
    from test_color_source_render import rgb_source, project
    p = project(rgb_source(tmp_path, np.full((48, 64, 3), 30000, dtype=np.uint16)))
    dest = tmp_path / 'out.mp4'
    initial = set(tmp_path.iterdir())
    with closing(RenderEngine()) as engine:
        with monkeypatch.context() as patch:
            patch.setattr(output, 'detect_main10_encoder', lambda *a, **kw: 'hevc_nvenc')
            with pytest.raises(RenderError, match='requires a verified'):
                engine.render(p, dest, export_profile=profile)
        real = main10.verified
        checked = []

        def reject(path, size, count, *, audio, **kwargs):
            assert real(path, size, count, audio=audio, **kwargs)
            if audio:
                checked.append(count)
                return False
            return True

        monkeypatch.setattr(main10, 'verified', reject)
        with pytest.raises(RenderError, match='verification failed'):
            engine.render(p, dest, export_profile=profile)
        assert checked == [1]
        assert set(tmp_path.iterdir()) == initial and not dest.exists()


@pytest.mark.parametrize('malformed', [None, {}, 7, {'media_type': 'unknown'}])
def test_bad_frame_cannot_hide_among_valid_frames(malformed):
    data = result()
    data['frames'].insert(1, malformed)
    assert not main10.valid_result(data, (256, 128), 3, audio=True)


@pytest.mark.parametrize('video_ticks,audio_ticks', [(1600, 1600), (1601, 1600), (1600, 1599)])
def test_main10_exact_clocks_and_probe_cancellation(monkeypatch, video_ticks, audio_ticks):
    import json
    from lumen.export_timing import ExportTiming
    from lumen.model import Clip

    p = Project(fps_num=30, fps_den=1, clips=[Clip('a', 'm', 0, 0, 0, 1)])
    streams = [dict(codec_type='video', nb_frames=1, avg_frame_rate='30', start_pts=0,
                    time_base='1/48000', duration_ts=video_ticks),
               dict(codec_type='audio', start_pts=0, time_base='1/48000', sample_rate=48000,
                    duration_ts=audio_ticks)]

    def probe(args, *, check_cancel, **kwargs):
        check_cancel()
        assert args[args.index('-protocol_whitelist') + 1] == 'file,pipe'
        return SimpleNamespace(stdout=json.dumps(dict(streams=streams)), stderr=b'')

    def cancel():
        raise RenderCancelled('cancelled')

    monkeypatch.setattr(main10.proc, 'run_cancellable', probe)
    with closing(RenderEngine()) as engine:
        args = ('unused.mp4', p, ExportTiming())
        if video_ticks == audio_ticks == 1600:
            engine._verify_delivery_timing(*args, exact=True, check_cancel=lambda: None)
        else:
            with pytest.raises(RenderError, match='frame rate and audio duration'):
                engine._verify_delivery_timing(*args, exact=True, check_cancel=lambda: None)
        with pytest.raises(RenderCancelled):
            engine._verify_delivery_timing(*args, exact=True, check_cancel=cancel)
        with pytest.raises(RenderCancelled):
            engine._verify_delivery_size('unused.mp4', (256, 128), check_cancel=cancel)
