"""Frozen self-test must prove picture precision on both actual HEVC paths."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

from lumen import color_pipeline_smoke as smoke


@pytest.mark.parametrize('flag', [None, '0', 'true', '01', '1 ', 'yes'])
def test_other_values_do_not_select_main10(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv('CUTCAT_REQUIRE_MAIN10_SMOKE', raising=False)
    else:
        monkeypatch.setenv('CUTCAT_REQUIRE_MAIN10_SMOKE', flag)
    # No projects, files, or codecs are needed outside explicit acceptance.
    assert smoke._optional_main10_checks(None, None, None, None, None) == {}


def test_explicit_main10_is_not_optional_on_render_error(monkeypatch, tmp_path):
    class Failed:
        def render(self, project, path, *, export_profile):
            raise RuntimeError('hardware cannot encode')

    monkeypatch.setenv('CUTCAT_REQUIRE_MAIN10_SMOKE', '1')
    with pytest.raises(RuntimeError, match='hardware cannot encode'):
        smoke._optional_main10_checks(Failed(), tmp_path, None, None, 3)


@pytest.mark.parametrize('corrupt', ['fake-10-bit', 'one-frame', 'control', 'ramp'])
def test_main10_precision_rejects_bad_pixels_even_with_correct_tags(corrupt):
    planes = np.broadcast_to(np.arange(1024, dtype='<u2'), (3, 160, 1024)).copy()
    planes[:, 48:96] = 502
    planes[:, 48:96, 512:] = 505
    coarse = planes.copy()
    coarse[:, 48:96] = 502
    if corrupt == 'fake-10-bit':
        planes[:] = coarse
    elif corrupt == 'one-frame':
        planes[2] = coarse[2]
    elif corrupt == 'control':
        coarse[0] = planes[0]
    else:
        planes[0, 16] = 128
    with pytest.raises(RuntimeError, match='Main 10'):
        smoke._main10_precision(planes, coarse)


@pytest.mark.skipif(sys.platform != 'darwin' or os.environ.get('CUTCAT_REQUIRE_MAIN10_SMOKE') != '1',
                    reason='requires explicit Mac hardware and software acceptance')
def test_main10_both_delivery_paths_on_this_mac(tmp_path):
    from PySide6.QtWidgets import QApplication
    from lumen.model import CaptionStyle
    from lumen.render import RenderEngine

    app = QApplication.instance() or QApplication([])
    style = CaptionStyle(font_family='Noto Sans CJK SC', font_directory=os.environ['LUMEN_TEST_CJK_FONT_DIR'])
    engine = RenderEngine(timeout=60)
    try:
        result = smoke._highbit_checks(engine, tmp_path, style)
    finally:
        engine.close()
    assert result['qt_platform'] == app.platformName()
    assert app and result['metadata']['pix_fmt'] == 'yuv422p10le'
    assert result['source_unchanged'] and result['distinct_ramp_luma_codes'] > 650
    records = result['hevc_main10']
    assert set(records) == {'hevc_main10_vt', 'hevc_main10_sw'}
    assert len({item[k]['rendered_file'] for item in records.values()
                for k in ('full_precision', 'eight_bit_control')}) == 4
    for key, item in records.items():
        for kind in ('full_precision', 'eight_bit_control'):
            proof = item[kind]
            assert proof['frames'] == 3 and proof['metadata']['profile'] == 'Main 10'
            assert proof['metadata']['pix_fmt'] == 'yuv420p10le'
            assert hashlib.sha256((tmp_path / proof['rendered_file']).read_bytes()).hexdigest() == proof['sha256']
        assert min(item['distinct_ramp_luma_codes']) > 300
        assert min(item['sub_eight_bit_patch_delta']) >= 1.5
        assert max(map(abs, item['eight_bit_negative_control_patch_delta'])) <= .5
        print(key, json.dumps(item, sort_keys=True))


@pytest.mark.parametrize('change', ['profile', 'range', 'matrix', 'frame-depth', 'frame-count', 'decode-error'])
def test_main10_stream_and_each_native_frame_required_before_unpack(monkeypatch, tmp_path, change):
    from types import SimpleNamespace
    from lumen import media

    picture = dict(width=1024, height=160, pix_fmt='yuv420p10le', color_range='tv',
                   color_space='bt709', color_transfer='bt709', color_primaries='bt709')
    stream = dict(picture, codec_name='hevc', profile='Main 10', codec_tag_string='hvc1',
                  avg_frame_rate='24/1', nb_frames='3')
    frames = [picture.copy() for _ in range(3)]
    if change == 'profile':
        stream['profile'] = 'Main'
    elif change == 'range':
        stream['color_range'] = 'pc'
    elif change == 'matrix':
        frames[2]['color_space'] = 'bt2020nc'
    elif change == 'frame-depth':
        frames[1]['pix_fmt'] = 'yuv420p'
    elif change == 'frame-count':
        frames.pop()
    result = SimpleNamespace(stdout=json.dumps(dict(streams=[stream], frames=frames)),
                             stderr='decoding failed' if change == 'decode-error' else '')
    monkeypatch.setattr(media, 'ffprobe_binary', lambda: 'ffprobe')
    monkeypatch.setattr(smoke.subprocess, 'run', lambda *a, **k: result)
    monkeypatch.setattr(smoke, '_ff', lambda *a: pytest.fail('must not upconvert to validate'))
    with pytest.raises(RuntimeError, match='Main 10'):
        smoke._main10_delivery(tmp_path / 'fixture.mp4', 3)
