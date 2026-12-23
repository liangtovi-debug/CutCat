"""Optional OCIO reference execution, raw HDR source samples and SDR boundaries."""
from pathlib import Path
import subprocess
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog
from lumen import ocio_lut as lut
from lumen.color import apply_lut, load_cube
from lumen.media import ffmpeg_binary, probe
from lumen.model import Editor, Project
from lumen.ui_ocio_lut import OcioDialog
from scripts.build_app import ocio_bundle_args
from test_ui import window, app, pump_until


@pytest.fixture
def config():
    pytest.importorskip('PyOpenColorIO', minversion='2.6.0')
    return lut.ColorConfig()


def test_packaging_is_opt_in_and_checks_wheel_digest(monkeypatch, tmp_path):
    monkeypatch.delenv('CUTCAT_BUNDLE_OCIO', raising=False)
    assert ocio_bundle_args(tmp_path,'win32') == ['--exclude-module', 'PyOpenColorIO']
    monkeypatch.setenv('CUTCAT_BUNDLE_OCIO','1')
    monkeypatch.setenv('CUTCAT_OCIO_SITE', str(tmp_path))
    (tmp_path/'PyOpenColorIO').mkdir()
    (tmp_path/'PyOpenColorIO/__init__.py').write_text('raise RuntimeError')
    with pytest.raises(ValueError, match='Unexpected optional OCIO'):
        ocio_bundle_args(tmp_path/'staging','win32')


def test_optional_module_failure_is_clear_and_leaves_project_unchanged(monkeypatch, window, app):
    monkeypatch.setenv('OCIO_PYTHON_LOAD_DLLS_FROM_PATH', '1')
    window.ocio_lut_action.trigger()
    dialog = window.findChild(OcioDialog)
    try:
        assert 'OpenColorIO' in dialog.status.text()
        assert not dialog.browse.isEnabled() and not dialog.export.isEnabled()
        assert not window.editor.can_undo
    finally:
        dialog.close()


def test_studio_formula_and_display_lut_pixels(config, tmp_path):
    check = lut.runtime_smoke()
    assert check['linear_to_rec709_max_error'] < .001 and not check['hdr_delivery']
    spec = lut.Transform('S-Log3 S-Gamut3.Cine', lut.SDR_DISPLAY, lut.SDR_VIEW)
    destination = tmp_path/'view.cube'
    lut.export_cube(config,spec,destination,33)
    cube = load_cube(destination)
    samples = np.random.default_rng(112).uniform(.2,.7,(512,3)).astype(np.float32)
    direct = lut.transform_rgb(config.processor(spec), samples)
    table = apply_lut(samples,cube)
    assert np.mean(np.abs(table-direct)) < .01
    assert np.mean(np.abs(table-samples)) > .05
    with pytest.raises(lut.OcioError,match='already exists'):
        lut.export_cube(config,spec,destination,17)
    event = Event()
    event.set()
    with pytest.raises(InterruptedError):
        lut.export_cube(config,spec,tmp_path/'canceled.cube',33,event)
    assert not (tmp_path/'canceled.cube').exists()


def test_self_contained_config_read_once_and_no_external_transform(config, tmp_path):
    path = tmp_path/'custom.ocio'
    path.write_text(config.config.serialize(), encoding='utf8')
    snapshot = lut.ColorConfig(path)
    assert config.spaces == snapshot.spaces
    path.write_text('ocio_profile_version: 2\nfoo: !<FileTransform> {src: external.cube}', encoding='utf8')
    assert snapshot.processor(lut.Transform('ACEScg','Camera Rec.709'))
    with pytest.raises(lut.OcioError):
        lut.ColorConfig(path)
    with pytest.raises(lut.OcioError):
        snapshot.processor(lut.Transform('missing','Camera Rec.709'))


@pytest.mark.parametrize('transfer,space',[('smpte2084','Rec.2100-PQ - Display'),
                                            ('arib-std-b67','Rec.2100-HLG - Display')])
def test_known_ten_bit_signal_sampled_before_tone_mapping(config, tmp_path, transfer, space):
    # 10-bit limited-range Y=502 is exactly code 0.5. The raw code must
    # arrive before any SDR tone map, no matter which input curve is tagged.
    path = tmp_path/'signal.mkv'
    frame = np.full((3,64,64),512,dtype='<u2')
    frame[0] = 502
    tags = ['-color_range','tv','-colorspace','bt2020nc','-color_primaries','bt2020','-color_trc',transfer]
    subprocess.run([ffmpeg_binary(), '-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','yuv444p10le',
                    '-s','64x64','-r','24',*tags,'-i','pipe:0','-c:v','ffv1',*tags,str(path)],
                   input=frame.tobytes()*3,timeout=30,check=True)
    media = probe(path)
    assert media.color_transfer == transfer and media.color_primaries == 'bt2020'
    values = lut.sample_source(path, 0, Event())
    center = values[100,200,:]
    np.testing.assert_allclose(center,.5,atol=.001)
    transform = lut.Transform(space, lut.SDR_DISPLAY, lut.SDR_VIEW)
    reported = lut.transform_rgb(config.processor(transform),center)
    cube = lut._load_cube(lut.bake_cube(config, transform, 17))
    np.testing.assert_allclose(apply_lut(center,cube),reported,atol=.002)
    assert np.max(np.abs(center-reported)) > .04


def test_offscreen_chooser_exports_real_cube(window,app,monkeypatch,tmp_path,config):
    window.ocio_lut_action.trigger()
    dialog = window.findChild(OcioDialog)
    try:
        before = window.project.to_dict()
        assert dialog.export.isEnabled() and not dialog.sample.isEnabled()
        dialog.source_space.setCurrentText('Linear Rec.709 (sRGB)')
        dialog.target.setCurrentText('Camera Rec.709')
        dialog.size_choice.setCurrentIndex(0)
        dest = tmp_path/'chosen.cube'
        monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_: (str(dest),''))
        dialog.export.click()
        pump_until(app, lambda: not window.jobs, 20)
        assert not window.test_warnings and load_cube(dest).table.shape == (17,17,17,3)
        assert before == window.project.to_dict()
    finally:
        dialog.close()
