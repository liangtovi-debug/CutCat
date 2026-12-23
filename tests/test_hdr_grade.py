from copy import deepcopy
import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog
from lumen.hdr_grade import build_transform, HDRGrade
from lumen.hdr_cut import export_hdr_cut
from lumen.model import Editor
from lumen.ui_hdr_grade import HDRGradeDialog
from test_hdr_cut import _source, _raw
from test_ui import app, window, pump_until


@pytest.mark.parametrize('transfer',['arib-std-b67','smpte2084'])
def test_neutral_ocio_and_saturation_preserve_luminance(transfer):
    pytest.importorskip('PyOpenColorIO')
    levels = np.linspace(0,1,17,dtype=np.float32)
    grey = np.repeat(levels[:,None],3,axis=1)
    neutral = build_transform(HDRGrade(),transfer)
    assert np.allclose(neutral(grey),grey,atol=3e-5)
    raised = build_transform(HDRGrade(1,1),transfer)(grey)
    assert np.all(raised[1:-4] > grey[1:-4]) and raised.max() <= 1
    out = build_transform(HDRGrade(0,0),transfer)(np.array([[.4,.5,.6]],np.float32))
    assert np.ptp(out) < .0001 and .4 < out.mean() < .6


@pytest.mark.parametrize('transfer',['arib-std-b67','smpte2084'])
def test_real_graded_hdr_export_preserves_original_pcm_and_high_bit_depth(tmp_path,transfer):
    pytest.importorskip('PyOpenColorIO')
    project,_ = _source(tmp_path, transfer)
    before = deepcopy(project)
    plain = export_hdr_cut(project,tmp_path/'raw.mov')
    result = export_hdr_cut(project,tmp_path/'adjusted.mov',grade=HDRGrade(-.5,0))
    video = _raw(result,'-an','-pix_fmt','yuv420p10le','-f','rawvideo')
    decoded = np.frombuffer(video,'<u2').reshape(6,-1)
    assert np.max(np.abs(decoded[:,128*64:].astype(int)-512)) <= 2
    assert np.unique(decoded[0,:128*64]).size > 256
    assert video != _raw(plain,'-an','-pix_fmt','yuv420p10le','-f','rawvideo')
    assert _raw(result,'-vn','-f','s16le') == _raw(plain,'-vn','-f','s16le')
    assert project == before


def test_ocio_hdr_ui_writes_graded_file(window,app,tmp_path,monkeypatch):
    pytest.importorskip('PyOpenColorIO')
    project,_ = _source(tmp_path, 'smpte2084')
    window.editor = Editor(project)
    window.refresh()
    output = tmp_path / 'pq-out.mov'
    def set_values(dialog):
        dialog.exposure.setValue(.4)
        dialog.saturation.setValue(90)
        assert dialog.value() == HDRGrade(.4,.9)
        return True
    monkeypatch.setattr(HDRGradeDialog,'exec',set_values)
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *a,**k:(str(output),''))
    window.export_hdr_cut_ui(use_grade=True)
    assert window.export_job
    pump_until(app,lambda:not window.jobs,timeout=45)
    assert output.is_file()
