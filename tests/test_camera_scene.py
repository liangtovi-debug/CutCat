"""Experimental pose geometry, depth, GUI, scene roundtrip and media handoff."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import io
import json
import subprocess
from threading import Event
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen import camera_scene as core
from lumen.render import RenderCancelled
from lumen.media import ffmpeg_binary, probe
from lumen.ui_camera_scene import CameraSceneDialog
from test_ui import app, window, pump_until
from camera_scene_fixture import independent_reference, layer, negatives, positive, scene, simulate


@pytest.mark.parametrize('seed',[11,23,47])
def test_known_camera_geometry_and_textured_intersections(seed):
    report=positive(seed)
    assert report['rotation_max_deg'] < .1 and report['corner_max_px'] < 1.


def test_all_unreliable_inputs_reject_without_inventing_motion():
    failed = negatives()
    assert len(failed) == 6 and failed['rotation']['reason']=='rotation_or_negligible_parallax'
    assert failed['flat_scene']['reason']=='single_plane_dominates'


def test_two_crossing_semtransparent_layers():
    result=independent_reference(simulate(scene(11),.58,3,11)[1],
                                 [layer([1,0,0],1.3,.75),layer([0,1,0],-.9,.6)])
    assert result['both_depth_orders'] and result['max_rgb_error'] < 1e-5


def _plate():
    return core.Plate.capture(np.zeros((6,96,128,3),np.uint8),Fraction(24),0)


def _png():
    mem=io.BytesIO()
    Image.new('RGBA',(48,48),(250,30,40,180)).save(mem,format='PNG')
    return mem.getvalue()


def test_scene_keys_embedded_textures_and_source_mismatch():
    plate=_plate()
    a=core.Key(0,(0.,0.,6.),(0.,-30.,0.))
    b=core.Key(4,(2.,0.,6.),(0.,30.,0.))
    middle=core.interpolate((a,b),2)
    np.testing.assert_allclose(middle.rotation,(0.,0.,0.),atol=.0001)
    assert middle.position == (1.,0.,6.)
    edited=replace(core.initial_scene(plate),layers=(core.Layer((a,b),_png()),))
    data=core.encode_scene(plate,edited)
    assert core.decode_scene(plate,data)==edited
    assert not np.array_equal(core.render_frame(plate,edited,0),core.render_frame(plate,edited,4))
    out=replace(plate,start=1)
    with pytest.raises(ValueError,match='mismatch'):
        core.decode_scene(out,data)
    for bad in ['file:///hidden','../hidden.png','aW52YWxpZA==']:
        record=json.loads(data)
        record['layers'][0]['png']=bad
        with pytest.raises(ValueError):
            core.decode_scene(plate,json.dumps(record))


def test_cancel_and_non_overwrite(tmp_path):
    plate=_plate()
    target=tmp_path/'movie.mp4'
    cancel=Event()
    with pytest.raises(RenderCancelled,match='cancelled'):
        core.export_scene(plate,core.initial_scene(plate),target,cancel=cancel,progress=lambda _:cancel.set())
    assert not list(tmp_path.iterdir())
    target.write_bytes(b'keep')
    with pytest.raises(ValueError):
        core.export_scene(plate,core.initial_scene(plate),target)
    assert target.read_bytes()==b'keep'


def test_real_camera_tool_load_solve_refusal_save_render_import_and_undo(window,app,tmp_path,monkeypatch):
    path=tmp_path / 'source.mp4'
    subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-n','-f','lavfi','-i',
                    'color=c=black:s=320x180:r=30:d=0.5','-c:v','libx264','-pix_fmt','yuv420p',str(path)],
                   timeout=30,check=True)
    window.editor.add_media(probe(path))
    window.refresh()
    window.bin.setCurrentRow(0)
    window.camera_scene_action.trigger()
    d=window.findChild(CameraSceneDialog)
    assert d is not None
    d.count.setValue(8)
    d.read.click()
    pump_until(app,lambda: not window.jobs,15)
    assert d.scene and d.render_button.isEnabled()
    tex=tmp_path/'texture.png'
    tex.write_bytes(_png())
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *_:(str(tex),''))
    d.texture_button.click()
    d.frame.setValue(6)
    d.fields[0].setValue(1.5)
    d.fields[4].setValue(20.)
    assert [k.frame for k in d.keys()]==[0,6]
    d.plus.click()
    d.fields[7].setValue(.25)
    d.target.setCurrentIndex(0)
    d.fields[0].setValue(-.25)
    before=d.scene
    d.calibrated.setChecked(True)
    monkeypatch.setattr('lumen.ui_camera_scene.QMessageBox.question',
                        lambda *a: QMessageBox.StandardButton.Yes)
    d.solve.click()
    pump_until(app,lambda: not window.jobs,15)
    assert d.scene==before and 'insufficient_features' in d.status.text()
    settings=tmp_path/'settings.camera.json'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_:(str(settings),''))
    d.save_description()
    assert settings.exists() and core.decode_scene(d.plate,settings.read_bytes())==before
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *_:(str(settings),''))
    d.open_description()
    assert d.scene == before
    target=tmp_path/'composite.mp4'
    monkeypatch.setattr(QFileDialog,'getSaveFileName',lambda *_:(str(target),''))
    d.render_button.click()
    pump_until(app,lambda:not window.jobs,20)
    assert target.is_file(),d.status.text()
    assert not window.test_warnings and len(window.project.media)==2
    output=window.project.media[-1]
    assert output.path==str(target) and output.has_video and not output.has_audio
    decoded=core.decode_plate(output,window.project.fps,0,8)
    assert decoded.frames.mean()>1
    assert np.abs(decoded.frames[0].astype(float)-decoded.frames[-1]).mean()>1
    d.close()
    window.undo()
    assert len(window.project.media)==1 and target.exists()
