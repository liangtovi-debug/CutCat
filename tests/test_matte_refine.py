"""Matte editing with real decoded/exported frames and time-bounded brush strokes."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import subprocess

import numpy as np
import pytest
from PySide6.QtCore import Qt, QPoint
from PySide6.QtTest import QTest

from lumen import foreground_matting as modnet, matte_refine as refine
from lumen.alpha_webm import export_portrait_webm
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.media import ffmpeg_binary, probe
from lumen.model import ClipEffect, Clip, Editor, Media, Project
from lumen.range_preview import capture_range_preview
from lumen.render import RenderEngine
from lumen.timing import ClipTimeMap
from test_ui import app, window, pump_until


def template():
    return Clip('v','src',0,2,1,6,effects=[ClipEffect('e','portrait_cutout',1.)])


def test_expand_shrink_soften_and_despill_leave_original_matte_intact():
    alpha = np.zeros((72,96),np.float32)
    alpha[:,48:] = 1.
    alpha.setflags(write=False)
    before = alpha.copy()
    eroded = refine.refine_alpha(alpha,dict(refine.defaults(),edge=-3),0)
    dilated = refine.refine_alpha(alpha,dict(refine.defaults(),edge=3),0)
    assert eroded[25,50]==0 and eroded[25,51]==1
    assert dilated[25,44]==0 and dilated[25,45]==1
    soft = refine.refine_alpha(alpha,dict(refine.defaults(),softness=2.),0)
    assert 0 < soft[25,47] < soft[25,48] < 1
    rgb = np.full((72,96,3),[1000,50000,1000],np.uint16)
    rgb[:,48:]=[32000,39000,32000]
    raw = rgb.copy()
    refine.despill_rgb16(rgb,soft,.85)
    assert rgb[30,48,1] < raw[30,48,1]
    assert np.array_equal(rgb[:,:12],raw[:,:12]) and np.array_equal(rgb[:,-12:],raw[:,-12:])
    assert np.array_equal(alpha,before)


def test_strokes_follow_source_on_split_and_retime():
    c = template()
    data = dict(refine.defaults(),strokes=[refine.make_stroke(c,2,5,True,.1,[[.5,.5]])])
    split = replace(c,source_in=4,duration=3)
    local=refine.local_settings(data,split)['strokes'][0]
    assert (local['first'],local['end']) == (0,2)
    slow=replace(c,time_map=ClipTimeMap(1,7,Fraction(1,2)),duration=12)
    local=refine.local_settings(data,slow)['strokes'][0]
    assert (local['first'],local['end']) == (4,10)


@pytest.mark.parametrize('change',[
    {'edge':33},{'softness':-1.},{'despill':float('nan')},{'strokes':[{}]},
    {'strokes':[{'first':'1e300','end':'2','keep':True,'radius':.1,'points':[[0.,0.]]}]},
])
def test_invalid_refinement_is_atomic_and_legacy_payload_unchanged(change):
    e=Editor(Project(media=[Media('src','src.mov','src',5.,96,64)],clips=[template()]))
    before=e.project.to_dict()
    assert 'matte' not in before['clips'][0]['effects'][0]
    with pytest.raises(ValueError):
        e.refine_cutout('v','e',dict(refine.defaults(),**change))
    assert e.project.to_dict()==before and not e.can_undo
    e.refine_cutout('v','e',dict(refine.defaults(),edge=-4))
    assert Project.from_dict(e.project.to_dict())==e.project
    e.refine_cutout('v','e',refine.defaults())
    assert e.project.to_dict()==before


@pytest.fixture
def matte_project(tmp_path,monkeypatch):
    files=[]
    for color in ('blue','red'):
        path=tmp_path/f'{color}.mp4'
        subprocess.run([ffmpeg_binary(),'-v','error','-nostdin','-f','lavfi','-i',
                        f'color=c={color}:s=96x64:r=12:d=1','-c:v','libx264','-pix_fmt','yuv420p',
                        '-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
                        str(path)],check=True,timeout=15)
        files.append(probe(path))
    def half(rgb,**kwargs):
        alpha=np.zeros(rgb.shape[:2],np.float32)
        alpha[:,48:]=1.
        return alpha
    monkeypatch.setattr(modnet,'portrait_matte_rgb_u8',half)
    return Project(width=96,height=64,fps_num=12,media=files,
                   clips=[Clip('bg',files[0].id,0,0,0,8),replace(template(),media_id=files[1].id,track=1)])


def decode(path,webm=False):
    raw=subprocess.check_output([ffmpeg_binary(),'-nostdin','-v','error',
                                 *(['-c:v','libvpx-vp9'] if webm else []),'-i',str(path),
                                 '-an','-pix_fmt','rgba','-f','rawvideo','pipe:1'],timeout=20)
    return np.frombuffer(raw,np.uint8).reshape(-1,64,96,4)


def test_real_editor_paint_undo_reload_range_and_transparent_webm(matte_project,window,app,tmp_path):
    w=window
    w.editor=Editor(matte_project)
    w.refresh()
    w.select_clip('v')
    w.select_clip_effect('e')
    w.seek_frame(4)
    w.side_tabs.setCurrentWidget(w.clip_effects_panel)
    w.show()
    app.processEvents()
    assert w.cutout_refine_button.isVisible() and w.cutout_refine_button.isEnabled()
    before=w.project.to_dict()
    w.cutout_refine_button.click()
    d=w.matte_dialog
    pump_until(app,lambda:not w.jobs,timeout=14)
    assert d._frame==2 and d.canvas.isEnabled(),d.note.text()
    d.radius.setValue(9)
    d.view.setCurrentIndex(1)
    d._render()
    assert d.canvas.image.pixelColor(24,32).red()==0
    d.scope.setCurrentIndex(2)
    d.first.setValue(2)
    d.last.setValue(3)
    r=d.canvas.picture_rect()
    for tool,ratio in ((0,.25),(1,.75)):
        d.tool.setCurrentIndex(tool)
        pos=QPoint(round(r.left()+ratio*r.width()),round(r.center().y()))
        QTest.mouseClick(d.canvas,Qt.LeftButton,pos=pos)
    d._render()
    assert d.canvas.image.pixelColor(24,32).red()==255
    assert d.canvas.image.pixelColor(72,32).red()==0
    assert w.project.to_dict()==before
    d.apply.click()
    assert w.matte_dialog is None and len(w.editor._undo)==1
    corrected=w.project.to_dict()
    assert len(corrected['clips'][1]['effects'][0]['matte']['strokes'])==2
    w.undo()
    assert w.project.to_dict()==before
    w.redo()
    assert w.project.to_dict()==corrected
    path=tmp_path/'brush.lumen'
    w.project.save(path)
    p=Project.load(path)
    assert p.to_dict()==corrected
    engine=RenderEngine()
    try:
        mp4=decode(engine.render(p,tmp_path/'out.mp4'))
        preview=decode(engine.preview(p))
        snap=capture_range_preview(p,3,7)
        try:
            ranged=decode(snap.path)
        finally:
            snap.close()
        still=capture_final_frame_preview(p,4)
        frame=np.frombuffer(still.rgb_bytes,np.uint8).reshape(64,96,3)
        for a in (mp4[3:7],preview[3:7],ranged):
            assert np.all((a[:,32,24,0]>180)==[False,True,True,False])
            assert np.all((a[:,32,72,2]>180)==[False,True,True,False])
        assert frame[32,24,0]>180 and frame[32,72,2]>180
        webm=decode(export_portrait_webm(p,'v',tmp_path/'portrait.webm'),True)
        np.testing.assert_array_equal(webm[:,32,24,3],[0,0,255,255,0,0])
        np.testing.assert_array_equal(webm[:,32,72,3],[255,255,0,0,255,255])
    finally:
        engine.close()


def test_cancel_and_stale_results_do_not_change_the_project(matte_project,window,app):
    w=window
    w.editor=Editor(matte_project)
    w.refresh()
    w.select_clip('v')
    w.select_clip_effect('e')
    original=w.project.to_dict()
    d=w._refine_cutout()
    d.reject()
    pump_until(app,lambda:not w.jobs,timeout=14)
    assert w.project.to_dict()==original and not w.editor.can_undo
    d=w._refine_cutout()
    pump_until(app,lambda:not w.jobs,timeout=14)
    d.edge.setValue(3)
    w.editor.update_clip('bg',gain_db=-3.)
    d.commit()
    assert not d.apply.isEnabled()
    assert w.project.to_dict()['clips'][1]==original['clips'][1]
    d.reject()
