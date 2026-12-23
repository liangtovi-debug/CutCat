"""Regression cases using the production face masks, including overlaps."""
from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest

from lumen import beauty_brush as brush
from lumen.beauty import BeautySettings, _build_landmark_masks, apply_beauty_rgb
from test_beauty_independent_geometry import face


def picture():
    return np.full((320,420,3), (.69,.53,.4), np.float32)


def mark(person, tool, x, y, radius=.10, amount=1.):
    return dict(face=person.index, tool=tool, radius=radius, strength=amount,
                points=[brush.local_point(person,x,y)])


def paint_only(src, people, strokes, current=None, protected=None):
    mask=np.ones(src.shape[:2],np.float32)
    masks={'inner_mouth':mask,'face_neck':mask,'protected':np.zeros_like(mask)}
    if protected:
        masks.update(protected)
    return brush.paint(src,current if current is not None else src,strokes,people,mask,masks,1.)


@pytest.mark.parametrize('x,y', [(116,181),(190,170),(95,160),(150,110)])
@pytest.mark.parametrize('radius',[.005,.11])
def test_full_protect_restores_true_cheek_not_weakened_by_a_soft_mask(x,y,radius):
    person=face()
    rgb=picture()
    original=rgb.copy()
    paint=mark(person,'lighten',x,y,radius)
    protect=mark(person,'protect',x,y,radius)
    settings=BeautySettings(enabled=True,whiten=.8,cheek_fill=1.,retouch_strokes=[paint])
    assert _build_landmark_masks(*rgb.shape[:2], (person,))['face_neck'][y,x] < .95
    assert np.max(abs(apply_beauty_rgb(rgb,settings,faces=(person,))[y,x]-rgb[y,x]))>.005
    # Even a protect stroke drawn before a repair is the final decision.
    settings.retouch_strokes=[protect,paint]
    old=deepcopy(settings)
    result=apply_beauty_rgb(rgb,settings,faces=(person,))
    np.testing.assert_array_equal(result[y,x],rgb[y,x])
    np.testing.assert_array_equal(rgb,original)
    assert settings==old


def test_protect_centerline_and_opacity_do_not_depend_on_skin_or_master():
    src=picture()
    current=src+.13
    person=face()
    stroke=mark(person,'protect',112,175,radius=.005)
    stroke['points'].append(brush.local_point(person,185,175))
    zero=np.zeros(src.shape[:2],np.float32)
    masks={'face_neck':zero,'protected':zero,'inner_mouth':zero}
    result=brush.paint(src,current,[stroke],(person,),zero,masks,.19)
    np.testing.assert_array_equal(result[175,112:186],src[175,112:186])
    stroke['strength']=.4
    partial=brush.paint(src,current,[stroke],(person,),zero,masks,.19)
    np.testing.assert_allclose(partial[175,112:186],src[175,112:186]+.13*.6,atol=1e-6)
    np.testing.assert_array_equal(partial[130],current[130])


@pytest.mark.parametrize('tool',brush.TOOLS)
@pytest.mark.parametrize('roll',[0.,.42,-.57])
def test_cropped_warm_background_inside_canvas_does_not_belong_to_face(tool,roll):
    person=face(angle=roll)
    rgb=picture()
    x=round(person.cx+person.w*.68*math.cos(roll))
    y=round(person.cy+person.w*.68*math.sin(roll))
    # This location is still inside the 1.5x crop offered by the UI.
    rgb[y-1:y+2,x-1:x+2]=(.88,.85,.71)
    current=rgb+.04
    stroke=mark(person,tool,x,y,radius=.06)
    out=paint_only(rgb,(person,),[stroke],current)
    np.testing.assert_array_equal(out,current)


@pytest.mark.parametrize('tool',brush.TOOLS)
def test_overlapping_faces_do_not_share_a_brush(tool):
    a,b=face(140,0),face(225,1)
    rgb=picture()
    x,y=196,160
    rgb[y-1:y+2,x-1:x+2]=(.9,.88,.72)
    current=rgb+.06
    stroke=mark(a,tool,x,y,radius=.075)
    # The point is in both ovals, but nearest normalized centre belongs to B.
    result=paint_only(rgb,(a,b),[stroke],current)
    np.testing.assert_array_equal(result[y,x],current[y,x])
    # A tie is ambiguous rather than evidence for either subject.
    ambiguous=paint_only(rgb,(a,replace(a,index=2)),[stroke],current)
    np.testing.assert_array_equal(ambiguous,current)


def test_another_person_synthetic_mouth_cannot_leak_through_the_union():
    src=picture()
    src[:]=(.83,.84,.73)
    a,b=face(),face(305,1)
    cheek=mark(a,'teeth',105,160,radius=.065)
    real=mark(a,'teeth',150,199,radius=.065)
    result=paint_only(src,(a,b),[cheek,real])
    assert result[199,150,2] > src[199,150,2] + .08
    np.testing.assert_array_equal(result[160,105],src[160,105])


@pytest.mark.parametrize('tool',['repair','smooth','shine','lighten'])
@pytest.mark.parametrize('feature',['eyes','brows','mouth','iris','occlusion','glasses','hair','accessories'])
def test_hidden_colors_cannot_change_a_repaired_neighbour(tool,feature):
    src=picture()
    y,x=177,115
    src[y-1:y+2,x-1:x+2]=(.85,.78,.67)
    other=src.copy()
    hidden=np.zeros(src.shape[:2],np.float32)
    hidden[:,x+2:x+7]=1.
    other[hidden>0]=(.50,.28,.19)
    person=face()
    stroke=mark(person,tool,x,y)
    a=paint_only(src,(person,),[stroke],protected={feature:hidden})
    b=paint_only(other,(person,),[stroke],protected={feature:hidden})
    np.testing.assert_array_equal(b[hidden>0],other[hidden>0])
    np.testing.assert_allclose(b[hidden==0],a[hidden==0],atol=1.e-6)
    assert np.max(np.abs(a-src))>.00001


@pytest.mark.parametrize('color',[(.05,.05,.06),(.94,.95,.97),(.08,.82,.23)])
def test_neutral_glasses_and_saturated_objects_do_not_receive_a_skin_dab(color):
    src=picture()
    person=face()
    src[174:181,110:119]=color
    strokes=[mark(person,tool,115,177) for tool in ('shine','smooth','lighten','repair')]
    result=paint_only(src,(person,),strokes)
    np.testing.assert_array_equal(result[174:181,110:119],src[174:181,110:119])
    assert np.max(abs(result-src)) > .005


@pytest.mark.parametrize('tool',['protect','lighten','teeth'])
def test_visible_neighbour_protects_its_area_without_becoming_editable(tool):
    rgb=picture()
    rgb[:]=(.76,.74,.61)
    current=rgb+.05
    a,b=face(140,0),face(220,1)
    # Only A was selected. B overlaps the right edge of A and has a
    # pre-existing brush in project data that must remain dormant.
    marks=[mark(a,tool,196,160),mark(b,tool,220,160)]
    skin=np.ones(rgb.shape[:2],np.float32)
    masks=dict(protected=np.zeros_like(skin),face_neck=skin,inner_mouth=skin)
    alone=brush.paint(rgb,current,marks,(a,),skin,masks,1.)
    assert np.max(abs(alone[160,196]-current[160,196]))>.002
    visible=brush.paint(rgb,current,marks,(a,),skin,masks,1.,visible_faces=(a,b))
    np.testing.assert_array_equal(visible[160,196],current[160,196])
    np.testing.assert_array_equal(visible[160,220],current[160,220])
    absent=brush.paint(rgb,current,marks,(a,),skin,masks,1.,visible_faces=())
    np.testing.assert_array_equal(absent,current)


@pytest.mark.parametrize('width', [420,1260])
@pytest.mark.parametrize('radius', [.08,.25])
def test_no_bright_halo_on_uniform_skin_and_real_repair_near_face_edge(width,radius):
    scale=width//420
    rgb=np.full((320*scale,width,3),(.69,.53,.40),np.float32)
    a=face().scaled(scale,scale)
    x,y=95*scale,160*scale
    repair=mark(a,'repair',x,y,radius=radius)
    np.testing.assert_array_equal(paint_only(rgb,(a,),[repair]),rgb)
    rgb[y-1:y+2,x-1:x+2]=(.82,.32,.26)
    out=paint_only(rgb,(a,),[repair])
    assert out[y,x,1]>rgb[y,x,1]+.06
    np.testing.assert_array_equal(out[:,:80*scale],rgb[:,:80*scale])


@pytest.mark.parametrize('width',[420,1280])
def test_selected_person_cannot_mark_the_other_face_inside_their_own_crop(width):
    rgb=np.full((720,width,3),(.69,.53,.40),np.float32)
    a,b=face(width//2-40,0),face(width//2+40,1)
    x,y=int(a.cx+56),160
    settings=BeautySettings(enabled=True,target_face_index=0,retouch_strokes=[mark(a,'lighten',x,y)])
    alone=apply_beauty_rgb(rgb,settings,faces=(a,))
    assert np.max(abs(alone[y,x]-rgb[y,x]))>.005
    both=apply_beauty_rgb(rgb,settings,faces=(a,b))
    np.testing.assert_array_equal(both[y,x],rgb[y,x])
