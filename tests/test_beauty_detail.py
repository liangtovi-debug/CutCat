"""Synthetic, CPU-only checks for the ten independent local portrait passes."""
from dataclasses import replace
from math import cos, sin
from types import SimpleNamespace

import numpy as np
import pytest

from lumen.beauty import BeautySettings, _build_landmark_masks, apply_beauty_rgb
from lumen.beauty_detail import DETAIL_FIELDS, apply_detail
from lumen.face_detect import DetectedFace


FACE = DetectedFace(0, 35, 24, 190, 222, (92, 99), (168, 99), (130, 145),
                    (105, 183), (155, 183), .98)
BASE = (.69, .53, .40)
ALL = dict.fromkeys(DETAIL_FIELDS, 1.)
ZONES = {
    'eye_bags': (92, 120),
    'tear_trough': (102, 121),
    'smile_lines': (100, 172),
    'forehead_fill': (130, 60),
    'cheek_fill': (81, 142),
    'chin_fill': (130, 210),
    'eye_socket_fill': (74, 89),
}


def image(w=260, h=270):
    return np.full((h, w, 3), BASE, np.float32)


def detail(rgb, *, faces=(FACE,), skin=None, masks=None, master=1., enabled=True, **values):
    h, w = rgb.shape[:2]
    settings = SimpleNamespace(enabled=enabled, master_strength=master, **values)
    if masks is None:
        masks = _build_landmark_masks(h, w, faces)
    if skin is None:
        skin = np.ones((h, w), np.float32)
    return apply_detail(rgb, settings, faces, skin, masks)


def moved(face, dx=0., dy=0., angle=0.):
    def rotate(p):
        x, y = p[0] - face.cx, p[1] - face.cy
        return (face.cx + dx + cos(angle)*x - sin(angle)*y,
                face.cy + dy + sin(angle)*x + cos(angle)*y)
    fields = {k: rotate(getattr(face,k)) for k in
              ('right_eye', 'left_eye', 'nose', 'right_mouth', 'left_mouth')}
    return replace(face, x=face.x+ dx, y=face.y + dy, **fields), rotate


def sphere(rgb, x, y, radius, color):
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    rgb[(xx - x)**2 + (yy - y)**2 <= radius**2] = color


def test_no_faces_no_settings_and_invalid_geometry_do_not_change_pixels():
    rgb = image()
    flat = replace(FACE, left_eye=FACE.right_eye)
    outside = moved(FACE, dx=400.)[0]
    for result in (detail(rgb), detail(rgb, enabled=False, **ALL), detail(rgb, master=0., **ALL),
                   detail(rgb, faces=(), **ALL), detail(rgb, faces=(flat,), **ALL),
                   detail(rgb, faces=(outside,), **ALL)):
        np.testing.assert_array_equal(result, rgb)
        assert not np.shares_memory(result,rgb)


@pytest.mark.parametrize('field', DETAIL_FIELDS)
def test_master_strength_is_applied_once_to_every_pass(field):
    rgb = image()
    sphere(rgb, 81, 141, 4, (.94, .92, .8))
    sphere(rgb, 172, 144, 2, (.7, .27, .20))
    rgb[55:65:2, 120:144:2] += .035
    whole = detail(rgb, **{field: 1.})
    half = detail(rgb, master=.5, **{field: 1.})
    np.testing.assert_allclose(half, detail(rgb, **{field: .5}), atol=2e-6)
    assert np.max(abs(whole-rgb)) > .003
    assert np.max(abs(half-rgb)) < np.max(abs(whole-rgb))


@pytest.mark.parametrize('field', ZONES)
def test_roll_follows_landmarks_and_preserves_channel_differences(field):
    rgb = image(360, 350)
    for angle in (0., .52, -.67):
        face, rotate = moved(FACE, dx=50, dy=40, angle=angle)
        result = detail(rgb, faces=(face,), **{field:1.})
        diff = result-rgb
        x, y = map(round, rotate(ZONES[field]))
        assert diff[y,x,1] > .005
        assert not np.any(diff[:30])
        assert not np.any(diff[-30:])
        assert not np.any(diff[:, :35])
        assert not np.any(diff[:, -35:])
        for ch in (0, 2):
            np.testing.assert_allclose(diff[...,ch], diff[...,1], atol=2e-6)


def test_oil_control_suppresses_diffuse_outlier_not_uniform_skin_or_eye_light():
    rgb = image()
    high = (.94, .88, .75)
    sphere(rgb,130,60,5,high)
    sphere(rgb,130,124,3,high)
    sphere(rgb,92,99,3,high)
    result = detail(rgb, oil_control=1.)
    assert np.max(result-rgb) <= 1.e-6
    for x,y in ((130,60), (130,124)):
        change = result[y,x]-rgb[y,x]
        assert -.17 < change[0] < -.05
        np.testing.assert_allclose(change,change[0],atol=2e-6)
    np.testing.assert_array_equal(result[99,92], rgb[99,92])
    np.testing.assert_allclose(detail(image(),oil_control=1.), image(),atol=1e-6)


@pytest.mark.parametrize('spot', [(.81,.34,.25),(.35,.23,.16),(.52,.41,.32)])
def test_blemish_moves_compact_dark_or_red_spots_toward_surrounding_tone(spot):
    rgb = image()
    sphere(rgb,81,142,3,spot)
    result = detail(rgb, blemish_repair=1.)
    before = np.linalg.norm(np.array(spot)-BASE)
    assert np.linalg.norm(result[142,81]-BASE) < before*.84
    np.testing.assert_allclose(result[142,124],BASE,atol=1.e-6)
    # A uniform birthmark much broader than a local pore is not painted out.
    sphere(rgb,81,142,26,spot)
    np.testing.assert_allclose(detail(rgb, blemish_repair=1.)[142,81],spot,atol=1.e-6)


def test_pore_refinement_reduces_fine_variation_and_leaves_strong_edges():
    rgb = image()
    rgb[124:165:2,64:100:2] += .035
    rgb[124:165:2,65:100:2] -= .035
    rgb[:,160:] -= .35
    result = detail(rgb,pore_refine=1.)
    region = np.s_[132:155,72:92,1]
    ratio = np.std(result[region])/np.std(rgb[region])
    assert .35 < ratio < .9
    assert abs(np.mean(result[region]-rgb[region])) < .003
    assert np.mean(result[130:135,159,1]-result[130:135,160,1]) > .32
    np.testing.assert_allclose(result[...,2]-result[...,1],rgb[...,2]-rgb[...,1],atol=1e-6)


def test_eye_bag_trough_and_smile_lines_respond_to_their_own_shadows():
    rgb = image()
    for key in ('eye_bags', 'tear_trough','smile_lines'):
        x,y = ZONES[key]
        sphere(rgb,x,y,2,np.array(BASE)-.14)
    touched=[]
    for key in ('eye_bags', 'tear_trough','smile_lines'):
        result = detail(rgb,**{key:1.})
        x,y = ZONES[key]
        delta = result-rgb
        assert delta[y,x,1] > .032
        assert np.max(delta[202:230,110:145]) == 0
        for previous in touched:
            assert np.mean(abs(previous-delta)) > 1.e-5
        touched.append(delta)
    # The ridge above a bag has opposite-sign shading from the hollow.
    sphere(rgb,92,120,3,np.array(BASE)+.14)
    assert detail(rgb,eye_bags=1.)[120,92,1] < rgb[120,92,1]


def test_skin_mask_feature_protection_and_face_selection_are_independent():
    rgb = image(520,270)
    other=replace(moved(FACE, dx=260)[0],index=1)
    for x in (81,341):
        sphere(rgb,x,142,4,(.9,.88,.79))
    masks = _build_landmark_masks(270,520,(FACE,other))
    skin = np.ones((270,520),np.float32)
    skin[40:88,120:140] = 0
    masks['protected'][139:145,70:92] = 1.
    frozen = {key:value.copy() for key,value in masks.items()}
    for a in (rgb,skin,*masks.values()):
        a.setflags(write=False)
    result = detail(rgb,faces=(FACE,),skin=skin,masks=masks,**ALL)
    assert not np.shares_memory(result,rgb)
    assert result.dtype==np.float32 and result.flags.c_contiguous
    np.testing.assert_array_equal(result[:,260:],rgb[:,260:])
    np.testing.assert_array_equal(result[skin==0], rgb[skin==0])
    np.testing.assert_array_equal(result[masks['protected']>=.55], rgb[masks['protected']>=.55])
    assert np.any(result[:, :260]!=rgb[:,:260])
    for key, before in frozen.items():
        np.testing.assert_array_equal(masks[key],before)


def test_turning_face_reduces_far_side_and_does_not_exaggerate_overlaps():
    rgb = image()
    profile = replace(FACE, nose=(170,145))
    result = detail(rgb,faces=(profile,),cheek_fill=1.)
    assert (result-rgb)[:,:130].max() > .025
    assert (result-rgb)[:,130:].max() < .002
    np.testing.assert_array_equal(result,detail(rgb,faces=(profile,profile),cheek_fill=1.))


@pytest.mark.parametrize('scale', [1.,4.])
def test_excluded_color_cannot_bleed_into_a_repaired_face(scale):
    side=int(260*scale)
    face=FACE.scaled(scale,scale)
    first=image(side,side)
    second=first.copy()
    skin=np.ones((side,side),np.float32)
    cut=int(73*scale)
    skin[:,:cut]=0
    second[:,:cut]=[.02,.99,.15]
    first_result=detail(first,skin=skin,faces=(face,),**ALL)
    second_result=detail(second,skin=skin,faces=(face,),**ALL)
    np.testing.assert_array_equal(second_result[:,:cut],second[:,:cut])
    np.testing.assert_allclose(second_result[:,cut:],first_result[:,cut:],atol=1e-6)


@pytest.mark.parametrize('dx,dy', [(-160,0),(184,0),(0,-194),(0,212)])
def test_partial_face_is_finite_and_safe_for_noncontiguous_views(dx,dy):
    face=moved(FACE,dx=dx,dy=dy)[0]
    rgb=np.random.default_rng(321).random((270,520,3),dtype=np.float32)[:,::2,:]
    result=detail(rgb,faces=(face,),**ALL)
    assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1
    assert result.shape==rgb.shape and result.dtype==np.float32


@pytest.mark.parametrize('field', DETAIL_FIELDS)
def test_each_control_reaches_the_existing_grade_and_real_skin_masks(field):
    rgb = image(520, 270)
    for offset in (0, 260):
        sphere(rgb, offset+81, 141, 4, (.94, .92, .8))
        sphere(rgb, offset+172, 144, 2, (.7, .27, .20))
        rgb[55:65:2, offset+120:offset+144:2] += .035
    other = replace(moved(FACE, dx=260)[0], index=1)
    settings = BeautySettings(enabled=True, target_face_index=1, **{field:1.})
    assert settings.is_active()
    result = apply_beauty_rgb(rgb, settings, faces=(FACE, other))
    assert np.max(abs(result[:, 260:]-rgb[:, 260:])) > .003
    np.testing.assert_array_equal(result[:, :260], rgb[:, :260])
    np.testing.assert_array_equal(apply_beauty_rgb(rgb, settings, faces=(FACE,)), rgb)


def test_no_synthetic_face_or_degenerate_landmark_correction():
    rgb = image()
    settings = BeautySettings(enabled=True, **ALL)
    np.testing.assert_array_equal(apply_beauty_rgb(rgb, settings, faces=()), rgb)
    masks = _build_landmark_masks(*rgb.shape[:2], (FACE,))
    for invalid in (replace(FACE, score=0.), replace(FACE, nose=(np.nan,121.)),
                    replace(FACE, right_eye=(10000., -400.)), replace(FACE,w=2.)):
        np.testing.assert_array_equal(detail(rgb, faces=(invalid,), masks=masks, **ALL),rgb)


@pytest.mark.parametrize('tone', [(.32,.20,.14), (.58,.41,.28), (.91,.79,.66)])
def test_volume_preserves_warmth_across_skin_tones(tone):
    src = np.full((270,260,3), tone, np.float32)
    out = detail(src, forehead_fill=1., cheek_fill=.85, chin_fill=1., eye_socket_fill=.9)
    assert np.max(out-src) > .02
    for channel in (0,2):
        np.testing.assert_allclose(out[...,channel]-out[...,1], src[...,channel]-src[...,1],
                                   atol=1.e-6)


def test_face_translation_tracks_texture_and_lighting_without_leakage():
    src = image(320,300)
    sphere(src,130,60,4,(.96,.9,.76))
    sphere(src,81,142,3,(.82,.36,.21))
    old = detail(src, **ALL)
    face = moved(FACE,dx=23,dy=16)[0]
    shift = lambda a: np.roll(a,(16,23),axis=(0,1))
    current = detail(shift(src),faces=(face,),**ALL)
    np.testing.assert_allclose(current,shift(old),atol=2.e-6)


@pytest.mark.parametrize('color', [
    (.99, .99, 1.), (.94, .95, .96), (.05, .05, .06),
    (.14, .71, .22), (.24, .43, .90), (.97, .09, .18),
])
def test_unmarked_glints_rims_and_high_chroma_objects_are_untouched(color):
    # Include unprotected cheek and brow-adjacent skin. The same positions
    # on diffuse skin must normally be reachable by a lighting control.
    src = image()
    marks = np.zeros(src.shape[:2], bool)
    marks[119:123, 66:104] = True
    marks[90:95, 121:140] = True
    marks[134:151, 73:88] = True
    assert np.any(detail(src, **ALL)[marks] != src[marks])
    src[marks] = color
    result = detail(src, **ALL)
    np.testing.assert_array_equal(result[marks], src[marks])
    assert np.any(result[~marks] != src[~marks])
    # A protected bright reflection cannot bias the surrounding skin sample.
    clean = detail(src, skin=(~marks).astype(np.float32), **ALL)
    np.testing.assert_allclose(result[~marks], clean[~marks], atol=1e-6)


@pytest.mark.parametrize('key', ['glasses', 'occlusion', 'accessories', 'hair'])
def test_explicit_occlusion_protects_skin_coloured_material(key):
    src = image()
    masks = _build_landmark_masks(*src.shape[:2], (FACE,))
    masks[key] = np.zeros(src.shape[:2],np.float32)
    masks[key][105:155,55:116] = 1.
    result = detail(src, masks=masks, **ALL)
    np.testing.assert_array_equal(result[105:155,55:116],src[105:155,55:116])
    assert np.max(result[133:150,166:188]-src[133:150,166:188]) > .03


def test_oil_pass_distinguishes_warm_specular_skin_from_white_occluder():
    src = image()
    sphere(src,110,60,4,(.97,.84,.73))
    sphere(src,150,60,4,(.97,.98,.99))
    result = detail(src, oil_control=1.)
    assert result[60,110,1] < src[60,110,1]-.08
    np.testing.assert_array_equal(result[60,150],src[60,150])
