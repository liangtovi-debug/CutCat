"""Verification of Clean-Room Portrait Temporal Slew-Rate Gate, Face-Aware Auto-Toning, Yaw Attenuation & 4K Multi-Res Bokeh/Sky."""
from __future__ import annotations

import numpy as np
import pytest

from lumen.beauty import BeautySettings, _deform_face_roi, apply_beauty_rgb
from lumen.beauty_detail_temporal import _RELIGHT_KEY, reset_detail
from lumen.color_skin_align import render_adaptive_portrait_tone_cube
from lumen.face_detect import DetectedFace, FaceTrackSmoother
from lumen.portrait_adaptive_tone import (
    FacePresenceSmoother, TemporalGainLimiter, apply_adaptive_tone_rgb,
    compute_adaptive_portrait_tone, estimate_backlit_fill_factor,
)
from lumen.sky_bg_replace import composite_sky_replacement_rgb, estimate_sky_mask, generate_procedural_sky
from lumen.vfx_bokeh_trail import BokehTiltShiftSettings, apply_bokeh_tilt_shift_rgb


def test_temporal_gain_limiter_snaps_on_first_frame_and_scene_cut_but_clamps_continuous_jitter():
    lim = TemporalGainLimiter(max_step=0.05, deadband=0.03, shot_cut_luma_jump=0.18)

    # First frame snaps instantaneously (no opening ramp-up)
    assert lim.step((1.20,), frame_luma=0.50, is_first_frame=True) == pytest.approx((1.20,))

    # Tiny jitter within deadband holds rock-steady
    assert lim.step((1.22,), frame_luma=0.51) == pytest.approx((1.20,))
    assert lim.step((1.18,), frame_luma=0.49) == pytest.approx((1.20,))

    # Moderate shift on same shot ramps smoothly at max_step per frame
    v1 = lim.step((1.35,), frame_luma=0.52)[0]
    assert v1 == pytest.approx(1.25)
    v2 = lim.step((1.35,), frame_luma=0.52)[0]
    assert v2 == pytest.approx(1.30)
    v3 = lim.step((1.35,), frame_luma=0.52)[0]
    assert v3 == pytest.approx(1.35)

    # Hard scene cut (large luma jump) snaps immediately in 1 frame
    assert lim.step((0.90,), frame_luma=0.80) == pytest.approx((0.90,))


def test_face_presence_smoother_resists_transient_detector_dropouts_and_auto_tones_portraits(tmp_path):
    smoother = FacePresenceSmoother(window=5)
    limiter = TemporalGainLimiter(max_step=0.04, deadband=0.02)

    # Create backlit portrait frame (bright sky + dark face center)
    img = np.full((360, 640, 3), (210, 215, 220), dtype=np.uint8)
    img[90:270, 230:410] = (70, 56, 48)
    face = DetectedFace(0, 230, 90, 180, 180, (285, 155), (355, 155), (320, 195), (290, 230), (350, 230), 0.96)

    g1 = compute_adaptive_portrait_tone(img, (face,), face_smoother=smoother, gain_limiter=limiter, is_first_frame=True)
    assert g1.portrait_weight > 0.55
    assert g1.face_fill > 0.05
    assert g1.shadow_lift > 0.0

    # Feed 2 more stable frames then simulate a 1-frame detector dropout (faces=())
    compute_adaptive_portrait_tone(img, (face,), face_smoother=smoother, gain_limiter=limiter)
    compute_adaptive_portrait_tone(img, (face,), face_smoother=smoother, gain_limiter=limiter)
    g_drop = compute_adaptive_portrait_tone(img, (), face_smoother=smoother, gain_limiter=limiter)
    # Rolling median keeps portrait_weight steady across a 1-frame dropout!
    assert g_drop.portrait_weight > 0.50

    toned = apply_adaptive_tone_rgb(img, g1)
    assert toned.shape == img.shape
    # Backlit dark face center must become noticeably brighter without clipping sky
    assert float(toned[140:220, 280:360].mean()) > float(img[140:220, 280:360].mean()) + 6.0

    # Adaptive portrait tone LUT baking
    cube_path, cube_gains = render_adaptive_portrait_tone_cube(img, tmp_path / 'adaptive_tone.cube')
    assert cube_path.is_file() and cube_path.stat().st_size > 2000 and cube_gains.mean_luma > 0.4


def test_beauty_relight_temporal_limiter_and_steep_profile_yaw_attenuation():
    h, w = 240, 320
    # Textured synthetic face patch so warp differences are clearly measurable
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.45 + 0.25 * np.sin(xx * 0.22)
    img[..., 1] = 0.35 + 0.20 * np.cos(yy * 0.22)
    img[..., 2] = 0.30 + 0.15 * np.sin((xx + yy) * 0.15)

    # Steep right-turned 3/4 profile: nose sits far right (+u side is foreshortened far side!)
    profile_face = DetectedFace(
        0, 100.0, 60.0, 120.0, 140.0,
        right_eye=(135.0, 105.0), left_eye=(195.0, 105.0),
        nose=(212.0, 132.0),  # nose_u ~= (212 - 160) / 60 = +0.867 -> far left_eye (+u) attenuated to 0!
        right_mouth=(148.0, 165.0), left_mouth=(194.0, 165.0),
        score=0.95,
    )
    st_eyes = BeautySettings(enabled=True, big_eyes=0.90)
    warped = _deform_face_roi(img, profile_face, st_eyes)
    near_eye_diff = float(np.abs(warped[95:115, 125:145] - img[95:115, 125:145]).mean())
    far_eye_diff = float(np.abs(warped[95:115, 185:205] - img[95:115, 185:205]).mean())
    assert near_eye_diff > 0.008, f'Expected near eye warped cleanly, got {near_eye_diff}'
    assert far_eye_diff < near_eye_diff * 0.15, f'Expected steep far eye attenuated near 0, got {far_eye_diff} vs {near_eye_diff}'

    # Tracker-backed relight initializes temporal limiter cleanly and resets on reset_detail
    tracker = FaceTrackSmoother()
    st_rl = BeautySettings(enabled=True, relight=0.7)
    frontal = DetectedFace(0, 100.0, 60.0, 120.0, 140.0, (136.0, 105.0), (184.0, 105.0), (160.0, 130.0), (142.0, 165.0), (178.0, 165.0), 0.95)
    out1 = apply_beauty_rgb(img, st_rl, faces=(frontal,), tracker=tracker)
    assert out1.shape == img.shape and _RELIGHT_KEY in tracker.__dict__
    reset_detail(tracker)
    assert _RELIGHT_KEY not in tracker.__dict__


def test_multires_hd_bokeh_and_sky_mask_quality_and_dimensions():
    # HD 1280x720 triggers 1/4-res blur + 1/2-res feathered focus mask & half-res sky mask
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:340, :] = (165, 205, 245)   # bright azure sky
    img[340:, :] = (40, 85, 55)      # darker foreground
    # Sharp checkerboard detail in center & corner to confirm center stays sharp and corner blurs
    img[320:400, 600:680:4] = (255, 255, 255)
    img[20:100, 20:100:4] = (255, 255, 255)

    bokeh = apply_bokeh_tilt_shift_rgb(img, BokehTiltShiftSettings(mode='radial', focus_radius=0.25, blur_radius=18.0))
    assert bokeh.shape == img.shape
    center_sharp = float(np.abs(bokeh[330:390, 610:670].astype(float) - img[330:390, 610:670].astype(float)).mean())
    corner_blur = float(np.abs(bokeh[30:90, 30:90].astype(float) - img[30:90, 30:90].astype(float)).mean())
    assert center_sharp < 4.0 and corner_blur > 25.0

    matte = estimate_sky_mask(img)
    assert matte.shape == (720, 1280) and float(matte[80, 640]) > 0.7 and float(matte[600, 640]) < 0.05
    sky = generate_procedural_sky('golden_sunset', 1280, 720)
    comp = composite_sky_replacement_rgb(img, sky)
    assert comp.shape == img.shape and not np.array_equal(comp, img)
