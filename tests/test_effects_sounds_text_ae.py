"""Comprehensive tests for Effects visibility, expanded Sounds & Captions, 11 new FFmpeg FX, and AE Plugin Bridge."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct
import subprocess

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.ae_plugins import (
    BUILTIN_AE_PLUGINS, build_clip_effects_for_plugin, inspect_pe_architecture,
    load_ccfx_plugin, scan_ae_plugins,
)
from lumen.caption_render import caption_filters
from lumen.highbit_effects import highbit_effect_filters
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary
from lumen.model import Caption, CaptionStyle, ClipEffect, Media, Project
from lumen.overlay_render import OverlayRenderError, effect_filters, has_active_rgb8_effect
from lumen.sound_library import builtin_sounds
from lumen.ui import MainWindow


NEW_EFFECT_KINDS = (
    'dream_glow', 'vhs_retro', 'neon_edge', 'pixel_mosaic',
    'fisheye_lens', 'ghost_trail', 'mirror_split',
    'portrait_glow', 'portrait_silhouette',
    'face_brighten', 'face_clarity', 'sepia_tone', 'monochrome', 'sharpen',
    'saturation_boost', 'negative',
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    set_locale('zh-CN')
    w = MainWindow()
    src = tmp_path / 'clip.mp4'
    subprocess.run(
        [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y', '-f', 'lavfi',
         '-i', 'testsrc=size=128x72:rate=30:d=2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(src)],
        check=True, timeout=20,
    )
    w.editor.add_media(Media('m1', str(src), 'clip.mp4', 2.0, 128, 72, True, False))
    w.refresh()
    w.bin.setCurrentRow(0)
    w.add_selected_media()
    app.processEvents()
    yield w
    w.dirty = False
    w.closing = True
    w.close()
    set_locale('en')
    app.processEvents()


def test_effects_tab_is_visible_next_to_audio_in_both_simple_and_professional(window, app):
    w = window
    idx_audio = w.side_tabs.indexOf(w.audio_panel)
    idx_beauty = w.side_tabs.indexOf(w.beauty_panel)
    assert idx_audio == idx_beauty + 1
    assert w.left_asset_stack.indexOf(w.clip_effects_panel) >= 0

    for mode in ('simple', 'professional'):
        w.set_workspace_mode(mode, persist=False)
        app.processEvents()
        assert w.side_tabs.isTabVisible(idx_beauty)
        assert not w.studio_rail_buttons['effects'].isHidden()


def test_expanded_sound_library_has_93_verified_sounds_including_foley():
    entries = builtin_sounds()
    originals = [e for e in entries if e.origin == 'procedural']
    assert len(originals) == 40
    assert len(entries) == 93
    ids = {e.id for e in originals}
    assert {'transition_whip_pan', 'impact_sub_drop', 'impact_sword_slash',
            'foley_clock_tick', 'foley_vinyl_crackle', 'atmosphere_ocean_waves'} <= ids


@pytest.mark.parametrize('kind', NEW_EFFECT_KINDS)
def test_new_clip_effects_execute_on_real_ffmpeg_and_respect_prores_guard(kind):
    fx = ClipEffect(id=f'e_{kind}', kind=kind, amount=0.5, enabled=True, radius=1.1, feather=1.1)
    assert has_active_rgb8_effect([fx])
    filters = effect_filters([fx], pad_prefix='t0_')
    assert filters
    vf = ','.join(['format=gbrp', *filters, 'format=yuv420p'])
    proc = subprocess.run(
        [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-f', 'lavfi',
         '-i', 'testsrc=size=128x72:rate=10', '-frames:v', '2', '-vf', vf, '-f', 'null', '-'],
        capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, f'{kind} failed: {proc.stderr}'

    # Also verify stacking cleanly after a chroma key (alpha gbrap path)
    key = ClipEffect(id='k1', kind='chroma_key_green', amount=0.3, enabled=True)
    alpha_filters = effect_filters([key, fx], pad_prefix='t1_')
    vf_alpha = ','.join(['format=gbrp', *alpha_filters])
    proc2 = subprocess.run(
        [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-f', 'lavfi',
         '-i', 'testsrc=size=128x72:rate=10', '-frames:v', '2', '-vf', vf_alpha, '-f', 'null', '-'],
        capture_output=True, text=True, timeout=20,
    )
    assert proc2.returncode == 0, f'{kind} after alpha failed: {proc2.stderr}'

    # Verified pointwise RGB16 effects never reuse the RGB8 chain.
    if kind in {'negative', 'monochrome', 'saturation_boost', 'sepia_tone'}:
        native = highbit_effect_filters([fx])
        assert native[0] == native[-1] == 'format=gbrp16le'
        assert native[1].startswith('geq=') and len(native) == 3
    else:
        with pytest.raises(OverlayRenderError):
            highbit_effect_filters([fx])


@pytest.mark.parametrize('anim', ('slide_left', 'slide_right', 'zoom_in', 'glitch_in'))
def test_new_caption_animations_generate_valid_ffmpeg_drawtext(tmp_path, anim):
    proj = Project(
        captions=[Caption(id='c1', start=0, duration=30, text='Hello CutCat')],
        caption_style=CaptionStyle(font_family='Arial', animation=anim, animation_frames=8),
    )
    filters = caption_filters(proj, tmp_path)
    assert filters
    vf = ','.join(filters)
    proc = subprocess.run(
        [ffmpeg_binary(), '-hide_banner', '-v', 'error', '-f', 'lavfi',
         '-i', 'color=c=black:s=320x180:r=30:d=1', '-frames:v', '10', '-vf', vf, '-f', 'null', '-'],
        capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0, f'{anim} failed: {proc.stderr}'


def _make_fake_pe(path: Path, machine: int = 0x8664):
    buf = bytearray(256)
    buf[0:2] = b'MZ'
    struct.pack_into('<I', buf, 60, 128)
    buf[128:132] = b'PE\x00\x00'
    struct.pack_into('<H', buf, 132, machine)
    path.write_bytes(bytes(buf))


def test_ae_plugin_scanner_parses_ccfx_aex_ffx_and_cube(tmp_path):
    # Custom .ccfx.json plugin pack
    ccfx = tmp_path / 'anime_bloom.ccfx.json'
    ccfx.write_text(json.dumps({
        'schema': 1,
        'id': 'anime_bloom',
        'name': 'Anime Bloom Pro',
        'name_zh': '漫剪高光绽放',
        'vendor': 'Studio Pack',
        'effects': [
            {'kind': 'dream_glow', 'amount': 0.55, 'radius': 1.2, 'feather': 1.3},
            {'kind': 'film_grain', 'amount': 0.18, 'radius': 0.8, 'feather': 1.0},
        ],
    }), encoding='utf-8')
    parsed = load_ccfx_plugin(ccfx)
    assert parsed.mode == 'native' and len(parsed.effects) == 2

    # Recognized Adobe .aex binary (DeepGlow -> native_equiv)
    aex_known = tmp_path / 'DeepGlow_x64.aex'
    _make_fake_pe(aex_known, 0x8664)
    assert inspect_pe_architecture(aex_known) == 'x64'

    # Unknown proprietary .aex binary -> honestly marked aerender
    aex_unknown = tmp_path / 'ProprietaryMagicX.aex'
    _make_fake_pe(aex_unknown, 0x8664)

    # .ffx preset & .cube LUT
    (tmp_path / 'S_Shake_Preset.ffx').write_bytes(b'RIFXmockffx')
    (tmp_path / 'KodakLook.cube').write_text('LUT_3D_SIZE 2\n', encoding='utf-8')

    found = scan_ae_plugins((str(tmp_path),), include_defaults=False)
    by_id = {e.id: e for e in found}
    assert len(BUILTIN_AE_PLUGINS) == 6
    assert 'ccfx:anime_bloom' in by_id and by_id['ccfx:anime_bloom'].mode == 'native'
    assert 'aex:deepglow_x64' in by_id and by_id['aex:deepglow_x64'].mode == 'native_equiv' and by_id['aex:deepglow_x64'].arch == 'x64'
    assert 'aex:proprietarymagicx' in by_id and by_id['aex:proprietarymagicx'].mode == 'aerender'
    assert 'ffx:s_shake_preset' in by_id and by_id['ffx:s_shake_preset'].mode == 'native_equiv'
    assert 'cube:KodakLook' in by_id and by_id['cube:KodakLook'].mode == 'native'

    fx_objs = build_clip_effects_for_plugin(by_id['aex:deepglow_x64'])
    assert [f.kind for f in fx_objs] == ['dream_glow']


def test_studio_effects_inline_transitions_ae_apply_and_narrow_fit(window, app):
    w = window
    w.side_tabs.setCurrentWidget(w.clip_effects_panel)
    app.processEvents()

    # Category tabs exist in CutCat Studio taxonomy (face beauty extracted to dedicated Beauty tab)
    assert set(w.effect_cat_buttons.keys()) == {
        'all', 'video_fx', 'portrait_fx', 'transitions', 'ae_plugins', 'live_fx', 'favorites',
    }

    # Switch to Transitions tab -> shows all visual transition cards inline
    w.effect_cat_buttons['transitions'].click()
    app.processEvents()
    assert not w.effects_transitions_panel.isHidden()
    assert w.effects_transition_gallery.count() >= 36

    # Split clip in the middle so both halves have real source handles, then apply inline transition in 1 click (1 Undo)
    c0 = w.project.clips[0]
    w.editor.split_clip(c0.id, c0.start + c0.duration // 2)
    w.changed()
    left_clip = sorted(w.project.clips, key=lambda c: c.start)[0]
    w.select_clip(left_clip.id)
    before = copy.deepcopy(w.project)
    w.effects_transition_gallery.setCurrentRow(4)  # flash_zoom
    w._apply_selected_inline_transition()
    assert len(w.project.video_transitions) == 1
    assert w.project.video_transitions[0].kind == 'flash_zoom'
    w.undo()
    assert w.project == before

    # Switch to AE Plugins tab -> apply Deep Glow (AE) in 1 Undo step
    w.effect_cat_buttons['ae_plugins'].click()
    app.processEvents()
    assert not w.ae_plugins_panel.isHidden()
    assert w.ae_plugin_gallery.count() >= 6
    before_ae = copy.deepcopy(w.project)
    w.ae_plugin_gallery.setCurrentRow(0)  # ae_deep_glow
    w._apply_selected_ae_plugin()
    assert any(e.kind == 'dream_glow' for e in w.selected_clip().effects)
    w.undo()
    assert w.project == before_ae

    # Narrow 320px check across all 5 categories in both zh-CN and en
    w.resize(1366, 768)
    w.show()
    w.main_split.setSizes([200, 806, 320])
    for locale in ('zh-CN', 'en'):
        set_locale(locale)
        for cat in ('all', 'video_fx', 'portrait_fx', 'transitions', 'ae_plugins'):
            w.effect_cat_buttons[cat].click()
            for _ in range(5):
                app.processEvents()
            assert w.clip_effects_panel.horizontalScrollBar().maximum() == 0, (locale, cat)
