"""Tests for Chroma Key (green/blue screen) and Portrait Beauty / Soften effects."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from lumen.color_output import validate_export_profile
from lumen.final_frame_preview import capture_final_frame_preview
from lumen.highbit_effects import UNSUPPORTED_EFFECT_ERROR, highbit_effect_filters
from lumen.i18n import set_locale
from lumen.media import ffmpeg_binary, probe
from lumen.model import Clip, ClipComposite, ClipEffect, Editor, Media, Project
from lumen.overlay_render import (
    OverlayRenderError, effect_filters, format_custom_chroma_kind,
    has_active_alpha_effect, parse_chroma_key_color, render_chroma_matte_frame,
)
from lumen.render import RenderEngine
from lumen.ui import MainWindow


def _make_solid_clip(path: Path, color: str, width: int = 160, height: int = 120, frames: int = 10) -> Path:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'color=c={color}:s={width}x{height}:r=24:d={frames / 24:.6f}',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def _make_split_green_blue_clip(path: Path, width: int = 160, height: int = 120, frames: int = 10) -> Path:
    half = width // 2
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', f'color=c=0x00ff00:s={half}x{height}:r=24:d={frames / 24:.6f}',
        '-f', 'lavfi', '-i', f'color=c=0x0000ff:s={half}x{height}:r=24:d={frames / 24:.6f}',
        '-filter_complex', '[0:v][1:v]hstack=inputs=2[v]',
        '-map', '[v]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def _make_noisy_portrait_clip(path: Path, width: int = 160, height: int = 120, frames: int = 8) -> Path:
    # Warm peach skin tone with synthetic fine noise + crisp dark vertical edge on the right.
    rng = np.random.default_rng(42)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (224, 180, 152)
    noise = rng.integers(-14, 15, size=(height, width, 3))
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Sharp dark hair/eye contour on the right third
    frame[:, width * 2 // 3:] = (24, 20, 26)
    raw = frame.tobytes() * frames
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '8',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(path),
    ]
    res = subprocess.run(cmd, input=raw, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return path


def _decode_first_frame_rgb(path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error',
        '-i', str(path), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
    ]
    res = subprocess.run(cmd, capture_output=True)
    assert res.returncode == 0, res.stderr.decode(errors='replace')
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape(height, width, 3)


def _media_for(path: Path, media_id: str) -> Media:
    media = probe(str(path))
    media.id = media_id
    return media


def test_model_schema_roundtrip_and_prores_guard():
    assert [f.name for f in fields(ClipEffect)] == ['id', 'kind', 'amount', 'enabled', 'radius', 'feather']
    m = Media(id='m1', path='sample.mp4', name='sample.mp4', duration=5.0,
              width=160, height=120, fps_num=24, fps_den=1, has_video=True, has_audio=False)
    p = Project(width=160, height=120, fps_num=24, fps_den=1, media=[m],
                clips=[Clip('c1', 'm1', 0, 0, 0, 24)])
    editor = Editor(p)
    for kind in ('chroma_key_green', 'chroma_key_blue', 'portrait_soften'):
        eff = ClipEffect(id=f'e-{kind}', kind=kind, amount=0.4, enabled=True, radius=1.2, feather=0.8)
        editor.add_effect('c1', eff)
    assert len(editor.project.clips[0].effects) == 3

    # Full serialization round-trip preserves exact fields
    restored = Project.from_dict(editor.project.to_dict())
    assert restored == editor.project

    # Active new effects are explicitly blocked on ProRes 10-bit SDR export
    with pytest.raises(ValueError, match='ProRes 10-bit SDR export'):
        validate_export_profile(editor.project, 'prores_422_hq_10bit')
    with pytest.raises(OverlayRenderError, match='ProRes 10-bit SDR export'):
        highbit_effect_filters(editor.project.clips[0].effects)

    # Disabled new effects bypass cleanly even on ProRes 10-bit
    bypassed = deepcopy(editor.project)
    for eff in bypassed.clips[0].effects:
        eff.enabled = False
    validate_export_profile(bypassed, 'prores_422_hq_10bit')
    assert highbit_effect_filters(bypassed.clips[0].effects) == []

    # Undo/redo
    assert editor.undo() and len(editor.project.clips[0].effects) == 2
    assert editor.redo() and len(editor.project.clips[0].effects) == 3


def test_effect_filters_vocabulary_and_alpha_chain():
    key = ClipEffect('k', 'chroma_key_green', 0.35, True, 1.0, 1.0)
    beauty = ClipEffect('b', 'portrait_soften', 0.5, True, 1.2, 1.0)
    vig = ClipEffect('v', 'vignette', 0.4, True, 1.0, 1.0)

    assert has_active_alpha_effect([key])
    assert not has_active_alpha_effect([beauty, vig])
    assert not has_active_alpha_effect([ClipEffect('k0', 'chroma_key_green', 0.0, True)])

    beauty_chain = effect_filters([beauty])
    assert any(item.startswith('bilateral=') and 'planes=7' in item for item in beauty_chain)
    assert any(item.startswith('cas=') and 'planes=7' in item for item in beauty_chain)

    # Chaining chroma key -> vignette preserves alpha via gbrap geq + ends in format=rgba
    chained = effect_filters([beauty, key, vig])
    assert any(item.startswith('colorkey=color=0x00ff00') for item in chained)
    assert any(item.startswith('despill=type=green') for item in chained)
    assert any(":a='alpha(X,Y)'" in item for item in chained)
    assert chained[-1] == 'format=rgba'


def test_stacked_chroma_keys_preserve_transparent_and_feathered_pixels():
    green = ClipEffect('green', 'chroma_key_green', 0.5)
    blue = ClipEffect('blue', 'chroma_key_blue', 0.5)
    # The first two rows reproduce the audit sample. Red is an opaque control,
    # and dark green falls between the fully keyed and opaque thresholds.
    pixels = bytes([0, 255, 0, 0, 0, 255] * 2 + [255, 0, 0, 0, 100, 0])

    def render_alpha(effects):
        cmd = [
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-filter_threads', '1',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '2x3', '-i', 'pipe:0',
            '-vf', ','.join(effect_filters(effects)), '-frames:v', '1',
            '-pix_fmt', 'rgba', '-f', 'rawvideo', 'pipe:1',
        ]
        output = subprocess.run(cmd, input=pixels, capture_output=True, check=True)
        return list(output.stdout[3::4])

    green_alpha = render_alpha([green])
    assert green_alpha[:5] == [0, 255, 0, 255, 255]
    assert 0 < green_alpha[5] < 255
    assert render_alpha([green, blue]) == [0, 0, 0, 0, 255, green_alpha[5]]
    red = ClipEffect('red', 'chroma_key:#ff0000', 0.5)
    assert render_alpha([green, blue, red]) == [0, 0, 0, 0, 0, green_alpha[5]]


@pytest.mark.parametrize('key_blue', [False, True], ids=['green', 'green-and-blue'])
def test_real_v2_over_v1_chroma_key_export_and_preview(tmp_path, key_blue):
    bg_path = _make_solid_clip(tmp_path / 'bg_red.mp4', '0xff0000')
    fg_path = _make_split_green_blue_clip(tmp_path / 'fg_green_blue.mp4')
    m_bg = _media_for(bg_path, 'm_bg')
    m_fg = _media_for(fg_path, 'm_fg')

    effects = [ClipEffect('green', 'chroma_key_green', 0.35)]
    background_effects = []
    if key_blue:
        effects.append(ClipEffect('blue', 'chroma_key_blue', 0.35))
        # Build two stacked-key subgraphs in the same timeline. Neither of
        # these keys should remove the red background on the other track.
        background_effects = [ClipEffect('bg_blue', 'chroma_key_blue', 0.35),
                              ClipEffect('bg_green', 'chroma_key_green', 0.35)]
    project = Project(
        width=160, height=120, fps_num=24, fps_den=1,
        media=[m_bg, m_fg],
        clips=[
            Clip('bg', 'm_bg', 0, 0, 0, 8, effects=background_effects),
            Clip('fg', 'm_fg', 1, 0, 0, 8, effects=effects),
        ],
    )
    engine = RenderEngine()
    try:
        out_mp4 = tmp_path / 'keyed_out.mp4'
        engine.render(project, str(out_mp4), export_profile='h264_8bit')
        frame = _decode_first_frame_rgb(out_mp4, 160, 120)
    finally:
        engine.close()

    snap = capture_final_frame_preview(project, 2)
    preview = np.frombuffer(snap.rgb_bytes, dtype=np.uint8).reshape(snap.height, snap.width, 3)
    for image in (frame, preview):
        # Keyed halves reveal V1 red. With the green key alone, V2 blue remains.
        left, right = image[60, 30], image[60, 130]
        assert left[0] > 200 and left[1] < 40 and left[2] < 40, left
        if key_blue:
            assert right[0] > 200 and right[1] < 40 and right[2] < 40, right
        else:
            assert right[2] > 200 and right[0] < 40 and right[1] < 40, right


def test_real_chroma_key_with_opacity_composite(tmp_path):
    bg_path = _make_solid_clip(tmp_path / 'bg_red.mp4', '0xff0000')
    fg_path = _make_split_green_blue_clip(tmp_path / 'fg_green_blue.mp4')
    m_bg = _media_for(bg_path, 'm_bg')
    m_fg = _media_for(fg_path, 'm_fg')

    project = Project(
        width=160, height=120, fps_num=24, fps_den=1,
        media=[m_bg, m_fg],
        clips=[
            Clip('bg', 'm_bg', 0, 0, 0, 6),
            Clip('fg', 'm_fg', 1, 0, 0, 6,
                 effects=[ClipEffect('key', 'chroma_key_green', 0.35, True, 1.0, 1.0)],
                 composite=ClipComposite(transparent_outside_transform=True, opacity=0.5)),
        ],
    )
    engine = RenderEngine()
    try:
        out_mp4 = tmp_path / 'keyed_composite.mp4'
        engine.render(project, str(out_mp4), export_profile='h264_8bit')
        frame = _decode_first_frame_rgb(out_mp4, 160, 120)
    finally:
        engine.close()

    # Keyed left stays 100% red background; foreground blue at 50% opacity blends into purple (~128, 0, 128)
    left_px = frame[60, 30]
    right_px = frame[60, 130]
    assert left_px[0] > 200 and left_px[1] < 45 and left_px[2] < 45, f'Left={left_px}'
    assert right_px[0] > 90 and right_px[2] > 90 and right_px[1] < 50, f'Right={right_px}'


def test_real_portrait_soften_reduces_skin_noise_while_preserving_edge(tmp_path):
    src_path = _make_noisy_portrait_clip(tmp_path / 'noisy_portrait.mp4')
    media = _media_for(src_path, 'm_face')

    proj_raw = Project(width=160, height=120, fps_num=24, fps_den=1, media=[media],
                       clips=[Clip('c1', 'm_face', 0, 0, 0, 6)])
    proj_beauty = Project(
        width=160, height=120, fps_num=24, fps_den=1, media=[media],
        clips=[Clip('c1', 'm_face', 0, 0, 0, 6,
                    effects=[ClipEffect('beauty', 'portrait_soften', 0.65, True, 1.2, 1.0)])],
    )
    engine = RenderEngine()
    try:
        raw_out = tmp_path / 'raw.mp4'
        beauty_out = tmp_path / 'beauty.mp4'
        engine.render(proj_raw, str(raw_out), export_profile='h264_8bit')
        engine.render(proj_beauty, str(beauty_out), export_profile='h264_8bit')
    finally:
        engine.close()

    raw_img = _decode_first_frame_rgb(raw_out, 160, 120).astype(np.float32)
    beauty_img = _decode_first_frame_rgb(beauty_out, 160, 120).astype(np.float32)

    # Skin patch noise variance must drop substantially after bilateral skin softening
    raw_skin_std = raw_img[20:100, 15:85, 0].std()
    beauty_skin_std = beauty_img[20:100, 15:85, 0].std()
    assert beauty_skin_std < raw_skin_std * 0.65, f'Expected smooth skin: raw={raw_skin_std:.2f}, beauty={beauty_skin_std:.2f}'

    # Sharp dark contour on the right third must preserve strong edge contrast
    edge_x = 160 * 2 // 3
    edge_contrast = float(beauty_img[60, edge_x - 4, 0] - beauty_img[60, edge_x + 4, 0])
    assert edge_contrast > 150.0, f'Edge over-blurred: contrast={edge_contrast:.1f}'


@pytest.mark.parametrize('proxy', [False, True])
def test_eyedropper_samples_last_painted_frame_not_pending_preview(proxy):
    from lumen.ui_color_reference import VideoViewer

    app = QApplication.instance() or QApplication([])
    viewer = VideoViewer()
    try:
        viewer.resize(320, 240)
        viewer.show()
        app.processEvents()
        shown = QImage(160, 120, QImage.Format.Format_RGB888)
        shown.fill(QColor('#ff00ff'))
        pending = shown.copy()
        pending.fill(QColor('#00ff00'))
        def present(image, frame):
            if proxy:
                viewer.set_proxy(image, frame)
            else:
                viewer.set_image(image)

        present(shown, 0)
        sampled = []
        viewer.start_color_pick(sampled.append)
        viewer.repaint()
        pos = viewer.rect().center()
        assert viewer.grab().toImage().pixelColor(pos).name() == '#ff00ff'
        # The real preview's decoded frame callback queues update(), not paint.
        # Deliver it before the click, without pumping Qt's pending paints.
        present(pending, 1)
        QTest.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=pos)
        assert sampled == ['#ff00ff']

        viewer.start_color_pick(sampled.append)
        viewer.repaint()
        QTest.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=pos)
        assert sampled == ['#ff00ff', '#00ff00']
    finally:
        viewer.close()


@pytest.mark.parametrize('comparison', ['wipe', 'side_by_side'])
def test_chroma_eyedropper_only_samples_visible_current_picture(comparison):
    from lumen.ui_color_reference import FrameProvenance, ReferenceStill, VideoViewer

    app = QApplication.instance() or QApplication([])
    viewer = VideoViewer()
    try:
        viewer.resize(320, 240)
        viewer.show()
        app.processEvents()
        reference = QImage(160, 120, QImage.Format.Format_RGB888)
        reference.fill(QColor('#ff00ff'))
        current = reference.copy()
        current.fill(QColor('#00ff00'))
        viewer.reference = ReferenceStill.capture(
            reference, FrameProvenance(0, 1000, 0, 0, '', 'graded', 0, ()))
        viewer.set_image(current)
        viewer.set_comparison_mode(comparison)
        viewer.set_wipe_position(.65)
        picked = []
        reference_pos = QPoint(80, 110)
        current_pos = QPoint(256, 110)

        viewer.start_color_pick(picked.append)
        preview = viewer.grab()
        rendered = preview.toImage()
        dpr = preview.devicePixelRatio()
        for pos, color in ((reference_pos, '#ff00ff'), (current_pos, '#00ff00')):
            assert rendered.pixelColor(round(pos.x() * dpr), round(pos.y() * dpr)).name() == color
        QTest.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=reference_pos)
        assert picked == []

        viewer.start_color_pick(picked.append)
        QTest.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=current_pos)
        assert picked == ['#00ff00']

        # Quick preview replaces (rather than clipping to) the comparison.
        viewer.set_proxy(current, 1)
        viewer.start_color_pick(picked.append)
        QTest.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=reference_pos)
        assert picked == ['#00ff00', '#00ff00']
    finally:
        viewer.close()


def test_ui_chroma_and_portrait_effects_bilingual_workflow(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'recovery', ui_language='zh-CN')
    try:
        src_path = _make_solid_clip(tmp_path / 'ui_src.mp4', '0xff00ff', 128, 72, 12)
        media = _media_for(src_path, 'm_ui')
        w.editor.add_media(media)
        clip = w.editor.add_clip(media.id, 0, start=0)
        w.changed()
        w.select_clip(clip.id)

        # Verify all core kinds exist with blur=0, vignette=1 preserved (portrait beauty now has its own Wink Beauty tab)
        kinds = [w.effect_kind.itemData(i) for i in range(w.effect_kind.count())]
        assert kinds[:4] == ['blur', 'vignette', 'chroma_key_green', 'chroma_key_blue']
        for required_kind in ('chroma_key:#00b140', 'rgb_split', 'film_grain', 'directional_blur', 'dream_glow'):
            assert required_kind in kinds

        # Add green-screen chroma key
        w.effect_kind.setCurrentIndex(2)
        w.add_clip_effect()
        eff_key = w.selected_effect()
        assert eff_key.kind == 'chroma_key_green' and eff_key.amount == pytest.approx(0.35)
        assert w.effect_amount_label.text() == '抠像容差'
        assert w.effect_radius_label.text() == '边缘融合'
        assert w.effect_feather_label.text() == '去溢色'
        assert not w.effect_radius.isHidden() and w.effect_studio_note.isHidden()
        assert not w.effect_color_row.isHidden() and not w.effect_matte_button.isHidden()
        assert w.effect_vignette_note.isHidden()

        # Use the real decoded preview, not a synthetic QImage that competes
        # with the asynchronous decoder for the viewer's frame.
        from test_studio_paused_trim import pump

        w.show()
        def painted_color():
            shot = w.video.grab()
            dpr = shot.devicePixelRatio()
            center = w.video.rect().center()
            return shot.toImage().pixelColor(round(center.x() * dpr), round(center.y() * dpr))

        def shows_magenta():
            color = painted_color()
            return color.red() >= 240 and color.green() <= 15 and color.blue() >= 240

        pump(app, shows_magenta, 'Real magenta preview did not paint', timeout=15)
        before_kind = w.selected_effect().kind
        w.toggle_chroma_eyedropper()
        assert w.video.is_color_picking()
        shown_color = painted_color().name()
        QTest.mouseClick(w.video, Qt.MouseButton.LeftButton, pos=w.video.rect().center())
        assert not w.video.is_color_picking()
        assert w.effect_color_button.text() == shown_color.upper()
        # Staging rule: project must NOT mutate before Apply
        assert w.selected_effect().kind == before_kind

        # Stage numeric controls and Apply in one atomic step
        w.effect_amount.setValue(0.45)
        w.effect_radius.setValue(1.35)
        w.effect_feather.setValue(1.50)
        w.apply_clip_effect()
        updated = w.selected_effect()
        assert updated.kind == 'chroma_key:' + shown_color
        assert (updated.amount, updated.radius, updated.feather) == (0.45, 1.35, 1.5)
        w.undo()
        assert w.selected_effect().kind == 'chroma_key_green'
        w.redo()
        assert w.selected_effect().kind == 'chroma_key:' + shown_color

        # Verify bilingual live retranslation on Effects controls (portrait beauty lives in its own Wink Beauty tab)
        set_locale('en'); app.processEvents()
        assert w.effect_amount_label.text() == 'Key similarity'
        assert w.effect_radius_label.text() == 'Edge blend'
        assert w.effect_feather_label.text() == 'Spill suppression'
        set_locale('zh-CN'); app.processEvents()
        assert w.effect_amount_label.text() == '抠像容差'
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()


def test_custom_color_chroma_key_despill_export_and_alpha_matte(tmp_path):
    assert parse_chroma_key_color('chroma_key:#229944') == '#229944'
    assert format_custom_chroma_kind('#FF00FF') == 'chroma_key:#ff00ff'
    assert parse_chroma_key_color('chroma_key:#zzzzzz') is None
    with pytest.raises(ValueError):
        format_custom_chroma_kind('not-a-color')

    # Smart despill: green screen gets green despill; blue screen gets blue; magenta skips green/blue despill
    assert any('despill=type=green' in f for f in effect_filters([ClipEffect('g', 'chroma_key:#229944', 0.35)]))
    assert any('despill=type=blue' in f for f in effect_filters([ClipEffect('b', 'chroma_key:#1133cc', 0.35)]))
    mag_filters = effect_filters([ClipEffect('m', 'chroma_key:#ff00ff', 0.35)])
    assert any('colorkey=color=0xff00ff' in f for f in mag_filters)
    assert not any('despill=' in f for f in mag_filters)

    # Real V2 custom magenta screen (#ff00ff left / #00ffff right) over V1 pure yellow (#ffff00)
    bg_path = _make_solid_clip(tmp_path / 'bg_yellow.mp4', '0xffff00')
    fg_path = tmp_path / 'fg_magenta_cyan.mp4'
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', 'color=c=0xff00ff:s=80x120:r=24:d=0.333333',
        '-f', 'lavfi', '-i', 'color=c=0x00ffff:s=80x120:r=24:d=0.333333',
        '-filter_complex', '[0:v][1:v]hstack=inputs=2[v]',
        '-map', '[v]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '10',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(fg_path),
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    m_bg = _media_for(bg_path, 'm_bg')
    m_fg = _media_for(fg_path, 'm_fg')

    project = Project(
        width=160, height=120, fps_num=24, fps_den=1,
        media=[m_bg, m_fg],
        clips=[
            Clip('bg', 'm_bg', 0, 0, 0, 6),
            Clip('fg', 'm_fg', 1, 0, 0, 6,
                 effects=[ClipEffect('mag', 'chroma_key:#ff00ff', 0.35, True, 1.0, 1.0)]),
        ],
    )
    # 1) Real Alpha Matte frame inspection (left half black=transparent, right half white=opaque)
    matte_img, stats = render_chroma_matte_frame(project, 'fg', 2)
    assert not matte_img.isNull() and (matte_img.width(), matte_img.height()) == (160, 120)
    assert 40.0 <= stats['foreground_pct'] <= 60.0
    assert 40.0 <= stats['background_pct'] <= 60.0
    assert matte_img.pixelColor(30, 60).red() <= 15
    assert matte_img.pixelColor(130, 60).red() >= 240

    # 2) Real MP4 export reveals yellow on keyed magenta left and keeps cyan on right
    engine = RenderEngine()
    try:
        out_mp4 = tmp_path / 'magenta_keyed.mp4'
        engine.render(project, str(out_mp4), export_profile='h264_8bit')
        frame = _decode_first_frame_rgb(out_mp4, 160, 120)
    finally:
        engine.close()
    left_px = frame[60, 30]
    right_px = frame[60, 130]
    assert left_px[0] > 200 and left_px[1] > 200 and left_px[2] < 45, f'Expected yellow left, got {left_px}'
    assert right_px[1] > 200 and right_px[2] > 200 and right_px[0] < 45, f'Expected cyan right, got {right_px}'


def test_real_rgb_split_film_grain_and_directional_blur(tmp_path):
    # Create a crisp 160x120 white vertical bar (x=76..84) on black background
    bar_path = tmp_path / 'white_bar.mp4'
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'lavfi', '-i', 'color=c=black:s=160x120:r=24:d=0.25',
        '-vf', 'drawbox=x=76:y=16:w=8:h=88:color=white:t=fill',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '8',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(bar_path),
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    m_bar = _media_for(bar_path, 'm_bar')

    # Flat mid-gray clip for film grain test
    gray_path = _make_solid_clip(tmp_path / 'flat_gray.mp4', '0x808080')
    m_gray = _media_for(gray_path, 'm_gray')

    engine = RenderEngine()
    try:
        # 1) RGB Split shifts red right (+px) and blue left (-px)
        p_rgb = Project(width=160, height=120, fps_num=24, fps_den=1, media=[m_bar],
                        clips=[Clip('c1', 'm_bar', 0, 0, 0, 5,
                                    effects=[ClipEffect('rgb', 'rgb_split', 0.40, True, 1.0, 1.0)])])
        with pytest.raises(ValueError, match='ProRes 10-bit SDR export'):
            validate_export_profile(p_rgb, 'prores_422_hq_10bit')
        out_rgb = tmp_path / 'rgb_split.mp4'
        engine.render(p_rgb, str(out_rgb), export_profile='h264_8bit')
        img_rgb = _decode_first_frame_rgb(out_rgb, 160, 120)
        # Left of bar (x=67) should have strong blue fringe; right of bar (x=92) strong red fringe
        assert img_rgb[60, 67, 2] > 140 and img_rgb[60, 67, 0] < 60, f'Left blue fringe={img_rgb[60, 67]}'
        assert img_rgb[60, 92, 0] > 140 and img_rgb[60, 92, 2] < 60, f'Right red fringe={img_rgb[60, 92]}'

        # 2) Film Grain adds organic texture to flat mid-gray
        p_grain = Project(width=160, height=120, fps_num=24, fps_den=1, media=[m_gray],
                          clips=[Clip('c1', 'm_gray', 0, 0, 0, 5,
                                      effects=[ClipEffect('gr', 'film_grain', 0.45, True, 1.0, 1.0)])])
        out_grain = tmp_path / 'film_grain.mp4'
        engine.render(p_grain, str(out_grain), export_profile='h264_8bit')
        img_grain = _decode_first_frame_rgb(out_grain, 160, 120).astype(np.float32)
        assert img_grain[20:100, 20:140, 0].std() > 2.0

        # 3) Directional Blur (radius=1.0 -> 0 deg horizontal) streaks bar horizontally
        p_dblur = Project(width=160, height=120, fps_num=24, fps_den=1, media=[m_bar],
                          clips=[Clip('c1', 'm_bar', 0, 0, 0, 5,
                                      effects=[ClipEffect('db', 'directional_blur', 0.50, True, 1.0, 1.0)])])
        out_dblur = tmp_path / 'dblur.mp4'
        engine.render(p_dblur, str(out_dblur), export_profile='h264_8bit')
        img_dblur = _decode_first_frame_rgb(out_dblur, 160, 120)
        # Horizontal streak reaches x=64 and x=96 while staying black above the bar (y=4)
        assert img_dblur[60, 66, 0] > 18 and img_dblur[60, 94, 0] > 18, f'Streaks={img_dblur[60, 66]}, {img_dblur[60, 94]}'
        assert img_dblur[4, 80, 0] < 15
    finally:
        engine.close()


def test_three_stacked_chroma_keys_use_unique_pads_and_preserve_matte(tmp_path):
    # 4-quadrant foreground: TL green, TR blue, BL magenta, BR cyan (kept opaque)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:60, :80] = (0, 255, 0)
    frame[:60, 80:] = (0, 0, 255)
    frame[60:, :80] = (255, 0, 255)
    frame[60:, 80:] = (0, 255, 255)
    fg_path = tmp_path / 'quad_fg.mp4'
    cmd = [
        ffmpeg_binary(), '-hide_banner', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '160x120', '-r', '24', '-i', 'pipe:0',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '8',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
        str(fg_path),
    ]
    assert subprocess.run(cmd, input=frame.tobytes() * 6, capture_output=True).returncode == 0
    bg_path = _make_solid_clip(tmp_path / 'red_bg.mp4', '0xff0000', frames=6)
    m_bg = _media_for(bg_path, 'm_bg')
    m_fg = _media_for(fg_path, 'm_fg')

    effects = [
        ClipEffect('k1', 'chroma_key_green', 0.35, True, 0.25, 0.25),
        ClipEffect('k2', 'chroma_key_blue', 0.35, True, 0.25, 0.25),
        ClipEffect('k3', 'chroma_key:#ff00ff', 0.35, True, 0.25, 0.25),
    ]
    joined = ','.join(effect_filters(effects))
    assert '[prior_key_1]' in joined and '[prior_key_2]' in joined
    assert '[new_key_1]' in joined and '[new_key_2]' in joined

    project = Project(
        width=160, height=120, fps_num=24, fps_den=1,
        media=[m_bg, m_fg],
        clips=[Clip('bg', 'm_bg', 0, 0, 0, 6), Clip('fg', 'm_fg', 1, 0, 0, 6, effects=effects)],
    )
    snap = capture_final_frame_preview(project, 2)
    preview = np.frombuffer(snap.rgb_bytes, dtype=np.uint8).reshape(120, 160, 3)
    engine = RenderEngine()
    try:
        out_mp4 = tmp_path / 'triple_key.mp4'
        engine.render(project, str(out_mp4), export_profile='h264_8bit')
        exported = _decode_first_frame_rgb(out_mp4, 160, 120)
    finally:
        engine.close()

    for img in (preview, exported):
        # TL (green), TR (blue), BL (magenta) all keyed out -> reveal V1 pure red
        for py, px in ((30, 40), (30, 120), (90, 40)):
            p = img[py, px]
            assert p[0] > 200 and p[1] < 45 and p[2] < 45, f'Expected red bg at ({px},{py}), got {p}'
        # BR (cyan) preserved opaque
        br = img[90, 120]
        assert br[1] > 200 and br[2] > 200 and br[0] < 45, f'Expected cyan fg at BR, got {br}'
