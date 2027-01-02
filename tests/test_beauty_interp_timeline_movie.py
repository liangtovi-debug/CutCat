"""End-to-end verification for Picture rename, Frame Interpolation, Wink Beauty Studio,
CapCut-style Timeline (ruler markers, no empty subtitle/sticker/FX tracks, clip badges),
and Unrestricted AI-decided One-Click Movie duration.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtWidgets import QApplication

from lumen import media_process as subprocess
from lumen.beauty import BEAUTY_FIELDS, BeautySettings, WINK_BEAUTY_PRESETS, beauty_filters
from lumen.i18n import set_locale, tr
from lumen.media import ffmpeg_binary, probe
from lumen.model import Caption, Clip, ClipEffect, Editor, Media, Overlay, Project, TimelineMarker
from lumen.movie_intent import MovieIntent, MovieIntentError, parse_movie_intent
from lumen.movie_model_plan import Candidate, PlanInput, build_model_movie, build_spoken_fallback
from lumen.movie_tools import MovieToolSpec, normalize_tool_result
from lumen.quick_movie import MAX_DRAFT_SECONDS, build_movie_draft
from lumen.render import RenderEngine, RenderError
from lumen.ui import MainWindow
from lumen.ui_timeline_marker_band import (
    MARKER_BAND_BOTTOM, MARKER_BAND_TOP, marker_at, marker_band_top, marker_rect,
)


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _make_sample_video(path: Path, seconds: float = 1.0, fps: int = 24) -> Path:
    subprocess.run(
        [
            ffmpeg_binary(), '-y', '-v', 'error', '-nostdin',
            '-f', 'lavfi', '-i', f'testsrc2=size=320x180:rate={fps}:duration={seconds}',
            '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={seconds}',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
            str(path),
        ],
        check=True, timeout=30,
    )
    return path


def _make_window(tmp_path: Path, project: Project | None = None, lang: str = 'zh-CN') -> MainWindow:
    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'simple')
    w = MainWindow(
        workspace_settings=settings,
        ui_language=lang,
        recovery_root=tmp_path / 'recovery',
        initial_project=project,
    )
    w.resize(1360, 860)
    w.show()
    QApplication.instance().processEvents()
    return w


def test_side_tabs_order_picture_rename_and_beauty_both_modes(app, tmp_path):
    w = _make_window(tmp_path, lang='zh-CN')
    try:
        # Studio 2.2: Right Inspector holds 5 flat direct property tabs (Picture / Grade / Beauty / Audio / Mask),
        # while Asset Libraries (Media / SFX / Captions / Stickers / Effects / AI) live on the Left Rail.
        zh_labels = [w.side_tabs.tabText(i) for i in range(w.side_tabs.count())]
        assert zh_labels == ['画面', '调色', '美颜', '音频', '蒙版']
        assert [w.studio_rail_buttons[k].text() for k in ('media', 'sounds', 'captions', 'stickers', 'effects', 'ai')] == [
            '媒体', '音效', '字幕', '贴纸', '特效', 'AI'
        ]

        beauty_idx = w.side_tabs.indexOf(w.beauty_panel)
        audio_idx = w.side_tabs.indexOf(w.audio_panel)
        assert audio_idx == beauty_idx + 1

        # Both Beauty (Right Inspector) and Effects (Left Asset Rail) remain visible in Simple & Professional modes
        for mode in ('simple', 'professional'):
            w.set_workspace_mode(mode, persist=False)
            app.processEvents()
            assert w.side_tabs.isTabVisible(beauty_idx)
            assert w.studio_rail_buttons['effects'].isVisible()

        # Effects no longer includes face_fx (moved to Beauty tab)
        assert 'face_fx' not in w.effect_cat_buttons
        assert list(w.effect_cat_buttons.keys()) == ['all', 'video_fx', 'portrait_fx', 'transitions', 'ae_plugins']
        effect_kinds = [w.effect_kind.itemData(i) for i in range(w.effect_kind.count())]
        for moved in ('portrait_soften', 'face_brighten', 'face_clarity'):
            assert moved not in effect_kinds

        # English locale tab & rail labels
        w.set_ui_language('en', persist=False)
        app.processEvents()
        en_labels = [w.side_tabs.tabText(i) for i in range(w.side_tabs.count())]
        assert en_labels == ['Picture', 'Grade', 'Beauty', 'Audio', 'Mask']
        assert [w.studio_rail_buttons[k].text() for k in ('media', 'sounds', 'captions', 'stickers', 'effects', 'ai')] == [
            'Media', 'SFX', 'Captions', 'Stickers', 'Effects', 'AI'
        ]
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_wink_beauty_model_ui_sync_lock_and_real_ffmpeg(app, tmp_path):
    clip_path = _make_sample_video(tmp_path / 'portrait.mp4', seconds=0.6, fps=24)
    media = probe(clip_path)
    proj = Project(
        width=320, height=180, fps_num=24, media=[media],
        clips=[
            Clip('c1', media.id, 0, 0, 0, 14),
            Clip('c2', media.id, 0, 14, 0, 14),
        ],
    )
    # Default beauty omitted from JSON for backward compatibility
    d0 = proj.to_dict()
    assert 'beauty' not in d0['clips'][0]
    assert 'frame_interpolation' not in d0['clips'][0]

    w = _make_window(tmp_path, project=proj, lang='zh-CN')
    try:
        w.select_clip('c1')
        w.side_tabs.setCurrentWidget(w.beauty_panel)
        app.processEvents()

    # Verify all 7 Wink v3 recipes and the expanded anatomical detail sliders exist
        assert w.beauty_preset_gallery.count() == 7
        assert set(w.beauty_sliders.keys()) == set(BEAUTY_FIELDS)
        assert len(BEAUTY_FIELDS) == 35
        assert list(w.beauty_sub_buttons.keys()) == ['skin', 'reshape', 'makeup', 'hd']

        # Apply Wink preset -> 1 Undo step
        undo_before = len(w.editor._undo)
        assert w.apply_beauty_preset('peach_vitality')
        assert len(w.editor._undo) == undo_before + 1
        c1 = w.project.clips[0]
        assert c1.beauty.is_active()
        assert c1.beauty.rosy == pytest.approx(0.45)
        assert c1.beauty.glow == pytest.approx(0.28)

        # JSON round-trip preserves BeautySettings exactly
        reloaded = Project.from_dict(w.project.to_dict())
        assert reloaded.clips[0].beauty == c1.beauty

        # Slider commit updates in 1 Undo step
        w._on_beauty_slider_committed('slim_face', 0.36)
        assert w.project.clips[0].beauty.slim_face == pytest.approx(0.36)
        w.undo()
        assert w.project.clips[0].beauty.slim_face == pytest.approx(0.0)

        # Sync to track copies beauty to c2 in 1 Undo step
        assert w.sync_beauty_to_track()
        assert w.project.clips[1].beauty == w.project.clips[0].beauty
        w.undo()
        assert not w.project.clips[1].beauty.is_active()

        # Track edit lock disables beauty editing controls while keeping sub-tabs navigable
        w.toggle_track_edit_lock(0, True)
        app.processEvents()
        assert not w.beauty_enabled.isEnabled()
        assert not w.beauty_sliders['smooth'].isEnabled()
        assert w.beauty_sub_buttons['reshape'].isEnabled()
        w.toggle_track_edit_lock(0, False)
        app.processEvents()

        # Real FFmpeg render with Wink portrait beauty (including water glow screen blend)
        out_mp4 = tmp_path / 'beauty_out.mp4'
        engine = RenderEngine(timeout=45)
        try:
            rendered = engine.render(w.project, out_mp4)
            assert rendered.is_file() and rendered.stat().st_size > 1024
            # Portrait edits now run inside the full RGB16 bridge. Require
            # real 10-bit frames and keep the independent range prohibition.
            from test_color_highbit_reference import PROFILE, video_metadata, yuv422
            prores_out = tmp_path / 'beauty_prores.mov'
            engine.render(w.project, prores_out, export_profile=PROFILE)
            metadata = video_metadata(prores_out)
            assert (metadata['codec_name'], metadata['profile']) == ('prores', 'HQ')
            y, _, _ = yuv422(prores_out, 320, 180)
            assert y.shape == (28, 180, 320)
            bounded = tmp_path / 'beauty_range.mov'
            with pytest.raises(RenderError, match='ProRes.*whole timeline'):
                engine.render(w.project, bounded, export_profile=PROFILE, frame_window=(0, 14))
            assert not bounded.exists()
        finally:
            engine.close()

        # Reset beauty works cleanly
        assert w.reset_clip_beauty()
        assert w.project.clips[0].beauty.is_default()
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_frame_interpolation_ui_undo_json_and_real_ffmpeg(app, tmp_path):
    clip_path = _make_sample_video(tmp_path / 'motion.mp4', seconds=0.5, fps=24)
    media = probe(clip_path)
    proj = Project(
        width=320, height=180, fps_num=24, media=[media],
        clips=[Clip('c1', media.id, 0, 0, 0, 12)],
    )
    w = _make_window(tmp_path, project=proj, lang='zh-CN')
    try:
        w.select_clip('c1')
        app.processEvents()
        assert list(w.interp_buttons.keys()) == ['none', 'blend', 'optical_flow']
        assert w.interp_buttons['none'].isChecked()

        # Slow down to 0.5x and enable blend / optical_flow frame interpolation
        w.editor.set_clip_speed('c1', Fraction(1, 2))
        w.refresh()

        undo_before = len(w.editor._undo)
        w.apply_frame_interpolation('blend')
        assert len(w.editor._undo) == undo_before + 1
        assert w.project.clips[0].frame_interpolation == 'blend'
        assert w.interp_buttons['blend'].isChecked()

        # JSON round-trip preserves frame_interpolation
        d = w.project.to_dict()
        assert d['clips'][0]['frame_interpolation'] == 'blend'
        assert Project.from_dict(d).clips[0].frame_interpolation == 'blend'

        engine = RenderEngine(timeout=60)
        try:
            out_blend = engine.render(w.project, tmp_path / 'interp_blend.mp4')
            assert out_blend.is_file() and out_blend.stat().st_size > 1024

            w.apply_frame_interpolation('optical_flow')
            assert w.project.clips[0].frame_interpolation == 'optical_flow'
            assert w.interp_buttons['optical_flow'].isChecked()
            out_flow = engine.render(w.project, tmp_path / 'interp_flow.mp4')
            assert out_flow.is_file() and out_flow.stat().st_size > 1024
        finally:
            engine.close()

        w.undo()
        assert w.project.clips[0].frame_interpolation == 'blend'
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_capcut_timeline_no_empty_tracks_ruler_markers_and_clip_badges(app, tmp_path):
    media = Media('m1', str(tmp_path / 'unused.mp4'), 'Scene.mp4', 10.0, 640, 360, True, True)
    clip = Clip(
        'c1', 'm1', 0, 0, 0, 90,
        effects=[ClipEffect('fx1', 'dream_glow', 0.4)],
        frame_interpolation='optical_flow',
        beauty=BeautySettings(**WINK_BEAUTY_PRESETS['natural_clear']),
    )
    proj = Project(
        media=[media],
        clips=[clip],
        timeline_markers=[TimelineMarker('mk1', 'Beat Drop', '', 'cyan', 30)],
    )
    w = _make_window(tmp_path, project=proj, lang='zh-CN')
    try:
        tl = w.timeline
        # 1. Markers live directly on the top ruler (y = 0..33)
        assert MARKER_BAND_TOP == 0 and MARKER_BAND_BOTTOM == 33
        assert marker_band_top(tl) == 0
        mrect = marker_rect(tl, proj.timeline_markers[0])
        assert not mrect.isEmpty() and mrect.top() >= 0 and mrect.bottom() <= 33
        assert marker_at(tl, mrect.center()).id == 'mk1'

        # 2. Center-anchored layout reserves open upper/lower drop space without extra empty overlay tracks
        assert tl.upper_lane_count() == 1
        assert tl.minimumHeight() == tl.min_content_height()

        # 3. Paint renders cleanly with active Beauty + FX + Interp clip badges & ruler marker
        assert not tl.grab().isNull()

        # 4. Adding overlapping caption & overlay dynamically stacks them cleanly inside unified upper lanes above V1
        w.project.captions.append(Caption('cap1', 10, 40, 'Hello Unified'))
        w.project.overlays.append(Overlay('ov1', '/tmp/sticker.png', 'digest', 15, 35))
        w.refresh()
        app.processEvents()
        cap_r = tl.caption_rect(w.project.captions[0])
        ov_r = tl.overlay_rect(w.project.overlays[0])
        assert cap_r.height() == 26 and ov_r.height() == 26
        assert cap_r.bottom() <= tl.main_track_y()
        assert ov_r.bottom() <= tl.main_track_y()
        assert not cap_r.intersects(ov_r)
        assert tl.upper_lane_count() == 2
        assert tl.minimumHeight() == tl.min_content_height()
        assert not tl.grab().isNull()
    finally:
        w.dirty = False
        w.close()
        app.processEvents()


def test_unrestricted_one_click_movie_and_ai_autonomous_duration(tmp_path):
    # Create two local dummy files with 45s metadata duration (90s total)
    p1 = tmp_path / 'a.mp4'; p1.write_bytes(b'stub')
    p2 = tmp_path / 'b.mp4'; p2.write_bytes(b'stub')
    m1 = Media('m1', str(p1), 'A.mp4', 45.0, 1280, 720, True, True)
    m2 = Media('m2', str(p2), 'B.mp4', 45.0, 1280, 720, True, True)
    src = Project(width=1280, height=720, fps_num=30, media=[m1, m2])

    # Quick assembly default (seconds=None) preserves complete 90s length (NO 30s cutoff!)
    assert MAX_DRAFT_SECONDS == 3600
    draft = build_movie_draft(src, ['m1', 'm2'])
    assert draft.duration_frames == 90 * 30

    # Explicit multi-minute duration accepted, >3600 rejected
    draft_180 = build_movie_draft(src, ['m1', 'm2'], seconds=180)
    assert draft_180.duration_frames == 90 * 30
    with pytest.raises(ValueError, match='3600'):
        build_movie_draft(src, ['m1', 'm2'], seconds=3601)

    # Intent parser allows multi-minute requests and rejects >3600
    assert parse_movie_intent('剪成3分钟横屏') == MovieIntent(180, 'landscape', False)
    with pytest.raises(MovieIntentError) as exc:
        parse_movie_intent('3601秒')
    assert exc.value.code == 'invalid_duration'

    # AI model planner allows arbitrary autonomous duration (e.g. 75s) when automatic=True!
    cands = (
        Candidate(1, 0, 0, 45 * 30, 'Opening scene'),
        Candidate(2, 1, 0, 30 * 30, 'Climax scene'),
    )
    st1, st2 = p1.stat(), p2.stat()
    fps_fp = ((st1.st_size, st1.st_mtime_ns, st1.st_ino), (st2.st_size, st2.st_mtime_ns, st2.st_ino))
    plan = PlanInput(src, cands, fps_fp, 'prompt')
    ai_draft = build_model_movie(
        plan,
        json.dumps({'segments': [1, 2], 'seconds': 75, 'orientation': 'keep', 'captions': False}),
        automatic=True,
    )
    assert ai_draft.duration_frames == 75 * 30

    # Spoken fallback does NOT cut off at 30 seconds
    fb = build_spoken_fallback(plan)
    assert fb.duration_frames == 75 * 30

    # Tool contract allows AI-chosen seconds up to 3600
    spec = MovieToolSpec('speech', '{}')
    res = json.loads(normalize_tool_result(spec, [(
        'create_edit_draft',
        {'segments': [1, 2], 'seconds': 185, 'orientation': 'keep', 'captions': False},
    )]))
    assert res['seconds'] == 185
    with pytest.raises(ValueError):
        normalize_tool_result(spec, [(
            'create_edit_draft',
            {'segments': [1], 'seconds': 3601, 'orientation': 'keep', 'captions': False},
        )])


def test_narrow_320px_zero_horizontal_overflow_picture_beauty_effects(app, tmp_path):
    media = Media('m1', str(tmp_path / 'unused.mp4'), 'Scene.mp4', 10.0, 640, 360, True, True)
    proj = Project(media=[media], clips=[Clip('c1', 'm1', 0, 0, 0, 60)])
    w = _make_window(tmp_path, project=proj, lang='zh-CN')
    try:
        w.select_clip('c1')
        w.set_workspace_mode('professional', persist=False)
        w.side_tabs.setFixedWidth(320)
        for lang in ('zh-CN', 'en'):
            w.set_ui_language(lang, persist=False)
            panels = (w.inspector, w.beauty_panel, w.clip_effects_panel) if lang == 'zh-CN' else (w.beauty_panel, w.clip_effects_panel)
            for panel in panels:
                w.side_tabs.setCurrentWidget(panel)
                app.processEvents()
                if panel is w.beauty_panel:
                    for sub in ('skin', 'reshape', 'makeup', 'hd'):
                        w._select_beauty_subtab(sub)
                        app.processEvents()
                        assert panel.horizontalScrollBar().maximum() == 0, f'Overflow in beauty/{sub} ({lang})'
                else:
                    assert panel.horizontalScrollBar().maximum() == 0, f'Overflow in {panel.objectName()} ({lang})'
    finally:
        w.dirty = False
        w.close()
        app.processEvents()
