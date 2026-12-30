"""Tests for 6-layer flower text engine, anim-seq cache pool, drive path repair,
7-metric playback telemetry, grouped undo, and undo clip-selection restoration.
"""
import time
import numpy as np

from lumen.anim_seq_cache import AnimSeqCachePool
from lumen.drive_path_repair import repair_relocated_media_paths
from lumen.flower_text_engine import (
    BlockBgLayer,
    BloomLayer,
    FLOWER_STYLE_PRESETS,
    FillColorLayer,
    FlowerTextStyle,
    ShadowLayer,
    SingleCharBgLayer,
    StrokeLayer,
    render_flower_text_rgba,
)
from lumen.model import Editor, Grade, Media, Project
from lumen.playback_telemetry import PlaybackTelemetry


def test_flower_text_6_layers_presets_and_serialization():
    style = FlowerTextStyle(
        font_size=36,
        arc_curve_angle=18.0,
        block_bg=BlockBgLayer(enabled=True, fill_mode='gradient', color='#111827', color_end='#312E81'),
        single_char_bg=SingleCharBgLayer(enabled=True, color='#7C3AED'),
        shadow=ShadowLayer(enabled=True, color='#000000', distance=4.0, feather=3.0, use_diffuse=True),
        stroke=StrokeLayer(enabled=True, color='#0F172A', width=2, position='outer'),
        fill=FillColorLayer(fill_mode='gradient', color='#38BDF8', color_end='#F472B6'),
        bloom=BloomLayer(enabled=True, color='#38BDF8', degree=6.0, dir_x=2.0, dir_y=-1.0, opacity=0.85, range_px=6.0, strength=1.4),
    )
    restored = FlowerTextStyle.from_dict(style.to_dict())
    assert restored == style

    img = render_flower_text_rgba('CutCat 剪辑猫', style)
    assert img.ndim == 3 and img.shape[2] == 4 and img.dtype == np.uint8
    assert img.shape[0] >= 32 and img.shape[1] >= 64
    assert int(img[..., 3].max()) > 200  # non-empty rendered alpha

    for preset_name, preset in FLOWER_STYLE_PRESETS.items():
        rendered = render_flower_text_rgba('Studio', preset)
        assert rendered.shape[2] == 4 and int(rendered[..., 3].max()) > 150, preset_name


def test_anim_seq_cache_pool_lru_preload_and_switch_eviction():
    pool = AnimSeqCachePool(capacity=4, max_memory_bytes=2 * 1024 * 1024, async_preload_count=2, clear_on_switch=True)
    loads = []

    def loader(idx: int):
        loads.append(idx)
        return np.full((32, 32, 4), idx % 255, dtype=np.uint8)

    try:
        f0 = pool.get_frame('sticker_a', 0, loader, total_frames=6)
        assert int(f0[0, 0, 0]) == 0
        pool.wait_preload(timeout=2.0)

        # Frames 1 and 2 should already be preloaded -> instant cache hits!
        f1 = pool.get_frame('sticker_a', 1, loader, total_frames=6)
        assert int(f1[0, 0, 0]) == 1
        st = pool.stats()
        assert st.hits >= 1
        assert st.cached_frames <= 4

        # Switching to sticker_b with clear_on_switch=True clears old sequence entries
        f0_b = pool.get_frame('sticker_b', 0, loader, total_frames=3)
        assert int(f0_b[0, 0, 0]) == 0
        st_b = pool.stats()
        assert st_b.active_sequence == 'sticker_b'
        assert st_b.hit_rate > 0.0
    finally:
        pool.close()


def test_drive_path_repair_remaps_drive_and_project_relative(tmp_path):
    fake_h = tmp_path / 'DriveH'
    relocated = fake_h / 'nini' / 'video' / 'C9915.MP4'
    relocated.parent.mkdir(parents=True)
    relocated.write_bytes(b'mp4data')

    proj_dir = tmp_path / 'MyProject'
    local_media = proj_dir / 'media' / 'bgm.wav'
    local_media.parent.mkdir(parents=True)
    local_media.write_bytes(b'wavdata')
    proj_file = proj_dir / 'edit.lumen'

    proj = Project()
    proj.media.append(Media(id='m1', name='C9915.MP4', path=r'Z:\nini\video\C9915.MP4', duration=5.0, width=1920, height=1080))
    proj.media.append(Media(id='m2', name='bgm.wav', path=r'Y:\old_folder\bgm.wav', duration=3.0, has_video=False, has_audio=True))
    proj.media.append(Media(id='m3', name='unc.mp4', path=r'\\server\share\unc.mp4', duration=2.0))

    # Dry-run checks without mutating
    dry = repair_relocated_media_paths(proj, project_path=proj_file, candidate_roots=[fake_h], dry_run=True)
    assert dry.repaired_count == 2
    assert proj.media[0].path == r'Z:\nini\video\C9915.MP4'

    # Real repair remaps both local assets and refuses UNC network path
    rep = repair_relocated_media_paths(proj, project_path=proj_file, candidate_roots=[fake_h])
    assert rep.repaired_count == 2
    assert proj.media[0].path == str(relocated)
    assert proj.media[1].path == str(local_media)
    assert len(rep.still_missing) == 1
    assert rep.still_missing[0] == r'\\server\share\unc.mp4'


def test_playback_telemetry_all_7_metrics():
    tel = PlaybackTelemetry(window_samples=32)
    tel.mark_play_start(now=100.0)
    tel.record_frame(render_ms=4.0, decode_ms=2.0, prefetch_latency_ms=1.5, skipped=0, now=100.04)
    tel.record_frame(render_ms=8.0, decode_ms=3.5, prefetch_latency_ms=2.5, skipped=1, now=100.08)
    tel.record_frame(render_ms=12.0, decode_ms=5.0, prefetch_latency_ms=4.0, skipped=0, now=100.12)
    tel.mark_seek_start(now=101.0)
    seek_ms = tel.mark_seek_done(now=101.035)
    assert abs(seek_ms - 35.0) < 1e-4

    snap = tel.snapshot()
    d = snap.to_dict()
    assert abs(d['first_frame_ms'] - 40.0) < 0.2
    assert d['worst_frame_render_ms'] == 12.0
    assert d['worst_decode_ms'] == 5.0
    assert d['dropped_frames'] == 1
    assert d['rendered_frames'] == 3
    assert d['worst_prefetch_latency_ms'] == 4.0
    assert abs(d['live_fps'] - 25.0) < 0.2
    assert abs(d['last_seek_done_ms'] - 35.0) < 0.2


def test_grouped_undo_collapses_interactive_edits():
    proj = Project()
    proj.media.append(Media(id='m1', name='clip.mp4', path='clip.mp4', duration=4.0, width=1280, height=720))
    ed = Editor(proj)
    clip = ed.add_clip('m1', track=0)
    assert len(ed._undo) == 1

    # Dragging exposure slider 5 times inside one undo_group creates only 1 undo step
    with ed.undo_group():
        for val in (0.1, 0.2, 0.3, 0.4, 0.5):
            ed.update_clip(clip.id, grade=Grade(exposure=val))

    assert len(ed._undo) == 2
    assert ed.project.clips[0].grade.exposure == 0.5

    # Single undo reverts the entire drag back to exposure=0.0
    assert ed.undo() is True
    assert ed.project.clips[0].grade.exposure == 0.0
    assert ed.redo() is True
    assert ed.project.clips[0].grade.exposure == 0.5


def test_mainwindow_undo_delete_auto_selects_restored_clip():
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow

    QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.editor.project.media.append(
            Media(id='m1', name='sample.mp4', path='sample.mp4', duration=4.0, width=1280, height=720)
        )
        clip = win.editor.add_clip('m1', track=0)
        win.refresh()
        win.select_clip(clip.id)
        assert tuple(win.selected_clip_ids) == (clip.id,)

        win.delete_selected()
        assert len(win.project.clips) == 0
        assert tuple(win.selected_clip_ids) == ()

        win.undo()
        assert len(win.project.clips) == 1
        assert tuple(win.selected_clip_ids) == (clip.id,)
    finally:
        win.dirty = False
        win.close()
        win.deleteLater()
        QApplication.processEvents()

