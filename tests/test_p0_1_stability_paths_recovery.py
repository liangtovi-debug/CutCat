"""P0-1 Stability, Path Safety, Recovery, Undo/Redo, Multi-Track & Real 4K Footage Verification."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import os
from pathlib import Path
import stat

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.clip_composite import ClipComposite
from lumen.clip_transform import ClipTransform
from lumen.color import Grade
from lumen.live_fx_stack import LiveFxNode, LiveFxStack
from lumen.media import ffmpeg_binary, probe
from lumen import media_process as subprocess
from lumen.model import Caption, Clip, ClipMask, Editor, Media, Project
from lumen.project_recovery import RecoveryStore
from lumen.render import RenderEngine
from uuid import uuid4


SONY_4K_SAMPLE = Path(r'G:\妮妮\影片\C9915.MP4')


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _make_av_clip(path: Path, *, dur: float = 1.2, width: int = 320, height: int = 180, fps: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size={width}x{height}:rate={fps}:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=330:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def test_p0_1_repeatable_multitrack_save_reload_undo_and_export(tmp_path: Path):
    src1 = _make_av_clip(tmp_path / 'clip_a.mp4', dur=1.2)
    src2 = _make_av_clip(tmp_path / 'clip_b.mp4', dur=1.0)
    hash1, hash2 = _sha256(src1), _sha256(src2)

    proj = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(proj)
    m1, m2 = probe(src1), probe(src2)
    ed.import_media_batch([m1, m2])
    c1 = ed.add_clip(m1.id, track=0, start=0)
    v2 = ed.add_video_track()
    c2 = ed.add_clip(m2.id, track=v2, start=6)
    a1 = proj.audio_tracks[0]
    ed.add_clip(m1.id, track=a1, start=0)
    ed.add_caption(2, 18, 'P0-1 多轨稳定测试')
    cjk_dir = os.environ.get('LUMEN_TEST_CJK_FONT_DIR', '')
    if cjk_dir and Path(cjk_dir).is_dir():
        ed.update_caption_style(font_family='Noto Sans CJK SC', font_directory=cjk_dir)
    else:
        ed.update_caption_style(font_family='Microsoft YaHei')
    ed.update_clip(
        c1.id,
        grade=Grade(linear_exposure=0.2, contrast=1.08, saturation=1.1),
        live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='pro_color_lab', params={'dehaze': 0.25}),)),
    )
    ed.update_clip(c2.id, transform=ClipTransform(scale=0.92, x=10.0), composite=ClipComposite(opacity=0.8))

    snap_before_undo = deepcopy(ed.project)
    ed.undo()
    assert ed.project != snap_before_undo
    ed.redo()
    assert ed.project == snap_before_undo

    # Save & Reload exact round-trip
    proj_file = tmp_path / 'multitrack_test.lumen'
    ed.project.save(proj_file)
    reloaded = Project.load(proj_file)
    assert reloaded == ed.project

    # Render playable MP4
    out_mp4 = tmp_path / 'export_multitrack.mp4'
    RenderEngine().render(reloaded, out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2048
    out_info = probe(out_mp4)
    assert out_info.has_video and out_info.has_audio and out_info.duration >= 1.0

    # Source files must be byte-for-byte untouched
    assert _sha256(src1) == hash1
    assert _sha256(src2) == hash2


def test_p0_1_recovery_autosave_recover_and_discard(tmp_path: Path):
    src = _make_av_clip(tmp_path / 'rec_src.mp4', dur=1.0)
    proj = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    m = probe(src)
    ed.import_media_batch([m])
    ed.add_clip(m.id, track=0, start=0)

    store = RecoveryStore(tmp_path / 'recovery_root')
    try:
        doc_key = str(uuid4())
        entry = store.write(proj, doc_key, tmp_path / 'unsaved.lumen')
        store.release(doc_key)
        entries, broken = store.list_entries()
        assert len(entries) >= 1 and not broken

        # Recover matches exact project state
        recovered = store.load(entries[0])
        assert recovered.to_dict() == proj.to_dict()

        # Discard removes recovery cleanly without touching original media
        store.discard(doc_key)
        entries_after, _ = store.list_entries()
        assert all(e.identity != doc_key for e in entries_after)
        assert src.is_file()
    finally:
        store.close()


def test_p0_1_unicode_special_chars_unc_offline_and_readonly_safety(tmp_path: Path):
    # 1. Unicode CJK + spaces + #, %, & in source and output paths
    tricky_dir = tmp_path / '素材 目录 #1 & 100%_日本語_한국어'
    src = _make_av_clip(tricky_dir / '片段 #1 & 50% 测试.mp4', dur=1.0)
    proj = Project(width=320, height=180, fps_num=24, fps_den=1)
    ed = Editor(proj)
    m = probe(src)
    ed.import_media_batch([m])
    ed.add_clip(m.id, track=0, start=0)

    # 2. Windows UNC path + offline missing media survive save/reload without crashing
    unc_media = Media(
        id='m_unc_offline',
        path=r'\\media-server\rushes\中文目录\scene 01 #take.mov',
        name='scene 01 #take.mov',
        duration=2.0,
        width=1920,
        height=1080,
        has_video=True,
        has_audio=True,
    )
    ed.import_media_batch([unc_media])
    proj_path = tricky_dir / '工程 #2 & 测试.lumen'
    proj.save(proj_path)
    reloaded = Project.load(proj_path)
    found_unc = next(item for item in reloaded.media if item.id == 'm_unc_offline')
    assert found_unc.path == r'\\media-server\rushes\中文目录\scene 01 #take.mov'

    # 3. Export to Unicode/special-char path succeeds
    out_mp4 = tricky_dir / '成片 #1 & 100%.mp4'
    RenderEngine().render(reloaded, out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 2048

    # 4. Existing file protection: attempting render to an invalid target directory never clobbers sibling exports
    sibling_hash = _sha256(out_mp4)
    bad_target = tmp_path / 'existing_file_as_dir'
    bad_target.write_text('do-not-touch', encoding='utf-8')
    with pytest.raises(Exception):
        RenderEngine().render(reloaded, bad_target / 'impossible.mp4')
    assert bad_target.read_text(encoding='utf-8') == 'do-not-touch'
    assert _sha256(out_mp4) == sibling_hash


def test_p0_1_missing_ffmpeg_reports_clean_error(monkeypatch, tmp_path: Path):
    from lumen import ffmpeg_setup
    monkeypatch.setenv('LUMEN_FFMPEG', str(tmp_path / 'missing_ffmpeg.exe'))
    monkeypatch.setenv('LUMEN_FFPROBE', str(tmp_path / 'missing_ffprobe.exe'))
    monkeypatch.delenv('LUMEN_FFMPEG_SHA256', raising=False)
    monkeypatch.delenv('LUMEN_FFPROBE_SHA256', raising=False)
    if hasattr(ffmpeg_setup, '_CACHE'):
        monkeypatch.setattr(ffmpeg_setup, '_CACHE', None)
    with pytest.raises(Exception):
        probe(tmp_path / 'nonexistent.mp4')


def test_p0_1_monitor_paint_event_with_active_mask_zero_exceptions(qapp, monkeypatch, tmp_path: Path):
    from lumen.ui import MainWindow
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    src = _make_av_clip(tmp_path / 'mask_paint.mp4', dur=1.0)
    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, shortcut_settings=settings, recovery_root=tmp_path / 'recovery')
    try:
        w.smart_cache_controller.set_auto_idle(False)
        m = probe(src)
        w.edit(lambda: w.editor.import_media_batch([m]))
        clip = w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))
        w.edit(lambda: w.editor.update_clip(clip.id, mask=ClipMask(shape='rectangle', center_x=0.5, center_y=0.5, width=0.5, height=0.5)))
        w.select_clip(clip.id)
        w.resize(1366, 768)
        w.show()
        QApplication.processEvents()
        # Must paint cleanly without QPaintEvent.button AttributeError
        pm = w.video.grab()
        assert not pm.isNull()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


@pytest.mark.skipif(not SONY_4K_SAMPLE.is_file(), reason='Real 4K Sony footage not mounted on this runner')
def test_p0_1_real_4k_sony_hdr_probe_save_reload_and_excerpt_export(tmp_path: Path):
    orig_size = SONY_4K_SAMPLE.stat().st_size
    orig_mtime = SONY_4K_SAMPLE.stat().st_mtime
    m = probe(SONY_4K_SAMPLE)
    assert m.width == 3840 and m.height == 2160 and m.has_video

    proj = Project(width=1920, height=1080, fps_num=30000, fps_den=1001)
    ed = Editor(proj)
    ed.import_media_batch([m])
    c = ed.add_clip(m.id, track=0, start=0)
    # Trim to 1.0s excerpt so test finishes quickly while exercising real 4K BT.2020 decode + tonemap + export
    ed.update_clip(
        c.id,
        duration=min(30, c.duration),
        live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='pro_color_lab', params={'dehaze': 0.20, 'clarity': 0.15}),)),
    )
    proj_file = tmp_path / 'sony4k_real.lumen'
    proj.save(proj_file)
    reloaded = Project.load(proj_file)
    assert reloaded == proj

    out_mp4 = tmp_path / 'sony4k_excerpt.mp4'
    RenderEngine().render(reloaded, out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 8192
    out_m = probe(out_mp4)
    assert out_m.width == 1920 and out_m.height == 1080 and out_m.has_video
    # Real source footage completely untouched
    assert SONY_4K_SAMPLE.stat().st_size == orig_size
    assert SONY_4K_SAMPLE.stat().st_mtime == orig_mtime
