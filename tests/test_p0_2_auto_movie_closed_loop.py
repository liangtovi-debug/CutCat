"""P0-2 End-to-End Beauty & Atmosphere One-Click Auto-Edit Closed-Loop Tests."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import wave

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.auto_movie_pipeline import (
    AUTO_CLIP_PREFIX,
    AUTO_MOVIE_MOODS,
    AutoMovieConfig,
    apply_auto_movie_plan,
    build_auto_movie_plan,
    detect_soundtrack_beats_sec,
)
from lumen.media import ffmpeg_binary, probe
from lumen import media_process as subprocess
from lumen.model import Editor, Media, Project
from lumen.ui import MainWindow
from lumen.ui_auto_movie_studio import AutoMovieStudioDialog

SONY_4K_SAMPLE = Path(r'G:\妮妮\影片\C9915.MP4')


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _make_clip(path: Path, *, dur: float = 2.5, expr: str = 'testsrc2', width: int = 320, height: int = 180) -> Path:
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'{expr}=size={width}x{height}:rate=24:duration={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def _make_beat_wav(path: Path, *, dur: float = 6.0, bpm: float = 120.0, sr: int = 24000) -> Path:
    n = int(dur * sr)
    sig = np.zeros(n, dtype=np.float32)
    step = int(round((60.0 / bpm) * sr))
    pulse_len = int(0.06 * sr)
    t = np.arange(pulse_len, dtype=np.float32) / float(sr)
    pulse = 0.85 * np.sin(2.0 * np.pi * 120.0 * t) * np.exp(-t * 35.0)
    for pos in range(0, n - pulse_len, step):
        sig[pos:pos + pulse_len] += pulse
    stereo = np.stack([sig, sig], axis=-1)
    i16 = np.clip(np.rint(stereo * 32767.0), -32768, 32767).astype('<i2')
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())
    return path


def test_p0_2_error_handling_empty_and_offline_media(tmp_path: Path):
    proj = Project(width=640, height=360, fps_num=24, fps_den=1)
    with pytest.raises(ValueError, match='No video media'):
        build_auto_movie_plan(proj, AutoMovieConfig())

    proj.media.append(Media('m_off', str(tmp_path / 'missing.mp4'), 'missing.mp4', 3.0, 640, 360, True, False))
    with pytest.raises(ValueError, match='offline|missing'):
        build_auto_movie_plan(proj, AutoMovieConfig())


def test_p0_2_distinct_moods_idempotent_double_run_undo_and_beats(tmp_path: Path):
    c1 = _make_clip(tmp_path / 'hero_sharp.mp4', dur=3.0, expr='testsrc2')
    c2 = _make_clip(tmp_path / 'soft_color.mp4', dur=3.0, expr='rgbtestsrc')
    c3 = _make_clip(tmp_path / 'grid_motion.mp4', dur=3.0, expr='smptebars')
    bgm = _make_beat_wav(tmp_path / 'beat_120.wav', dur=6.0, bpm=120.0)

    beats, bpm = detect_soundtrack_beats_sec(bgm)
    assert len(beats) >= 6
    assert 95.0 <= bpm <= 145.0

    proj = Project(width=640, height=360, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ed.import_media_batch([probe(c1), probe(c2), probe(c3), probe(bgm)])

    # Emotional mood without confirmation adds explicit notice
    emo_unconfirmed = build_auto_movie_plan(ed.project, AutoMovieConfig(mood='emotional', emotional_confirmed=False))
    assert any('Emotional montage' in w for w in emo_unconfirmed.warnings)
    assert emo_unconfirmed.config.generate_voiceover is False

    # Different moods produce distinct plans/pacing/grades and readable reports
    plans = {}
    for mk, *_ in AUTO_MOVIE_MOODS:
        p = build_auto_movie_plan(ed.project, AutoMovieConfig(mood=mk, emotional_confirmed=True))
        assert len(p.enabled_shots) >= 2
        assert p.config.generate_voiceover is False
        assert 'CutCat Auto-Edit Plan Report' in p.to_markdown_report()
        plans[mk] = p

    # Fashion cuts are punchier/shorter on average than Atmosphere cuts
    avg_fashion = plans['fashion'].total_seconds / len(plans['fashion'].enabled_shots)
    avg_atmo = plans['atmosphere'].total_seconds / len(plans['atmosphere'].enabled_shots)
    assert avg_fashion < avg_atmo

    # Apply twice consecutively -> idempotent (no duplicate stacking, no crash), single Undo restores cleanly!
    before_apply = deepcopy(ed.project)
    first_clips = apply_auto_movie_plan(ed, plans['sweet'])
    count_after_first = len(ed.project.clips)
    assert count_after_first == len(first_clips)
    assert all(c.id.startswith(AUTO_CLIP_PREFIX) for c in ed.project.clips)

    second_clips = apply_auto_movie_plan(ed, plans['fashion'])
    assert len(ed.project.clips) == len(second_clips)  # Replaced, NOT stacked!
    # Timeline remains manually editable
    first_vid = next(c for c in ed.project.clips if ed.project.is_video_track(c.track))
    ed.update_clip(first_vid.id, gain_db=-3.0)
    assert next(c for c in ed.project.clips if c.id == first_vid.id).gain_db == -3.0

    # Undo step by step restores cleanly
    ed.undo()  # undo manual gain
    ed.undo()  # undo fashion apply -> back to sweet
    assert len(ed.project.clips) == count_after_first
    ed.undo()  # undo sweet apply -> back to empty
    assert ed.project == before_apply


def test_p0_2_studio_dialog_preview_edit_reorder_and_apply(qapp, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    c1 = _make_clip(tmp_path / 'shot_a.mp4', dur=2.6, expr='testsrc2')
    c2 = _make_clip(tmp_path / 'shot_b.mp4', dur=2.6, expr='smptebars')

    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, shortcut_settings=settings, recovery_root=tmp_path / 'recovery')
    try:
        w.smart_cache_controller.set_auto_idle(False)
        w.edit(lambda: w.editor.import_media_batch([probe(c1), probe(c2)]))

        dlg = AutoMovieStudioDialog(w)
        dlg._generate_plan()
        assert dlg.plan is not None and dlg.table.rowCount() >= 2
        first_id = dlg.plan.shots[0].shot_id
        dlg.table.setCurrentCell(0, 1)
        dlg._move_row(1)
        assert dlg.plan.shots[1].shot_id == first_id

        # Toggle first row off, apply, then run a second time -> idempotent!
        dlg.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        assert dlg.plan.shots[0].enabled is False
        dlg._apply_plan()
        n1 = len(w.project.clips)
        assert n1 == len(dlg.plan.enabled_shots)
        dlg._apply_plan()
        assert len(w.project.clips) == n1
        dlg.close()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()


@pytest.mark.skipif(not SONY_4K_SAMPLE.is_file(), reason='Real 4K Sony portrait footage not mounted')
def test_p0_2_real_4k_sony_portrait_auto_edit_plan_and_vertical_framing(tmp_path: Path):
    proj = Project(width=1920, height=1080, fps_num=30000, fps_den=1001)
    ed = Editor(proj)
    ed.import_media_batch([probe(SONY_4K_SAMPLE)])

    plan = build_auto_movie_plan(ed.project, AutoMovieConfig(mood='sweet', target_aspect='9:16', target_duration_sec=4.0))
    assert plan.target_width == 1080 and plan.target_height == 1920
    assert len(plan.enabled_shots) >= 1
    assert plan.config.generate_voiceover is False
    created = apply_auto_movie_plan(ed, plan)
    assert len(created) >= 1
    assert ed.project.width == 1080 and ed.project.height == 1920
    # Vertical reframe generated valid motion keyframe without clipping canvas
    assert created[0].motion_keyframes and created[0].motion_keyframes[0].scale >= 1.0
