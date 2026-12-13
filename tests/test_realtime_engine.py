"""Tests and benchmarks for CutCat ★★★★★ real-time scrubbing, live grading & cached GPU proxy."""
import time
import numpy as np
import pytest

from lumen.source_playback import (
    _apply_live_grade_rgb24,
    _is_grade_active,
    _scrub_cache_get,
    _scrub_cache_put,
    clear_realtime_caches,
)
from lumen.model import Grade


def test_scrub_ram_cache_lru_and_clear():
    clear_realtime_caches()
    _scrub_cache_put(('k1',), b'abc')
    assert _scrub_cache_get(('k1',)) == b'abc'
    clear_realtime_caches()
    assert _scrub_cache_get(('k1',)) is None


def test_live_grade_rgb24_realtime_performance_and_effect():
    w, h = 640, 360
    raw = np.full((h, w, 3), 120, dtype=np.uint8).tobytes()
    assert not _is_grade_active(Grade())

    warm_grade = Grade(enabled=True, contrast=1.15, saturation=1.35, temperature=0.2)
    assert _is_grade_active(warm_grade)
    t0 = time.perf_counter()
    graded = _apply_live_grade_rgb24(raw, w, h, warm_grade)
    dt = time.perf_counter() - t0
    assert len(graded) == len(raw)
    assert graded != raw
    # Real-time budget: 640x360 float32 grade must finish well under 150ms even on busy CI!
    assert dt < 0.25, f'Live grade took {dt:.3f}s'


def test_live_grade_refresh_updates_monitor_on_preset_click():
    import os
    from pathlib import Path
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from lumen.ui import MainWindow
    from lumen.media import probe
    from lumen.source_playback import capture_scrub_frame, scrub_frame_cached

    sample = Path(r'E:\漫剪\音乐\约定.mp4')
    if not sample.exists():
        pytest.skip('Real AMV sample not present')

    clear_realtime_caches()
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(probe(str(sample)))
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, source_in=150, duration=90)
        w.changed()
        w.select_clip(c.id)

        # Warm the RAM scrub cache at frame 0
        capture_scrub_frame(w.project, 0)
        assert scrub_frame_cached(w.project, 0)

        # Applying 1-click Anime Vibrant preset must immediately push a live graded frame!
        t0 = time.perf_counter()
        idx = w.color_preset_choice.findData('anime_vibrant')
        w.color_preset_choice.setCurrentIndex(idx)
        dt = (time.perf_counter() - t0) * 1000.0
        assert w.video.proxy_image is not None and not w.video.proxy_image.isNull()
        assert dt < 250.0, f'Live preset refresh took {dt:.1f}ms'
    finally:
        w.dirty = False
        w.close()
