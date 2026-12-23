"""Tests for Round 82 UX upgrades: live scopes, unified top bar, AI剪片, Audio/Sounds/AI tabs, Local AI tooltips, and single instance."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QWidget

from lumen.single_instance import SingleInstanceGuard, bring_window_to_front
from lumen.ui_quick_monitor import _Work
from test_ui import app, window, populate


def _solid_rgb(w: int = 32, h: int = 18, val: int = 180) -> bytes:
    return np.full((h, w, 3), val, dtype=np.uint8).tobytes()


def test_live_proxy_frames_update_scopes_without_stale_banner(window, app, tmp_path):
    w = window
    w.set_workspace_mode('professional', persist=False)
    w.scopes_toggle_button.setChecked(True)
    w._toggle_scopes_panel()
    w.resize(1366, 860)
    w.show()
    app.processEvents()

    # Empty timeline -> scopes cleared, not stale
    assert w.scopes.data is None and not w.scopes.stale

    populate(w, tmp_path)
    app.processEvents()
    # Simulate QuickMonitor returning a decoded still/scrub frame for current context
    w.quick_monitor.context = w.quick_monitor._context()
    work = _Work('still', 0, w.quick_monitor.generation, None, None)
    w.quick_monitor._accept(work, (32, 18, _solid_rgb(32, 18, 190)))
    assert w.scopes.data is not None
    assert not w.scopes.stale
    assert 'Live proxy' in w.scopes.source_label.text()

    # Re-running update_playback_controls must NOT re-stamp stale while live proxy matches revision
    w.update_playback_controls()
    assert not w.scopes.stale
    w.set_ui_language('zh-CN', persist=False)
    assert '实时代理' in w.scopes.source_label.text()


@pytest.mark.parametrize('locale', ('zh-CN', 'en'))
def test_unified_top_bar_and_ai_cut_rename_fit_1000px(window, app, locale):
    w = window
    w.set_ui_language(locale, persist=False)
    w.resize(1000, 700)
    w.show()
    for _ in range(8):
        app.processEvents()

    assert w.menuBar().cornerWidget(Qt.Corner.TopLeftCorner) is w.top_bar_left
    assert w.menuBar().cornerWidget(Qt.Corner.TopRightCorner) is w.top_bar_right
    if locale == 'zh-CN':
        assert w.sentence_movie_button.text() == 'AI剪片'
    for btn in (w.sentence_movie_button, w.export_button):
        assert btn.isVisible()
        assert w.rect().contains(btn.mapTo(w, btn.rect().center())), (locale, btn.objectName())

    # At wide desktop width brand label shows cleanly
    w.resize(1440, 900)
    for _ in range(6):
        app.processEvents()
    assert w.brand_label.isVisible()


def test_audio_promoted_and_sounds_swapped_before_local_ai(window, app, tmp_path):
    w = window
    w.set_workspace_mode('professional', persist=False)
    w.show()
    app.processEvents()

    # Picture inspector contains Edit, Color, and Mask & Key; Audio & Beauty live on Right side_tabs,
    # while Sounds sits before Local AI on the Left Asset Hub rail.
    assert w.inspector_tabs.count() == 3
    assert [w.side_tabs.tabText(i) for i in range(w.side_tabs.count())] == [
        'Picture', 'Grade', 'Beauty', 'Audio', 'Mask',
    ]
    assert w.left_asset_stack.indexOf(w.sounds_panel) < w.left_asset_stack.indexOf(w.ai_panel)

    w.set_ui_language('zh-CN', persist=False)
    assert [w.side_tabs.tabText(i) for i in range(w.side_tabs.count())] == [
        '画面', '调色', '美颜', '音频', '蒙版',
    ]
    assert [w.studio_rail_buttons[k].text() for k in ('media', 'sounds', 'captions', 'stickers', 'effects', 'ai')] == [
        '媒体', '音效', '字幕', '贴纸', '特效', 'AI',
    ]

    populate(w, tmp_path)
    w.side_tabs.setCurrentWidget(w.audio_panel)
    app.processEvents()
    assert w.audio_clip_name.text() == w.clip_name.text()
    assert w.audio_panel.isEnabled()


def test_local_ai_structured_workflow_and_hover_tooltips(window, app):
    w = window
    w.set_ui_language('zh-CN', persist=False)
    w.resize(1440, 900)
    w.show()
    w.side_tabs.setCurrentWidget(w.ai_panel)
    for _ in range(6):
        app.processEvents()

    assert w.ai_quick_tools.count() == 4
    assert [w.ai_quick_tools.item(i).text() for i in range(4)] == ['AI剪片', '模型配置', '组件向导', '模型 API']
    for i in range(4):
        assert w.ai_quick_tools.item(i).toolTip()

    # Step 1 model paths start collapsed; clicking toggle or Model paths card opens them cleanly
    assert w.ai_models_container.isHidden()
    assert w.ai_query.isVisible()
    assert w.ai_results.isVisible()
    w.ai_models_toggle.setChecked(True)
    app.processEvents()
    assert not w.ai_models_container.isHidden()

    # Rich hover tooltips carry usage guidance without wall-of-text clutter
    for widget in (w.ai_model_status, w.ai_models_toggle, w.ai_query,
                   w.ai_suggest_button, w.controlled_group):
        assert len(widget.toolTip().strip()) >= 12


def test_single_instance_guard_blocks_duplicate_and_raises_primary(app, tmp_path):
    key = f'cutcat-test-single-{uuid4().hex[:10]}'
    primary = SingleInstanceGuard(key, lock_dir=tmp_path)
    secondary = SingleInstanceGuard(key, lock_dir=tmp_path)
    received = []
    win = QWidget()
    win.showMinimized()
    app.processEvents()
    primary.attach_window(win)
    primary.on_activate(received.append)

    try:
        assert primary.acquire() is True
        assert primary.is_primary

        # Run secondary acquire while pumping primary's event loop via a timer
        from PySide6.QtCore import QTimer
        pump = QTimer()
        pump.setInterval(10)
        pump.timeout.connect(app.processEvents)
        pump.start()
        try:
            # Secondary in the same process still tests QLockFile exclusion + IPC connect
            assert secondary.acquire(activate_payload={'action': 'activate', 'args': ['demo.lumen']}) is False
            for _ in range(10):
                app.processEvents()
        finally:
            pump.stop()

        assert not secondary.is_primary
        assert received == [{'action': 'activate', 'args': ['demo.lumen']}]
        assert not (win.windowState() & Qt.WindowState.WindowMinimized)
    finally:
        secondary.release()
        primary.release()
        win.close()

    # After release, a new primary acquires cleanly
    fresh = SingleInstanceGuard(key, lock_dir=tmp_path)
    try:
        assert fresh.acquire() is True
    finally:
        fresh.release()
