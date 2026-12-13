"""Regression tests for CapCut-style Clip Edit & DaVinci Resolve-style Clip Color panels."""
from __future__ import annotations

import copy
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.i18n import set_locale
from lumen.model import Media
from lumen.ui import MainWindow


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
    w.set_workspace_mode('professional', persist=False)
    src = tmp_path / 'clip.mp4'
    src.write_bytes(b'mock clip fixture')
    w.editor.add_media(Media('m1', str(src), 'clip.mp4', 10.0, 1280, 720, True, True))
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


def test_capcut_edit_structure_sliders_and_hover_tooltips(window, app):
    w = window
    w.inspector_tabs.setCurrentIndex(0)
    app.processEvents()

    # Timing card remains itemAt(0) and source slip is collapsed by default
    edit_layout = w.inspector_tabs.widget(0).layout()
    assert edit_layout.itemAt(0).widget() is w.start_spin.parentWidget()
    assert not w.slip_toggle.isChecked()
    assert w.slip_panel.isHidden()
    w.slip_toggle.setChecked(True)
    app.processEvents()
    assert not w.slip_panel.isHidden()
    w.slip_toggle.setChecked(False)

    # Speed quick preset chips exist and update staged speed text
    assert set(w.speed_preset_buttons.keys()) == {'0.5', '1', '1.5', '2'}
    w.speed_preset_buttons['2'].click()
    assert w.speed_edit.text() == '2'

    # CapCut transform sliders sync cleanly and double-click resets to neutral
    scale_slider = w.transform_sliders['scale']
    scale_slider.previewed.emit(1.75)
    scale_slider.committed.emit(1.75)
    assert w.transform_spins['scale'].value() == pytest.approx(1.75)
    w.transform_spins['scale'].setValue(2.0)
    assert scale_slider.value() == pytest.approx(2.0)

    op_slider = w.composite_opacity_slider
    op_slider.committed.emit(60.0)
    assert w.composite_opacity.value() == pytest.approx(60.0)

    # Stabilization and restoration sliders sync with drafts
    w.stabilization_enabled.setChecked(True)
    w.stabilization_strength_slider.committed.emit(0.45)
    assert w.stabilization_strength.value() == pytest.approx(0.45)
    assert w._stabilization_draft.strength == pytest.approx(0.45)

    w.restoration_enabled.setChecked(True)
    w.restoration_sliders['denoise'].committed.emit(0.35)
    assert w.restoration_spins['denoise'].value() == pytest.approx(0.35)
    assert w._restoration_draft.denoise == pytest.approx(0.35)

    # Verbose prose notes are hidden while controls carry hover tooltips
    hidden_notes = (
        w.speed_anchor_note,
        w.slip_anchor_note,
        w.transform_note,
        w.composite_note,
        w.composite_apply_note,
        w.stabilization_note,
        w.stabilization_border_note,
        w.stabilization_processing_note,
        w.restoration_note,
        w.restoration_warning_note,
        w.restoration_limits_note,
        w.ripple_note,
        w.roll_anchor_note,
    )
    for note in hidden_notes:
        assert note.isHidden()
        assert note.text().strip()
    assert w.transform_group.toolTip().strip()
    assert w.stabilization_group.toolTip().strip()
    assert w.restoration_group.toolTip().strip()
    assert w.roll_group.toolTip().strip()


def test_davinci_basic_sliders_commit_single_undo_and_double_click_reset(window, app):
    w = window
    w.inspector_tabs.setCurrentIndex(1)
    w.color_tabs.setCurrentIndex(0)
    app.processEvents()

    assert set(w.grade_sliders.keys()) == {
        'linear_exposure', 'contrast', 'contrast_pivot', 'saturation',
        'temperature', 'tint', 'shadows', 'highlights',
    }
    assert w.contrast_pivot_note.isHidden()
    assert '中心' in w.grade_spins['contrast_pivot'].toolTip()
    assert '中心' in w.grade_sliders['contrast_pivot'].toolTip()

    before = copy.deepcopy(w.project)
    exp_slider = w.grade_sliders['linear_exposure']
    exp_slider.set_value(0.65)
    exp_slider.previewed.emit(0.65)
    exp_slider.committed.emit(0.65)
    assert w.selected_clip().grade.linear_exposure == pytest.approx(0.65)
    assert w.grade_spins['linear_exposure'].value() == pytest.approx(0.65)

    # Single Undo restores pre-drag state cleanly
    w.undo()
    assert w.project == before
    assert exp_slider.value() == pytest.approx(0.0)

    # Apply temperature then double-click slider to reset to neutral (0.0)
    temp_slider = w.grade_sliders['temperature']
    temp_slider.set_value(0.4)
    temp_slider.committed.emit(0.4)
    assert w.selected_clip().grade.temperature == pytest.approx(0.4)
    QTest.mouseDClick(temp_slider, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, temp_slider.rect().center())
    app.processEvents()
    assert w.selected_clip().grade.temperature == pytest.approx(0.0)
    assert temp_slider.value() == pytest.approx(0.0)


def test_davinci_wheels_master_ring_pills_and_reset(window, app):
    w = window
    w.inspector_tabs.setCurrentIndex(1)
    w.color_tabs.setCurrentIndex(1)
    app.processEvents()

    assert w.wheel_choice.isHidden() and w.wheel_choice.isEnabled()
    assert len(w.wheel_pills) == 7

    # Clicking wheel pill syncs wheel_choice and toggles expanded RGB fields
    w.wheel_pills[2].click()
    app.processEvents()
    assert w.wheel_choice.currentIndex() == 2
    assert not w.wheel_controls['gain'].fields_widget.isHidden()
    assert w.wheel_controls['lift'].fields_widget.isHidden()

    # Master luminance ring shifts RGB uniformly in 1 Undo step
    gain_ctrl = w.wheel_controls['gain']
    before = copy.deepcopy(w.project)
    gain_ctrl.master_wheel.committed.emit(0.25)
    app.processEvents()
    assert w.selected_clip().grade.gain == pytest.approx([1.25, 1.25, 1.25])
    w.undo()
    assert w.project == before

    # Single-wheel reset button restores neutral
    gain_ctrl.master_wheel.committed.emit(0.2)
    assert w.selected_clip().grade.gain == pytest.approx([1.2, 1.2, 1.2])
    gain_ctrl.reset_button.click()
    app.processEvents()
    assert w.selected_clip().grade.gain == pytest.approx([1.0, 1.0, 1.0])


def test_davinci_curves_channel_pills_color_and_presets(window, app):
    w = window
    w.inspector_tabs.setCurrentIndex(1)
    w.color_tabs.setCurrentIndex(2)
    app.processEvents()

    assert w.curve_choice.isHidden() and w.curve_choice.isEnabled()
    assert len(w.curve_channel_pills) == 6
    assert w.custom_curve_hint.isHidden()
    assert w.curve_editor.toolTip().strip()
    assert not w.curve_preset_row.isHidden()

    # Switching to Red pill updates curve_choice and CurveEditor tint color
    w.curve_channel_pills[1].click()
    app.processEvents()
    assert w.curve_choice.currentIndex() == 1
    assert w.curve_editor._channel_color == '#ff6b78'

    # 1-click Cinema S preset commits curve in 1 Undo step
    before = copy.deepcopy(w.project)
    w.curve_preset_buttons['cinema_s'].click()
    app.processEvents()
    assert len(w.selected_clip().grade.red_curve) == 5
    w.undo()
    assert w.project == before

    # Switching to Hue vs Hue hides custom curve presets and shows selective curve
    w.curve_channel_pills[4].click()
    app.processEvents()
    assert w.curve_choice.currentIndex() == 4
    assert w.curve_preset_row.isHidden()
    assert not w.selective_curve_control.isHidden()

    # Color utility prose notes are hidden with tooltips while input_color_status stays visible
    assert w.white_balance_note.isHidden() and w.white_balance_group.toolTip().strip()
    assert w.grade_transfer_note.isHidden() and w.grade_transfer_controls.toolTip().strip()
    assert w.color_boundary_note.isHidden() and w.apple_log_note.isHidden() and w.apple_log_stabilization_note.isHidden()
    assert not w.input_color_status.isHidden()
    assert w.input_color_group.toolTip().strip()


def test_locked_track_keeps_wheel_and_curve_pills_inspectable_but_locks_sliders(window, app):
    w = window
    clip = w.selected_clip()
    w.toggle_track_edit_lock(clip.track, True)
    app.processEvents()
    try:
        assert all(p.isEnabled() for p in w.wheel_pills)
        assert all(p.isEnabled() for p in w.curve_channel_pills)
        assert not w.grade_sliders['linear_exposure'].isEnabled()
        assert not w.transform_sliders['scale'].isEnabled()
        assert not w.lut_strength_slider.isEnabled()
    finally:
        w.toggle_track_edit_lock(clip.track, False)


@pytest.mark.parametrize('locale', ['zh-CN', 'en'])
def test_narrow_320px_inspector_has_zero_horizontal_overflow_for_edit_and_color(window, app, locale):
    w = window
    set_locale(locale)
    w.resize(1366, 768)
    w.show()
    w.main_split.setSizes([200, 806, 320])
    for tab_idx, color_sub in ((0, None), (1, 0), (1, 1), (1, 2)):
        w.inspector_tabs.setCurrentIndex(tab_idx)
        if color_sub is not None:
            w.color_tabs.setCurrentIndex(color_sub)
        for _ in range(8):
            app.processEvents()
        assert w.inspector.horizontalScrollBar().maximum() == 0, (
            locale, tab_idx, color_sub, w.inspector.widget().width(), w.inspector.viewport().width()
        )
