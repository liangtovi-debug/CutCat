"""Precision curve view and safe numeric-wheel interaction."""
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from test_ui import app, window


def test_curve_editor_enlarges_normal_tonal_range(window):
    curve = window.curve_editor
    curve.resize(320, 240)
    curve.set_points([[0.0, 0.0], [1.0, 1.0]])
    lo, hi = curve.display_y_bounds()
    assert lo <= -0.25 and hi >= 1.25
    separation = abs(curve.to_screen([0.5, 1.0]).y() - curve.to_screen([0.5, 0.0]).y())
    assert separation >= curve.plot_rect().height() * 0.55


def test_numeric_spinbox_ignores_passive_pointer_wheel(window, app):
    spin = window.grade_spins['contrast']
    spin.setValue(1.25)
    event = QWheelEvent(
        QPointF(spin.rect().center()), QPointF(spin.mapToGlobal(spin.rect().center())),
        QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(spin, event)
    assert spin.value() == 1.25
