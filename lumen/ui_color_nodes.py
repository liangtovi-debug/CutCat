"""Visual 4-Node Color Grading Flow Strip for the Studio 2.2 Grade Inspector."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from .i18n import locale_events, tr


class ColorNodeStrip(QWidget):
    """Compact horizontal serial node bar: [01 Base] -> [02 Wheels] -> [03 Curves] -> [04 LUT]."""

    nodeActivated = Signal(int)

    _SPECS = (
        (0, '01', 'Basic'),
        (1, '02', 'Wheels'),
        (2, '03', 'Curves'),
        (3, '04', 'LUT'),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('colorNodeStrip')
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        row.setSpacing(2)
        self.buttons: list[QPushButton] = []
        self._active_flags = [False, False, False, False]
        self._current_idx = 1

        for idx, num, label_key in self._SPECS:
            if idx > 0:
                arrow = QLabel('›')
                arrow.setStyleSheet('color: #4F5670; font-size: 9pt; padding: 0 1px;')
                row.addWidget(arrow)
            btn = QPushButton()
            btn.setObjectName('soundCatChip')
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, i=idx: self.nodeActivated.emit(i))
            row.addWidget(btn, 1)
            self.buttons.append(btn)

        locale_events.changed.connect(self._refresh_labels)
        self._refresh_labels()

    def _refresh_labels(self, *_):
        for idx, num, label_key in self._SPECS:
            dot = '● ' if self._active_flags[idx] else ''
            self.buttons[idx].setText(f'{dot}{num} {tr(label_key)}')
            self.buttons[idx].setToolTip(
                tr('Color Node {num} ({name}) · click to jump to this grading stage', num=num, name=tr(label_key))
            )

    def sync_grade(self, grade, current_tab_idx: int) -> None:
        self._current_idx = int(current_tab_idx)
        if grade is None or not getattr(grade, 'enabled', False):
            flags = [False, False, False, False]
        else:
            basic_on = any(abs(float(getattr(grade, k, d)) - d) > 1e-4 for k, d in (
                ('linear_exposure', 0.0), ('contrast', 1.0), ('saturation', 1.0),
                ('temperature', 0.0), ('tint', 0.0), ('shadows', 0.0), ('highlights', 0.0),
            ))
            wheels_on = (
                any(abs(v - 0.0) > 1e-4 for v in getattr(grade, 'lift', (0, 0, 0)))
                or any(abs(v - 1.0) > 1e-4 for v in getattr(grade, 'gamma', (1, 1, 1)))
                or any(abs(v - 1.0) > 1e-4 for v in getattr(grade, 'gain', (1, 1, 1)))
                or any(abs(v - 0.0) > 1e-4 for v in getattr(grade, 'offset', (0, 0, 0)))
                or abs(float(getattr(grade, 'color_boost', 0.0))) > 1e-4
                or abs(float(getattr(grade, 'midtone_detail', 0.0))) > 1e-4
            )
            curves_on = (
                bool(getattr(grade, 'qualifier', None) and grade.qualifier.enabled)
                or len(getattr(grade, 'luma_curve', ())) > 2
                or len(getattr(grade, 'red_curve', ())) > 2
                or len(getattr(grade, 'green_curve', ())) > 2
                or len(getattr(grade, 'blue_curve', ())) > 2
            )
            lut_on = bool(getattr(grade, 'lut_path', ''))
            flags = [basic_on, wheels_on, curves_on, lut_on]
        self._active_flags = flags
        for idx, btn in enumerate(self.buttons):
            btn.blockSignals(True)
            btn.setChecked(idx == self._current_idx)
            btn.blockSignals(False)
        self._refresh_labels()
