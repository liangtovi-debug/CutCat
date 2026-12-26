"""Floating Creator Teleprompter Window (Adjustable Speed, Font Size, Mirror Mode & Script Sync)."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox,
    QTextEdit, QVBoxLayout,
)

from .i18n import tr


class TeleprompterDialog(QDialog):
    """Smooth auto-scrolling teleprompter for voiceover narration and talking-head recording."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Creator Teleprompter'))
        self.resize(620, 440)
        self.setStyleSheet('QDialog { background: #0B0D14; color: #F5F6FC; }')

        self._scrolling = False
        self._scroll_acc = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 fps smooth scroll
        self._timer.timeout.connect(self._step_scroll)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        self.play_btn = QPushButton(tr('▶ Start Scroll'))
        self.play_btn.clicked.connect(self.toggle_scroll)
        self.reset_btn = QPushButton(tr('↺ Top'))
        self.reset_btn.clicked.connect(self._scroll_top)
        self.load_caps_btn = QPushButton(tr('Load Timeline Subtitles'))
        self.load_caps_btn.clicked.connect(self._load_from_captions)
        self.mirror_check = QCheckBox(tr('Mirror text'))
        self.mirror_check.toggled.connect(self._apply_text_style)

        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.reset_btn)
        ctrl.addWidget(self.load_caps_btn)
        ctrl.addWidget(self.mirror_check)
        ctrl.addStretch(1)
        root.addLayout(ctrl)

        tune = QHBoxLayout()
        tune.addWidget(QLabel(tr('Scroll speed')))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(10, 240)
        self.speed_slider.setValue(60)
        tune.addWidget(self.speed_slider, 1)

        tune.addWidget(QLabel(tr('Font size')))
        self.font_spin = QSpinBox()
        self.font_spin.setRange(16, 72)
        self.font_spin.setValue(28)
        self.font_spin.setSuffix(' pt')
        self.font_spin.valueChanged.connect(self._apply_text_style)
        tune.addWidget(self.font_spin)
        root.addLayout(tune)

        # Eye-line guide banner
        guide = QLabel(tr('▼  READ AT THIS LINE  ▼'))
        guide.setAlignment(Qt.AlignmentFlag.AlignCenter)
        guide.setStyleSheet('background: #231942; color: #C5B3FF; font-weight: 700; padding: 3px; border-radius: 4px;')
        root.addWidget(guide)

        self.script_edit = QTextEdit()
        self.script_edit.setStyleSheet(
            'QTextEdit { background: #06070B; color: #FFFFFF; border: 1px solid #2A2E44;'
            ' border-radius: 8px; padding: 20px; }'
        )
        self.script_edit.setPlainText(
            tr('Paste or type your narration script here, or click "Load Timeline Subtitles" above.\n\nPress Start Scroll while recording voiceover or camera video.')
        )
        root.addWidget(self.script_edit, 1)
        self._apply_text_style()

    def _apply_text_style(self, *_):
        f = QFont()
        f.setPointSize(int(self.font_spin.value()))
        f.setBold(True)
        self.script_edit.setFont(f)
        if self.mirror_check.isChecked():
            self.script_edit.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        else:
            self.script_edit.setLayoutDirection(Qt.LayoutDirection.LeftToRight)

    def _load_from_captions(self):
        caps = sorted(getattr(self._window.project, 'captions', ()), key=lambda c: c.start)
        if not caps:
            return
        self.script_edit.setPlainText('\n\n'.join(c.text for c in caps))
        self._scroll_top()

    def _scroll_top(self):
        self.script_edit.verticalScrollBar().setValue(0)
        self._scroll_acc = 0.0

    def toggle_scroll(self):
        if self._scrolling:
            self._timer.stop()
            self._scrolling = False
            self.play_btn.setText(tr('▶ Start Scroll'))
        else:
            self._scrolling = True
            self.play_btn.setText(tr('⏸ Pause Scroll'))
            self._timer.start()

    def _step_scroll(self):
        bar = self.script_edit.verticalScrollBar()
        px_per_sec = float(self.speed_slider.value())
        self._scroll_acc += px_per_sec * 0.033
        step = int(self._scroll_acc)
        if step >= 1:
            self._scroll_acc -= step
            nxt = bar.value() + step
            if nxt >= bar.maximum():
                bar.setValue(bar.maximum())
                self.toggle_scroll()
            else:
                bar.setValue(nxt)

    def closeEvent(self, event):
        self._timer.stop()
        super().closeEvent(event)


def open_teleprompter_dialog(window):
    dlg = TeleprompterDialog(window)
    dlg.exec()
