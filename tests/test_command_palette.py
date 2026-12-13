"""Tests for bilingual Ctrl+K Command Palette & live SMPTE timecode readout."""
import os
from PySide6.QtWidgets import QApplication
from lumen.ui import MainWindow
from lumen.ui_command_palette import CommandPaletteDialog
from lumen.model import Media


def test_command_palette_bilingual_search_and_timecode():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        m = w.editor.add_media(Media(id='m1', name='v.mp4', path='v.mp4', duration=10.0,
                                     width=1920, height=1080, has_video=True, has_audio=True))
        c = w.editor.add_clip(m.id, track=0, start=0)
        w.editor.update_clip(c.id, duration=90)
        w.changed()
        assert w.timecode_label.text() == '00:00:00:00 / 00:00:03:00'

        dlg = CommandPaletteDialog(w)
        assert dlg.results.count() >= 20
        dlg.filter_actions('踩点')
        assert dlg.results.count() >= 2
        dlg.filter_actions('lut')
        assert dlg.results.count() >= 1
        dlg.filter_actions('fcpxml')
        assert dlg.results.count() == 1
        dlg.filter_actions('倒放')
        assert dlg.results.count() == 1
        dlg.close()
    finally:
        w.dirty = False
        w.close()
