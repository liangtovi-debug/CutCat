"""Tests for Subtitle Style Studio: WYSIWYG preview, color swatches, outline width, and presets."""
from __future__ import annotations

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog

from lumen.i18n import set_locale
from lumen.ui import MainWindow


def test_subtitle_style_studio_colors_outline_presets_and_undo(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
    settings.setValue('mode', 'professional')
    w = MainWindow(workspace_settings=settings, recovery_root=tmp_path / 'rec', ui_language='zh-CN')
    try:
        cue = w.editor.add_caption(0, 60, '云之彼端，约定的地方')
        w.changed()
        w.select_caption(cue.id)

        # Verify all 16 creator presets exist in combo box
        presets = [w.caption_style_preset.itemData(i) for i in range(1, w.caption_style_preset.count())]
        assert presets == [
            'viral_yellow', 'cinema_white', 'anime_lavender', 'variety_bold',
            'cyber_cyan', 'makoto_sky', 'sunset_gold', 'minimal_doc',
            'neon_magenta', 'black_gold', 'electric_lime', 'flame_red',
            'sakura_pink', 'retro_film', 'ice_crystal', 'ink_china',
        ]

        # Apply Cyberpunk Cyan Neon preset -> updates model + swatches + preview card in 1 undo step
        w.caption_style_preset.setCurrentIndex(5)
        assert w.project.caption_style.color == '#7CF8FF'
        assert w.project.caption_style.outline_color == '#1A1040'
        assert w.project.caption_style.outline_width == 4
        assert w.caption_color_button.text() == '#7CF8FF'
        assert w.caption_outline_color_button.text() == '#1A1040'
        assert w.caption_outline_width.value() == 4
        assert w.caption_style_preview._text == '云之彼端，约定的地方'

        # Pick custom text & outline colors via QColorDialog + outline width -> Apply -> Undo/Redo
        picked = iter([QColor('#FF99CC'), QColor('#221133')])
        monkeypatch.setattr(QColorDialog, 'getColor', staticmethod(lambda *a, **k: next(picked)))
        w._pick_caption_color(outline=False)
        w._pick_caption_color(outline=True)
        w.caption_outline_width.setValue(6)
        # Staged only until Apply
        assert w.project.caption_style.color == '#7CF8FF'
        assert w.caption_style_preview._color == '#FF99CC'
        assert w.caption_style_preview._outline_color == '#221133'
        assert w.caption_style_preview._outline_width == 6

        w.apply_caption_style()
        assert w.project.caption_style.color == '#FF99CC'
        assert w.project.caption_style.outline_color == '#221133'
        assert w.project.caption_style.outline_width == 6

        w.undo()
        assert w.project.caption_style.color == '#7CF8FF'
        assert w.project.caption_style.outline_width == 4
        w.redo()
        assert w.project.caption_style.color == '#FF99CC'
        assert w.project.caption_style.outline_width == 6
    finally:
        set_locale('en')
        w.dirty = False
        w.close()
        app.processEvents()
