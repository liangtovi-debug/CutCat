"""Exercise the real Qt stylesheet parser on both Studio swatches."""
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("kind", ["chroma", "caption"])
@pytest.mark.parametrize("color", ["#193177", "#f1f9ff"])
def test_swatch_uses_selected_color_and_contrast(kind, color, capfd):
    from PySide6.QtWidgets import QApplication, QPushButton
    from PySide6.QtGui import QPalette
    from lumen.ui_captions import CaptionPanelMixin
    from lumen.ui_effects import EffectsPanelMixin

    app = QApplication.instance() or QApplication([])
    button = QPushButton()
    if kind == 'chroma':
        EffectsPanelMixin._update_chroma_color_swatch(SimpleNamespace(effect_color_button=button), color)
    else:
        CaptionPanelMixin._style_caption_color_button(button, color)
    button.ensurePolished()
    assert button.text() == color.upper()
    palette = button.palette()
    assert palette.color(QPalette.ColorRole.Button).name() == color
    expected = '#0f0e17' if color == '#f1f9ff' else '#f5f4fb'
    assert palette.color(QPalette.ColorRole.ButtonText).name() == expected
    button.close()
    assert 'Could not parse stylesheet' not in capfd.readouterr().err
