"""Smoke the same opt-in frozen check and verify that it detects lost traces."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from lumen.scope_smoke import scope_checks
from lumen.ui_layouts import QuadScopesDeck


def test_frozen_check_observes_actual_pixels(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert scope_checks(tmp_path) == {'points': 13, 'passed': True}
    deck, plain = [QImage(str(tmp_path / name)) for name in ('scope-deck.png', 'scope-blank.png')]
    assert not deck.isNull() and deck.size() == plain.size() and deck != plain
    monkeypatch.setattr(QuadScopesDeck, '_paint_vectorscope', lambda *a: None)
    with pytest.raises(RuntimeError, match='Clipped'):
        scope_checks(tmp_path)
    app.processEvents()
