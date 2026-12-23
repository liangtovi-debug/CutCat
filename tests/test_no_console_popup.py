"""Guards against Windows console-window popups during preview/editing and verifies CapCut-style icon grids."""
from __future__ import annotations

import ast
import os
from pathlib import Path

from PySide6.QtWidgets import QApplication, QListWidget


LUMEN_ROOT = Path(__file__).resolve().parents[1] / 'lumen'


def test_no_raw_stdlib_subprocess_in_runtime_modules():
    """Every runtime module in lumen/ must route subprocess through lumen.media_process
    so Windows GUI builds (runw.exe) never flash console windows during preview/scrub."""
    allowed_raw = {'media_process.py', 'provision_caption_runtime.py'}
    offenders = []
    for path in sorted(LUMEN_ROOT.glob('*.py')):
        if path.name in allowed_raw:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'subprocess':
                        offenders.append(f'{path.name}:{node.lineno}')
    assert not offenders, f'Raw stdlib `import subprocess` can flash console windows on Windows GUI: {offenders}'


def test_media_process_sets_create_no_window_on_windows():
    from lumen import media_process
    opts = media_process._options({})
    if os.name == 'nt':
        import subprocess
        assert opts.get('creationflags', 0) & subprocess.CREATE_NO_WINDOW
        assert 'startupinfo' in opts
        assert opts['startupinfo'].dwFlags & subprocess.STARTF_USESHOWWINDOW


def test_capcut_style_icon_grids_for_stickers_sounds_and_effects():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from lumen.ui import MainWindow
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        # Stickers visual icon-card gallery synced with sticker_choice
        assert w.sticker_gallery.viewMode() == QListWidget.ViewMode.IconMode
        assert w.sticker_gallery.count() == w.sticker_choice.count()
        assert w.sticker_gallery.count() > 0

        # Sounds visual icon-card gallery + category pills synced with sound_category
        assert w.sound_list.viewMode() == QListWidget.ViewMode.IconMode
        assert len(w._sound_cat_pills) == w.sound_category.count()
        assert w.sound_list.count() > 0
        assert not w.sound_list.item(0).icon().isNull()
        w._sound_cat_pills['impacts'].click()
        app.processEvents()
        assert w.sound_category.currentData() == 'impacts'

        # Effects visual icon-card gallery synced with effect_kind (beauty moved to Beauty tab)
        assert w.effect_gallery.viewMode() == QListWidget.ViewMode.IconMode
        assert w.effect_gallery.count() == w.effect_kind.count() == 23
        assert len({w.effect_kind.itemData(i) for i in range(w.effect_kind.count())}) == 23
        assert not w.effect_gallery.item(0).icon().isNull()
        w.effect_gallery.setCurrentRow(6)
        assert w.effect_kind.currentIndex() == 6
    finally:
        w.dirty = False
        w.close()
