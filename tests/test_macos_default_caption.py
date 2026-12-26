"""A new Mac project must select a real caption face, independent of Qt fallback."""
import sys

import pytest

from lumen.model import CaptionStyle, Project

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='macOS new-project typography')


def test_default_mac_caption_covers_chinese_in_preview_and_export(tmp_path):
    from lumen.caption_render import font_identity, prepare_font
    from lumen.model import Caption
    from lumen.ui import _default_project
    style = _default_project().caption_style
    face = font_identity(style)
    assert font_identity(style, check=lambda: None) == face
    captions = [Caption('chinese', 2, 6, '剪辑猫字幕ABC123', 'zh')]
    for mode, check in (('export', None), ('preview', lambda: None)):
        folder = tmp_path / mode
        folder.mkdir()
        prepare_font(style, captions, folder, check=check)
    assert next((tmp_path / 'export').glob('*.ttf')).read_bytes() == next(
        (tmp_path / 'preview').glob('*.ttf')).read_bytes()


def test_mac_new_project_dialog_and_existing_style_are_independent(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QDialog
    from lumen import ui
    from lumen.ui_project_manager import ProjectSpecDialog
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, '_default_caption_font_family', lambda: 'New Project Font')
    monkeypatch.setattr(ProjectSpecDialog, 'exec', lambda self: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(ProjectSpecDialog, 'values', lambda self: ('New', 640, 360, 30, 1, False))
    settings = QSettings(str(tmp_path / 'workspace.ini'), QSettings.Format.IniFormat)
    project = Project(caption_style=CaptionStyle(font_family='Saved Project Font'))
    old = tmp_path / 'old.lumen'
    project.save(old)
    window = ui.MainWindow(workspace_settings=settings, initial_project=project,
                           recovery_root=tmp_path / 'recovery')
    try:
        assert window.caption_font.text() == 'Saved Project Font'
        window.new_project()
        assert window.project.name == 'New'
        assert window.caption_font.text() == window.project.caption_style.font_family == 'New Project Font'
        assert window.create_managed_project('Managed', 640, 360, 30, 1)
        assert window.caption_font.text() == window.project.caption_style.font_family == 'New Project Font'
        assert window.open_project_path(old, confirm_discard=False)
        assert window.caption_font.text() == window.project.caption_style.font_family == 'Saved Project Font'
    finally:
        window.dirty = False
        window.closing = True
        window.close()
        app.processEvents()
