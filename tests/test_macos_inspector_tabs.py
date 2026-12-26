"""The Cocoa style used to replace all five Chinese inspector labels with ellipses."""
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != 'darwin', reason='Apple inspector typography')


@pytest.mark.parametrize('width', [1000, 1440])
def test_mac_inspector_paints_the_full_label_after_live_translation(tmp_path, width):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionTab
    from lumen.ui import MainWindow

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'workspace.ini'), QSettings.Format.IniFormat)
    window = MainWindow(workspace_settings=settings, ui_language='en',
                        recovery_root=tmp_path / 'recovery')
    try:
        window.resize(width, 840)
        window.show()
        window.set_workspace_mode('professional', persist=False)
        bar = window.side_tabs.tabBar()
        for lang, labels in [('zh-CN', ['画面', '调色', '美颜', '音频', '蒙版']),
                             ('en', ['Picture', 'Grade', 'Beauty', 'Audio', 'Mask'])]:
            window.set_ui_language(lang, persist=False)
            app.processEvents()
            assert bar.isVisible() and bar.count() == len(labels)
            for i, label in enumerate(labels):
                window.side_tabs.setCurrentIndex(i)
                app.processEvents()
                assert bar.currentIndex() == i
                opt = QStyleOptionTab()
                bar.initStyleOption(opt, i)
                assert bar.tabText(i) == opt.text == label
                text_rect = bar.style().subElementRect(QStyle.SubElement.SE_TabBarTabText, opt, bar)
                assert bar.rect().contains(text_rect)
                assert text_rect.width() >= opt.fontMetrics.horizontalAdvance(label), (
                    lang, label, text_rect, opt.fontMetrics.horizontalAdvance(label))
    finally:
        window.dirty = False
        window.closing = True
        window.close()
        app.processEvents()
