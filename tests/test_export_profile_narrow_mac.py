"""The initial native popup and live translations must fit the profile viewport."""
import sys

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

from lumen.i18n import set_locale
from lumen.ui_color_export import ExportProfileDialog
from test_color_export_ui import app, project


@pytest.mark.parametrize('include_resolution,marked', [(False, None), (True, None), (True, (2, 23))])
def test_narrow_profile_live_translation_fits_delivery_choices(app, project, include_resolution, marked):
    set_locale('zh-CN')
    dialog = ExportProfileDialog(project, include_resolution=include_resolution, marked_range=marked)
    scroll = dialog._profile_scroll
    box = dialog.profile_choice
    try:
        dialog.resize(380, 580)
        dialog.show()
        for locale in ('zh-CN', 'en', 'zh-CN'):
            selected = box.currentData()
            set_locale(locale)
            assert box.currentData() == selected
            dialog.resize(380, 580)
            keys = ['hevc_hw_8bit', 'prores_422_hq_10bit']
            if sys.platform == 'darwin':
                keys.extend(['hevc_main10_vt', 'hevc_main10_sw'])
            keys.append('h264_8bit')
            for key in keys:
                box.setCurrentIndex(box.findData(key))
                assert box.currentData() == key
                app.processEvents()
                scroll.ensureWidgetVisible(box)
                app.processEvents()
                assert scroll.horizontalScrollBar().maximum() == 0
                assert dialog.width() <= dialog.screen().availableGeometry().width()
                option = QStyleOptionComboBox()
                box.initStyleOption(option)
                field = box.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                                    QStyle.SubControl.SC_ComboBoxEditField, box)
                assert option.fontMetrics.horizontalAdvance(box.currentText()) <= field.width()
                for control in (box, dialog.profile_detail, dialog.profile_limits):
                    left = control.mapTo(scroll.viewport(), QPoint()).x()
                    assert 0 <= left < left + control.width() <= scroll.viewport().width()
                if marked:
                    assert dialog.range_only_choice.isChecked() == (key != 'prores_422_hq_10bit')
        assert dialog.selected_settings is None
    finally:
        dialog.close()
        dialog.deleteLater()
