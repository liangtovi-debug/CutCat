import os
from types import SimpleNamespace

import lumen.main as app_main


def test_cocoa_accessibility_safe_mode_is_default_and_pre_qt(monkeypatch):
    fake_sys = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(app_main, 'sys', fake_sys)
    monkeypatch.delenv('QT_ACCESSIBILITY', raising=False)
    monkeypatch.delenv('CUTCAT_DISABLE_NATIVE_ACCESSIBILITY', raising=False)

    assert app_main.configure_qt_platform_environment(()) is True
    assert os.environ['QT_ACCESSIBILITY'] == '0'


def test_cocoa_accessibility_can_be_explicitly_enabled(monkeypatch):
    fake_sys = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(app_main, 'sys', fake_sys)
    monkeypatch.setenv('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY', '1')
    monkeypatch.delenv('QT_ACCESSIBILITY', raising=False)
    assert app_main.configure_qt_platform_environment(()) is False
    assert os.environ['QT_ACCESSIBILITY'] == '1'


def test_cocoa_accessibility_environment_does_not_change_other_platforms(monkeypatch):
    fake_sys = SimpleNamespace(platform='win32')
    monkeypatch.setattr(app_main, 'sys', fake_sys)
    monkeypatch.delenv('QT_ACCESSIBILITY', raising=False)
    monkeypatch.setenv('CUTCAT_DISABLE_NATIVE_ACCESSIBILITY', '1')
    assert app_main.configure_qt_platform_environment(('--lumen-cua-safe',)) is False
    assert 'QT_ACCESSIBILITY' not in os.environ


def test_cocoa_accessibility_bridge_is_deactivated_in_safe_mode(monkeypatch):
    fake_sys = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(app_main, 'sys', fake_sys)
    monkeypatch.delenv('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY', raising=False)
    assert app_main.configure_qt_accessibility_bridge(object()) is True


def test_cocoa_accessibility_bridge_stays_available_for_voiceover(monkeypatch):
    fake_sys = SimpleNamespace(platform='darwin')
    monkeypatch.setattr(app_main, 'sys', fake_sys)
    monkeypatch.setenv('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY', '1')
    assert app_main.configure_qt_accessibility_bridge(object()) is False
