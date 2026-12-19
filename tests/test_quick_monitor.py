from fractions import Fraction
from types import SimpleNamespace

from lumen.ui_quick_monitor import QuickMonitor


def test_local_proxy_windows_continue_across_timeline(monkeypatch):
    project = SimpleNamespace(duration_frames=300, fps=Fraction(30, 1))
    monitor = QuickMonitor.__new__(QuickMonitor)
    monitor.window = SimpleNamespace(project=project)
    monkeypatch.setattr('lumen.ui_quick_monitor.rendered.validate_range', lambda *_: None)
    assert monitor._local_bounds(0) == (0, 120)
    assert monitor._local_bounds(120) == (120, 240)
    assert monitor._local_bounds(240) == (240, 300)
    assert monitor._local_bounds(300) is None
