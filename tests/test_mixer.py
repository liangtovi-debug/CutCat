import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from lumen.ui import MainWindow
from lumen.ui_mixer import AudioMixerDialog


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'mixer.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, ui_language='en')
    yield w
    w.closing = True
    w.dirty = False
    w.close()
    app.processEvents()


def test_mixer_dialog_exposes_tracks_and_commits_master_gain(window):
    dialog = AudioMixerDialog(window)
    assert len(dialog._track_sliders) == len(window.project.audio_tracks)
    dialog.master.setValue(-3.0)
    dialog.apply_settings()
    assert window.project.master_gain_db == -3.0
