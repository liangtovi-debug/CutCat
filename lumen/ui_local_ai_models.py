"""Simple, explicit setup for downloadable on-device subtitle models."""
import sys
from urllib.error import URLError

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QProgressBar, QVBoxLayout

from .asr import ASRError
from .asr_model_download import (InstallCancellation, RUNTIME_SIZE, install_recommended,
                                 recommended_pack, supported)
from .i18n import tr
from .i18n_widgets import QDialog, QLabel, QPushButton

TITLE = 'Download local AI models in one click'


class LocalAiModelsDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.pack = recommended_pack()
        self._job = None
        self.setWindowTitle(tr(TITLE))
        self.resize(420, self.sizeHint().height())
        layout = QVBoxLayout(self)
        title = QLabel(tr('Local automatic subtitles'))
        layout.addWidget(title)
        details = QLabel(tr('Recommended for this computer: {tier}. Up to {mb} MB to download.',
                            tier=tr(self.pack.label), mb=(self.pack.size + RUNTIME_SIZE + 999999) // 1000000))
        details.setWordWrap(True)
        layout.addWidget(details)
        instructions = QLabel(tr('After setup, just click Generate subtitles. Check and correct the words on the timeline. Audio and video stay on your device.'))
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.status = QLabel(tr('This download currently sets up local automatic subtitles only.'))
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.download_button = QPushButton(tr(TITLE))
        self.download_button.setObjectName('downloadLocalAiModels')
        self.download_button.clicked.connect(self.start_download)
        layout.addWidget(self.download_button)
        self.cancel_button = QPushButton(tr('Cancel download'))
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_download)
        layout.addWidget(self.cancel_button)
        close = QPushButton(tr('Close'))
        close.clicked.connect(self.reject)
        layout.addWidget(close)
        if not supported():
            self.download_button.setEnabled(False)
            self.status.setText(tr('Automatic model downloads are currently available on Windows x64.'))

    def start_download(self):
        if self._job is not None or not supported() or self.owner.closing:
            return
        self.download_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status.setText(tr('Checking files and downloading missing components…'))
        self.progress.setValue(0)
        self.progress.show()

        def operation(cancel, progress):
            try:
                return install_recommended(self.pack, cancel, progress), None
            except ASRError as exc:
                return None, str(exc)
            except (URLError, TimeoutError):
                return None, 'Could not reach the download server. Check your connection and retry.'
            except (OSError, ValueError):
                return None, 'The model could not be installed. Check storage access and retry.'

        def done(result):
            installed, error = result
            if error:
                self.status.setText(tr(error))
            else:
                self.progress.setValue(100)
                self.status.setText(tr('Local subtitles are ready. Select an audio or video clip and click Generate captions.'))

        def register(job):
            job.cancel = InstallCancellation()
            self._job = job
            job.progress.connect(lambda v: self.progress.setValue(max(0, min(100, int(v * 100))))
                                 if not job.cancel.is_set() else None)
            job.finished.connect(self._finished)

        self.owner.start_job(tr('Setting up local subtitles…'), operation, done,
                             'local_model_download', before_start=register)

    def cancel_download(self):
        if self._job is not None:
            self._job.cancel.set()
            self.cancel_button.setEnabled(False)
            self.status.setText(tr('Canceling download…') if self._job.cancel.is_set()
                                else tr('Finishing installation…'))

    def _finished(self):
        if self._job is not None and self._job.cancel.is_set():
            self.status.setText(tr('Download canceled. You can try again.'))
        self._job = None
        self.cancel_button.setEnabled(False)
        self.download_button.setEnabled(supported() and not self.owner.closing)

    def done(self, result):
        if self._job is not None:
            self.cancel_download()
            return
        super().done(result)

    def closeEvent(self, event):
        if self._job is not None:
            self.cancel_download()
            event.ignore()
            return
        super().closeEvent(event)


def open_local_ai_models(window):
    # The runtime installer is Windows x64 only. Mac downloads verified data
    # files, with a separate explicit subtitle preference and runtime check.
    if sys.platform == 'darwin' and not supported():
        from .ui_model_hub import open_model_hub
        return open_model_hub(window, speech=True)
    dialog = getattr(window, '_local_ai_models_dialog', None)
    if dialog is None:
        dialog = LocalAiModelsDialog(window)
        window._local_ai_models_dialog = dialog
        dialog.finished.connect(lambda *_: setattr(window, '_local_ai_models_dialog', None))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
