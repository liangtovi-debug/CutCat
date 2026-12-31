"""Explicit, cancellable model file management. Opening this view is offline."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import stat
import sys

from PySide6.QtCore import QSignalBlocker, QStorageInfo, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMessageBox, QProgressBar,
                               QSizePolicy, QVBoxLayout)

from . import asr_builtin, asr_model_download as download, model_hub as store
from .i18n import get_locale, locale_events, tr, tr_error
from .i18n_widgets import (QDialog, QLabel, QLineEdit, QListWidget, QPushButton,
                           QScrollArea, QWidget)
from .model_consumer import apply_selection, prepare_selection, selected_pack
from . import model_storage as storage

_FOLDER_KEY = 'localModels/library'
_SPEECH = next(spec for spec in store.MODEL_REGISTRY if spec.id == 'whisper_asr')
_GIB = 1024 ** 3


def _suggested_folder(default):
    """Suggest a mounted local data volume, never choose one on the user's behalf."""
    if sys.platform == 'darwin':
        volumes = [v for v in QStorageInfo.mountedVolumes()
                   if v.rootPath().startswith('/Volumes/') and bytes(v.device()).startswith(b'/dev/disk')
                   and v.isValid() and v.isReady() and not v.isReadOnly()]
        if volumes:
            return max(volumes, key=lambda v: v.bytesAvailable()).rootPath()
    return str(default)


def _stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(storage.INVALID)
    return _identity(info)


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _recommended(root, free):
    for name in asr_builtin.ranked_models():
        pack = download.PACKS.get(name)
        if pack and free >= store.storage_required(pack.size, root):
            return pack
    return None


def _label():
    label = QLabel()
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
    return label


def _path_line():
    line = QLineEdit()
    line.setReadOnly(True)
    return line


def _button(text, slot):
    button = QPushButton(tr(text))
    button.setAutoDefault(False)
    button.clicked.connect(slot)
    return button


def _confirm(parent, text):
    box = QMessageBox(parent)
    box.setWindowTitle(tr('Open-Source Model Manager'))
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    try:
        return box.exec() == QMessageBox.StandardButton.Yes
    finally:
        box.deleteLater()


class ModelHubDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.owner = window
        self._job = None
        self._proof = None
        self._choices = ([(_SPEECH, pack) for pack in download.PACKS.values()] +
                         [(spec, None) for spec in store.MODEL_REGISTRY if spec != _SPEECH])
        saved = window.workspace_settings.value(_FOLDER_KEY, '')
        self.root = Path(saved) if isinstance(saved, str) and saved else store.DEFAULT_MODEL_HUB_DIR
        self.setWindowTitle(tr('Open-Source Model Manager'))
        self.resize(880, 600)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        self.hardware = _label()
        layout.addWidget(self.hardware)
        folder = QHBoxLayout()
        self.path = _path_line()
        self.path.setAccessibleName(tr('Model library'))
        self.choose_btn = _button('Choose folder…', self._choose)
        self.default_btn = _button('Default folder', lambda: self._set_root(store.DEFAULT_MODEL_HUB_DIR))
        folder.addWidget(self.path, 1)
        folder.addWidget(self.choose_btn)
        folder.addWidget(self.default_btn)
        layout.addLayout(folder)

        body = QHBoxLayout()
        self.models = QListWidget()
        self.models.setMinimumWidth(225)
        self.models.setWordWrap(True)
        self.models.setAccessibleName(tr('Model'))
        self.models.setSpacing(3)
        self.models.setTextElideMode(Qt.TextElideMode.ElideNone)
        body.addWidget(self.models, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        info = QVBoxLayout(content)
        self.title, self.description, self.state, self.runtime = [_label() for _ in range(4)]
        strong = self.title.font()
        strong.setBold(True)
        self.title.setFont(strong)
        self.destination = _path_line()
        self.destination.setAccessibleName(tr('Model destination'))
        self.digest = _path_line()
        self.digest.setAccessibleName('SHA-256')
        for item in (self.title, self.description, self.destination, self.digest, self.state, self.runtime):
            info.addWidget(item)
        info.addStretch(1)
        scroll.setWidget(content)
        right = QVBoxLayout()
        right.addWidget(scroll, 1)
        self.download_button = _button('Download model…', self._download)
        self.download_button.setObjectName('downloadLocalAiModels')
        self.import_btn = _button('Import file…', self._import_selected)
        self.check_btn = _button('Verify again', self._check)
        self.apply_btn = _button('Use for subtitles…', self._apply)
        self.page_btn = _button('Open official page…', self._open_homepage)
        for buttons in ((self.download_button, self.import_btn, self.check_btn),
                        (self.apply_btn, self.page_btn)):
            line = QHBoxLayout()
            for button in buttons:
                line.addWidget(button)
            line.addStretch(1)
            right.addLayout(line)
        body.addLayout(right, 2)
        layout.addLayout(body, 1)

        self.status = _label()
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        footer = QHBoxLayout()
        self.diag_btn = _button('Component Diagnostics…', self._open_diagnostics)
        self.cancel_button = _button('Cancel task', self._cancel)
        self.close_btn = _button('Close', self.reject)
        footer.addWidget(self.diag_btn)
        footer.addStretch(1)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.close_btn)
        layout.addLayout(footer)
        self.models.currentRowChanged.connect(self._changed)
        locale_events.changed.connect(self.refresh)
        window.asr_model.textChanged.connect(self.refresh)
        window.asr_runtime.textChanged.connect(self.refresh)
        self._set_root(self.root)

    @property
    def choice(self):
        return self._choices[max(0, self.models.currentRow())]

    def _select_speech(self):
        if self._job is None:
            try:
                path = self.root / _SPEECH.subdir
                pick = _recommended(path, store.storage_free(path)) or download.recommended_pack()
            except (ValueError, OSError):
                pick = download.recommended_pack()
            self.models.setCurrentRow(self._choices.index((_SPEECH, pick)))

    def _set_root(self, folder):
        self.root = folder
        self._proof = None
        self.status.clear()
        self.refresh()
        self._select_speech()

    def _choose(self):
        path = QFileDialog.getExistingDirectory(
            self, tr('Choose a model library on a local or external disk'),
            _suggested_folder(self.root),
            QFileDialog.Option.ShowDirsOnly | QFileDialog.Option.DontResolveSymlinks)
        if path:
            self._set_root(Path(path))

    def _changed(self, *_):
        self.status.clear()
        self.refresh()

    def _set_controls(self, safe, present, room, verified):
        busy = self._job is not None
        speech = self.choice[1] is not None
        for widget in (self.models, self.choose_btn, self.default_btn, self.diag_btn, self.page_btn):
            widget.setEnabled(not busy)
        # Every registered model now has an explicit next action. Only pinned
        # Whisper packs can be downloaded and verified inside the app; other
        # models are license/source-specific and must be imported locally or
        # opened at their official page rather than silently guessed.
        self.download_button.setVisible(True)
        self.download_button.setText(tr('Download model…') if speech else tr('Download / official page…'))
        self.download_button.setToolTip(
            tr('Pinned model package: download, verify and optionally use it.') if speech else
            tr('No pinned in-app package for this model. Open the official page or import a local file; the app will not guess a download.'))
        self.check_btn.setVisible(speech)
        self.apply_btn.setVisible(speech)
        self.download_button.setEnabled(not busy and safe and (not present if speech else True)
                                       and (room if speech else True)
                                       and (sys.platform in {'darwin', 'win32'} if speech else True))
        self.import_btn.setEnabled(not busy and safe and not present and room)
        self.check_btn.setEnabled(not busy and safe and present)
        self.apply_btn.setEnabled(not busy and verified)
        self.cancel_button.setEnabled(busy and not self._job.cancel.is_set())

    def refresh(self, *_):
        from .asr_builtin import _MODELS
        zh = get_locale() == 'zh-CN'
        row = max(0, self.models.currentRow())
        spec, pack = self._choices[row]
        self.path.setText(str(self.root))
        free, safe = 0, False
        try:
            volume_path = self.root / spec.subdir
            free = store.storage_free(volume_path)
            speech_path = self.root / _SPEECH.subdir
            self.recommendation = _recommended(speech_path, free) if pack else None
            files = store.library_files(spec, self.root)
            needed = store.storage_required(pack.size, volume_path) if pack else 0
            safe = True
        except (ValueError, OSError):
            files, self.recommendation = (), None
        target = self.root / spec.subdir
        if pack:
            target /= pack.name
        self.destination.setText(str(target))
        self.destination.setCursorPosition(len(str(target)))
        cpu = asr_builtin.processor_name() or platform.machine()
        ram = asr_builtin.physical_memory_bytes()
        empty = tr('Unknown')
        device = tr('{cpu} · {cores} cores · {ram} RAM · {free} free',
                    cpu=cpu, cores=os.cpu_count() or empty, ram=f'{ram/_GIB:g} GiB' if ram else empty,
                    free=f'{free/_GIB:.2f} GiB' if safe else empty)
        if not safe:
            note = tr('Folder unavailable or unsafe. Select a local folder.')
        elif not pack:
            note = tr('Storage only. No automatic configuration, execution or download.')
        elif self.recommendation is None:
            note = tr('Not enough free space on the selected volume.')
        else:
            note = tr('Suggested file: {model}. External storage is supported.',
                      model=self.recommendation.name[5:-4])
        self.hardware.setText(f'{device}\n{note}')
        with QSignalBlocker(self.models):
            changed = self.models.count() != len(self._choices)
            if changed:
                self.models.clear()
            for index, (entry, item) in enumerate(self._choices):
                title = entry.name_zh if zh else entry.name_en
                if item:
                    title = 'Whisper ' + item.name[5:-4]
                    if item == self.recommendation:
                        title += '  ★'
                if changed:
                    self.models.addItem(title)
                label = self.models.item(index)
                if label.text() != title:
                    label.setText(title)
                label.setToolTip(title)
            self.models.setCurrentRow(row)
        self.title.setText(spec.name_zh if zh else spec.name_en)
        present = bool(pack and target in files)
        verified = False
        if self._proof and self._proof[0] == target and present:
            try:
                verified = self._proof[1] == _stamp(target)
            except (ValueError, OSError):
                pass
        self.digest.setVisible(pack is not None)
        room = True
        if pack:
            room = safe and free >= needed
            self.digest.setText('SHA-256  ' + _MODELS[pack.name])
            self.digest.setToolTip(_MODELS[pack.name])
            self.digest.setCursorPosition(0)
            self.description.setText(tr(
                'Multilingual subtitles · {tier} · {size} MB · MIT\n'
                'ggerganov/whisper.cpp @ {revision} · Files only. No app or media is uploaded.',
                tier=tr(pack.label), size=f'{pack.size/1e6:.2f}', revision=pack.revision[:12]))
            if verified:
                file_state = tr('Verified at last check')
            elif present:
                file_state = tr('Present · verify before use')
            else:
                file_state = tr('No verified copy here')
            if safe and not room and not present:
                file_state = tr('Not enough free space on the selected volume.')
            current = self.owner.asr_model.text().strip()
            if not current:
                config = tr('No subtitle model path selected')
            elif current == str(target) and selected_pack(self.owner) == pack:
                config = tr('Selected for subtitles · checked again before use')
            elif selected_pack(self.owner):
                config = tr('Another verified selection is configured')
            else:
                config = tr('Manual subtitle path · unverified')
            count = len(files) - int(present)
            self.state.setText(f'{file_state}  ·  {config}' +
                               ('\n' + str(tr('Other files here: {count} · not checked', count=count)) if count else ''))
            manual = self.owner.asr_runtime.text().strip()
            if sys.platform != 'darwin':
                runtime = tr('For a Windows x64 runtime and model, use the one-click installer in Settings.')
            elif manual:
                runtime = tr('Manual whisper-cli path · not authenticated. Confirm trust separately before transcription.')
            else:
                runtime = tr('No verified Mac runtime. To transcribe, select a trusted whisper-cli in Component Diagnostics.')
            self.runtime.setText(runtime)
        else:
            self.description.setText(tr('Import only · {size} · {types}\nIntended use: {purpose}',
                size=spec.size_hint, types=', '.join(spec.expected_ext),
                purpose=spec.purpose_zh if zh else spec.purpose_en))
            self.state.setText(tr('Unverified local files: {count}. License and compatibility unknown.', count=len(files)))
            self.runtime.setText(tr('Storage only. No automatic configuration, execution or download.'))
        if not safe:
            self.state.setText(note)
            self._proof = None
        self._set_controls(safe, present, room, verified and safe)
        if not self._job and not self.status.text():
            self.status.setText(tr('Choose a folder first. Only confirmed transfers remember it. Existing files are never replaced.'))

    def _open_homepage(self):
        spec, pack = self.choice
        link = pack.url.replace('/resolve/', '/blob/') if pack else spec.homepage_url
        QDesktopServices.openUrl(QUrl(link))

    def _open_diagnostics(self):
        from .ui_component_setup import open_component_setup
        open_component_setup(self.owner)

    def _failed(self, error):
        from .i18n_catalog_model_hub import ZH_CN
        self.status.setText(tr(str(error)) if str(error) in ZH_CN else tr_error(error))

    def _start(self, operation, success):
        if self._job is not None or self.owner.closing:
            return

        def run(cancel, progress):
            try:
                return operation(cancel, progress), None
            except (OSError, ValueError) as exc:
                return None, exc

        def done(result):
            value, error = result
            if error is not None:
                self._failed(error)
            else:
                try:
                    success(value)
                except (ValueError, OSError) as exc:
                    self._failed(exc)

        def register(job):
            self._job = job
            job.cancel = download.InstallCancellation()
            job.progress.connect(self._progress)
            job.finished.connect(self._finished)
            self.progress.setValue(0)
            self.progress.show()
            self.status.setText(tr('Checking model files…'))
            self.refresh()

        self.owner.start_job(tr('Managing local models…'), run, done,
                             'model_library', before_start=register)

    def _progress(self, value):
        if self._job is not None and not self._job.cancel.is_set():
            self.progress.setValue(max(0, min(100, int(value * 100))))

    def _finished(self):
        if self._job.cancel.is_set():
            self.status.setText(tr('Task canceled. Preferences unchanged.'))
        self._job = None
        self.progress.hide()
        self.refresh()

    def _cancel(self):
        if self._job is not None:
            self._job.cancel.set()
            self.cancel_button.setEnabled(False)
            self.status.setText(tr('Canceling…') if self._job.cancel.is_set() else tr('Finishing installation…'))

    def done(self, result):
        if self._job is not None:
            self._cancel()
            return
        super().done(result)

    def closeEvent(self, event):
        if self._job is not None:
            self._cancel()
            event.ignore()
            return
        super().closeEvent(event)

    def _download(self):
        if not self.download_button.isEnabled():
            return
        if self.choice[1] and sys.platform == 'darwin':
            self._transfer(None)
            return
        # Unpinned models must not be auto-downloaded from an invented URL.
        # Give the user a visible, honest route instead of hiding the button.
        self.status.setText(tr('This model has no pinned in-app download package yet. Opening its official page; import the exact local file after review.'))
        self._open_homepage()

    def _import_selected(self):
        if not self.import_btn.isEnabled():
            return
        spec, pack = self.choice
        filters = '*.bin' if pack else ' '.join('*' + ext for ext in spec.expected_ext)
        path, _ = QFileDialog.getOpenFileName(
            self, tr('Import local model file'), '', f'Model ({filters})',
            options=QFileDialog.Option.DontResolveSymlinks)
        if path:
            self._transfer(Path(path))

    def _transfer(self, source):
        spec, pack = self.choice
        folder = self.root
        if self._job is not None or (source is None and not pack):
            return
        try:
            location = store.storage_identity(folder / spec.subdir)
            snapshot = storage.inspect_file(source) if source else None
            size = snapshot[1].st_size if source else pack.size
            target = folder / spec.subdir / (pack.name if pack else source.name)
            if source and (source.suffix.lower() not in spec.expected_ext or source.name.startswith('.')
                           or any(ord(c) < 32 for c in source.name)):
                raise ValueError(storage.INVALID)
            if pack and size != pack.size:
                raise ValueError(storage.MISMATCH)
            if os.path.lexists(target):
                raise ValueError(storage.CONFLICT)
            if store.storage_free(target.parent) < store.storage_required(size, target.parent):
                raise ValueError(storage.SPACE)
        except (ValueError, OSError) as exc:
            self._failed(exc)
            return
        text = tr('Import this file?') if source else tr('Download this file from Hugging Face?')
        action = (tr('Verify against the fixed MIT release. No runtime is installed.') if pack else
                  tr('Unverified file. Its license is unknown. Store only, without running it.'))
        question = tr('{action}\n{origin}\n\nSave {size} bytes to\n{path}\n\n{notice}\nRemember this library after success. Subtitle settings stay unchanged.',
                      action=text, origin=str(source or pack.url), size=f'{size:,}', path=str(target), notice=action)
        if not _confirm(self, question):
            return

        def operation(cancel, progress):
            stamps = []
            kwargs = dict(cancel=cancel, progress=progress, location=location, verified_stat=stamps.append)
            if source:
                saved = store.import_local_model(spec, source, folder, pack=pack,
                                                 source_snapshot=snapshot, **kwargs)
            else:
                saved = store.download_model(pack, folder, **kwargs)
            return *saved, _identity(stamps[0])

        def stored(value):
            dest, digest, stamp = value
            if _stamp(dest) != stamp:
                raise ValueError(storage.CHANGED)
            settings = self.owner.workspace_settings
            settings.setValue(_FOLDER_KEY, str(folder))
            settings.sync()
            if pack:
                self._proof = (dest, stamp)
                message = tr('Saved and verified · {name}. Select “Use for subtitles” to configure.', name=dest.name)
            else:
                message = tr('Stored unverified · {name}. SHA-256: {sha}', name=dest.name, sha=digest)
            if settings.status() != settings.Status.NoError:
                message = tr('File saved. The library location could not be remembered.')
            self.status.setText(message)

        self._start(operation, stored)

    def _check(self):
        spec, pack = self.choice
        if not pack or self._job is not None:
            return
        path = self.root / spec.subdir / pack.name
        self._proof = None

        def operation(cancel, progress):
            stamp = _stamp(path)
            store.verify_model_file(path, pack, cancel=cancel)
            if stamp != _stamp(path):
                raise ValueError(storage.CHANGED)
            return path, stamp

        def done(proof):
            if proof[1] != _stamp(proof[0]):
                raise ValueError(storage.CHANGED)
            self._proof = proof
            self.status.setText(tr('Size and SHA-256 matched. Runtime not tested.'))

        self._start(operation, done)

    def _apply(self):
        spec, pack = self.choice
        if not pack or self._job is not None or not self.apply_btn.isEnabled():
            return
        target = self.root / spec.subdir / pack.name
        try:
            pending = prepare_selection(self.owner, target)
        except (ValueError, OSError) as exc:
            self._failed(exc)
            return
        old = self.owner.asr_model.text().strip() or tr('Not configured')
        if not _confirm(self, tr(
                'Change the automatic subtitle model?\n\nCurrent: {old}\nNew: {new}\n\n'
                'Only the model preference will change. No runtime will be trusted or started.',
                old=old, new=str(target))):
            return

        def done(checked):
            apply_selection(self.owner, checked)
            self.status.setText(tr('Subtitle model selected. A trusted runtime is still required.'))

        self._start(lambda cancel, progress: pending.verify(cancel), done)


def open_model_hub(window, *, speech=False):
    dialog = getattr(window, '_model_hub_dialog', None)
    if dialog is None:
        dialog = ModelHubDialog(window)
        window._model_hub_dialog = dialog
        dialog.finished.connect(lambda *_: setattr(window, '_model_hub_dialog', None))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    if speech:
        dialog._select_speech()
    dialog.refresh()
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
