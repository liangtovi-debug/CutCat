"""Opt-in frozen-app user interface and model storage checks. No network or model loading."""
import hashlib
from pathlib import Path
import tempfile

from PySide6.QtWidgets import QApplication

from . import asr_builtin, asr_model_download, model_hub
from .i18n import get_locale, set_locale


def run_model_checks(window, folder):
    import ssl
    tls = ssl.create_default_context()
    if not tls.check_hostname or tls.verify_mode != ssl.CERT_REQUIRED or not tls.get_ca_certs():
        raise RuntimeError('HTTPS peer checks or trusted roots missing')
    app = QApplication.instance()
    language = get_locale()
    settings = window.workspace_settings
    before = (window.asr_model.text(), window.asr_runtime.text(), window.project.to_dict())
    shots = []
    with tempfile.TemporaryDirectory(dir=folder, prefix='library-') as name:
        root = Path(name)
        fake = root / 'fake.bin'
        fake.write_bytes(b'A' * 2048)
        speech = next(s for s in model_hub.MODEL_REGISTRY if s.id == 'whisper_asr')
        manual = next(s for s in model_hub.MODEL_REGISTRY if s.id == 'facemesh_478')
        try:
            model_hub.import_local_model(speech, fake, root)
        except ValueError:
            if (root / speech.subdir).exists() or model_hub.installed_model_file(speech, root):
                raise RuntimeError('Unverified Whisper was stored')
        else:
            raise RuntimeError('Unverified Whisper import did not fail')
        sample = root / 'fixture.onnx'
        sample.write_bytes(b'B' * 2048)
        dest, digest = model_hub.import_local_model(manual, sample, root)
        sample.write_bytes(b'C' * 2048)
        try:
            model_hub.import_local_model(manual, sample, root)
        except ValueError:
            if (dest.read_bytes() != b'B'*2048 or digest != hashlib.sha256(dest.read_bytes()).hexdigest()
                    or model_hub.installed_model_file(manual, root)):
                raise RuntimeError('Manual data was overwritten or incorrectly trusted')
        else:
            raise RuntimeError('Model collision did not fail')
        from .ui_model_hub import _FOLDER_KEY
        if settings.contains(_FOLDER_KEY):
            raise RuntimeError('Model checks require unused smoke preferences')
        settings.setValue(_FOLDER_KEY, str(root))
        dialog = None
        try:
            window.local_ai_models_action.trigger()
            app.processEvents()
            dialog = window._model_hub_dialog
            window.model_hub_action.trigger()
            if not dialog.isVisible() or dialog is not window._model_hub_dialog or dialog._job is not None:
                raise RuntimeError('Settings did not open a single idle model manager')
            spec, pack = dialog.choice
            if (spec != speech or pack != dialog.recommendation or pack not in asr_model_download.PACKS.values()
                    or not dialog.download_button.isEnabled() or dialog.apply_btn.isEnabled()
                    or dialog.root != root or pack.name not in dialog.destination.text()
                    or asr_builtin._MODELS[pack.name] not in dialog.digest.text()):
                raise RuntimeError('Incorrect model catalog, recommendation or controls')
            for lang, text in [('en', 'Download model…'), ('zh-CN', '下载模型…')]:
                set_locale(lang)
                for _ in range(5):
                    app.processEvents()
                if dialog.download_button.text() != text or 'whisper-cli' not in dialog.runtime.text():
                    raise RuntimeError('Missing locale or runtime notice')
                for button in (dialog.download_button, dialog.import_btn, dialog.apply_btn):
                    if (not button.isVisible() or button.visibleRegion().boundingRect().size() != button.size()
                            or button.fontMetrics().horizontalAdvance(button.text()) > button.width() - 6):
                        raise RuntimeError('Model button clipped')
                file = f'model-hub-{lang}.png'
                if not dialog.grab().save(str(folder / file)):
                    raise RuntimeError('Cannot capture model window')
                shots.append(file)
            if before != (window.asr_model.text(), window.asr_runtime.text(), window.project.to_dict()):
                raise RuntimeError('Preferences or project changed')
        finally:
            if dialog is not None:
                dialog.close()
            settings.remove(_FOLDER_KEY)
            set_locale(language)
            app.processEvents()
    return dict(passed=True, qt_platform=app.platformName(), screenshots=shots,
                ram_bytes=asr_builtin.physical_memory_bytes(), processor=asr_builtin.processor_name(),
                model=pack.name, revision=pack.revision, size=pack.size, fake_rejected=True,
                manual_digest=digest, collision_preserved=True, manual_trusted=False,
                https_roots=len(tls.get_ca_certs()), whisper_inference=False, downloaded=False)
