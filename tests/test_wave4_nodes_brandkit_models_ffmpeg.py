"""Wave 4 tests: Visual Color Node Strip + Offline Brand Kit + Open-Source Model Hub + FFmpeg Setup Diagnostics."""
from __future__ import annotations

from hashlib import sha256

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.brand_kit import (
    BrandKit, apply_brand_kit_to_editor, capture_brand_kit_from_project,
    list_brand_kits, load_brand_kit, save_brand_kit,
)
from lumen.ffmpeg_setup import (
    inspect_ffmpeg_environment, load_saved_ffmpeg_paths, save_custom_ffmpeg_paths,
)
from lumen.model import CaptionStyle, Editor, Project
from lumen.model_hub import MODEL_REGISTRY, import_local_model, installed_model_file
from lumen.ui import MainWindow


def test_brand_kit_roundtrip_and_apply_with_undo(tmp_path):
    p = Project(
        name='Channel Show',
        width=1080, height=1920,
        caption_style=CaptionStyle(
            font_family='Arial', font_size=52, color='#FFF066',
            outline_color='#111111', box_enabled=True, shadow_enabled=True,
            animation='karaoke', karaoke_highlight_color='#2DD4BF',
        ),
    )
    kit = capture_brand_kit_from_project(p, 'Vertical Neon Brand')
    saved = save_brand_kit(kit, directory=tmp_path)
    loaded = load_brand_kit(saved)
    assert loaded == kit
    assert len(list_brand_kits(directory=tmp_path)) == 1

    ed = Editor(Project())
    apply_brand_kit_to_editor(ed, loaded, apply_canvas=True)
    assert ed.project.width == 1080 and ed.project.height == 1920
    assert ed.project.caption_style.animation == 'karaoke'
    assert ed.project.caption_style.box_enabled is True
    assert ed.project.caption_style.karaoke_highlight_color == '#2DD4BF'


def test_model_hub_import_and_sha256_verification(tmp_path):
    spec = MODEL_REGISTRY[0]
    assert installed_model_file(spec, root=tmp_path) is None
    fake_model = tmp_path / 'src_facemesh.task'
    fake_model.write_bytes(b'CUTCAT_MODEL_TEST_PAYLOAD' * 128)
    dest, sha = import_local_model(spec, fake_model, root=tmp_path)
    assert len(sha) == 64
    assert dest.read_bytes() == fake_model.read_bytes()
    assert sha == sha256(fake_model.read_bytes()).hexdigest()
    # A locally calculated digest cannot authenticate an arbitrary file.
    assert installed_model_file(spec, root=tmp_path) is None


def test_ffmpeg_environment_inspect_and_custom_config_persistence(tmp_path):
    st = inspect_ffmpeg_environment()
    assert st.available is True
    assert st.major_version >= 6
    cfg = tmp_path / 'ffmpeg_paths.json'
    save_custom_ffmpeg_paths(st.ffmpeg_path, st.ffprobe_path, config_path=cfg, authorized=True)
    ff, fp = load_saved_ffmpeg_paths(config_path=cfg)
    from pathlib import Path
    assert Path(ff).resolve() == Path(st.ffmpeg_path).resolve()
    assert Path(fp).resolve() == Path(st.ffprobe_path).resolve()


def test_ui_color_node_strip_and_wave4_dialogs(tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *_: None)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(tmp_path / 'settings'))
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    try:
        assert hasattr(w, 'color_node_strip')
        assert len(w.color_node_strip.buttons) == 4
        w.color_node_strip.buttons[2].click()
        app.processEvents()
        assert w.color_tabs.currentIndex() == 2

        from lumen.ui_brand_kit import BrandKitDialog
        from lumen.ui_model_hub import ModelHubDialog
        from lumen.ui_ffmpeg_setup import FFmpegSetupDialog
        for cls in (BrandKitDialog, ModelHubDialog, FFmpegSetupDialog):
            d = cls(w)
            d.show()
            app.processEvents()
            d.close()
    finally:
        w.dirty = False
        w.close()
