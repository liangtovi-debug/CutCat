from contextlib import contextmanager
import errno
import os
from pathlib import Path

import pytest

from PySide6.QtWidgets import QFileDialog, QMessageBox
from lumen.model import Caption
from lumen.subtitles import read_srt
from test_studio_playback_integration import app, make_editor


def seed(window):
    window.project.fps_num, window.project.fps_den = 30000, 1001
    window.editor.add_caption(24, 30, "开始🎬\n第一行")
    return window.project.captions[0]


def pick(monkeypatch, callback):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", callback)


def test_late_asr_requires_review_before_subtitle_export(make_editor, tmp_path, monkeypatch):
    window = make_editor()
    first = seed(window)
    out = tmp_path / "captions.srt"

    def choose(*a, **kw):
        window.add_recognized_captions([Caption("asr-new", 60, 15, "后到字幕")])
        return str(out), ""

    pick(monkeypatch, choose)
    window.export_srt()
    assert not out.exists(), "export published an unreviewed ASR edit"
    assert "project changed" in window.statusBar().currentMessage().lower()
    assert len(window.project.captions) == 2
    pick(monkeypatch, lambda *a, **kw: (str(out), ""))
    window.export_srt()
    restored = read_srt(out, window.project.fps)
    assert [(c.start, c.duration, c.text) for c in restored] == [
        (first.start, first.duration, first.text), (60, 15, "后到字幕")]


def test_srt_destination_extension_and_non_overwrite(make_editor, tmp_path, monkeypatch):
    window = make_editor()
    first = seed(window)
    selected = tmp_path / "subtitles.v1"
    out = tmp_path / "subtitles.v1.srt"
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))

    def choose(*a, **kw):
        assert kw["options"] & QFileDialog.Option.DontConfirmOverwrite
        out.write_bytes(b"keep original")
        return str(selected), ""

    pick(monkeypatch, choose)
    window.export_srt()
    assert out.read_bytes() == b"keep original"
    assert not selected.exists()
    assert len(warnings) == 1 and "Choose a new filename" in warnings[0]
    pick(monkeypatch, lambda *a, **kw: (str(tmp_path / "second"), ""))
    window.export_srt()
    target = tmp_path / "second.srt"
    assert read_srt(target, window.project.fps)[0].text == first.text


def test_srt_cancel_has_no_artifact(make_editor, tmp_path, monkeypatch):
    window = make_editor()
    seed(window)
    pick(monkeypatch, lambda *a, **kw: ("", ""))
    window.export_srt()
    assert not list(tmp_path.glob("*.srt"))


@pytest.mark.skipif(os.name != "nt", reason="Windows no-replace publication")
def test_srt_failed_write_leaves_no_output_and_same_name_can_be_retried(
        make_editor, tmp_path, monkeypatch):
    window = make_editor()
    first = seed(window)
    original = window.project.to_dict(), window.editor.revision, window.revision
    out = tmp_path / "captions.srt"
    pick(monkeypatch, lambda *a, **kw: (str(out), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    real_open = Path.open

    @contextmanager
    def failing_open(path, mode="r", *args, **kwargs):
        if mode != "x":
            with real_open(path, mode, *args, **kwargs) as stream:
                yield stream
            return
        with real_open(path, mode, *args, **kwargs) as stream:
            class InterruptedWriter:
                def write(self, text):
                    stream.write(text[:12])
                    stream.flush()
                    assert path.stat().st_size == 12
                    raise OSError(errno.ENOSPC, "Injected subtitle write failure")
            yield InterruptedWriter()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", failing_open)
        window.export_srt()

    assert len(warnings) == 1 and "Injected subtitle write failure" in warnings[0]
    assert not out.exists(), "failed export left a truncated SRT at the chosen path"
    assert not list(tmp_path.iterdir())
    window.export_srt()
    assert len(warnings) == 1
    assert read_srt(out, window.project.fps)[0].text == first.text
    assert list(tmp_path.iterdir()) == [out]
    assert (window.project.to_dict(), window.editor.revision, window.revision) == original


@pytest.mark.skipif(os.name != "nt", reason="Windows no-replace publication")
def test_srt_final_publication_does_not_clobber_late_file(
        make_editor, tmp_path, monkeypatch):
    window = make_editor()
    first = seed(window)
    out = tmp_path / "captions.srt"
    pick(monkeypatch, lambda *a, **kw: (str(out), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    real_rename = os.rename

    def publish(source, target):
        if Path(target) == out:
            assert not out.exists()
            assert read_srt(source, window.project.fps)[0].text == first.text
            with out.open("xb") as stream:
                stream.write(b"late competing writer")
        return real_rename(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", publish)
        window.export_srt()

    assert len(warnings) == 1 and "Choose a new filename" in warnings[0]
    assert out.read_bytes() == b"late competing writer"
    assert list(tmp_path.iterdir()) == [out]
