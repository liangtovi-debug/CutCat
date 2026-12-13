import pytest
from lumen import final_frame_preview
from PySide6.QtGui import QAction, QColor, QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.i18n import tr
from lumen.ui_project_tabs import project_tab_host
from test_studio_export_resolution import project
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor



def invoke(page):
    next(a for a in page.findChildren(QAction)
         if a.text().startswith("Export current frame (PNG)")).trigger()


def test_png_from_project_composite_not_stale_monitor(app, project, tmp_path, monkeypatch):
    page = project
    page.seek_frame(1)
    stale = QImage(16, 16, QImage.Format.Format_RGB888)
    stale.fill(QColor("lime"))
    page.video._image = stale
    out = tmp_path / "final.png"
    frames = []
    capture = final_frame_preview.capture_final_frame_preview

    def record(snapshot, frame, **kwargs):
        frames.append(frame)
        return capture(snapshot, frame, **kwargs)

    monkeypatch.setattr(final_frame_preview, "capture_final_frame_preview", record)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))

    def choose(*_, **__):
        # A decoder tick during the picker must not choose a different frame.
        page.display_playhead(2)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    invoke(page)
    pump(app, lambda: not page.jobs, "Frame export did not finish", timeout=45)
    assert not warnings, warnings
    assert frames == [1]
    result = QImage(str(out))
    assert (result.width(), result.height()) == (160, 90)
    left, right = result.pixelColor(25, 45), result.pixelColor(135, 45)
    assert left.red() > 160 and left.green() < 60
    assert right.blue() > 160 and right.green() < 60


@pytest.mark.parametrize("change", ["edit", "tab-cycle", "cancel"])
def test_png_save_picker_checks_reviewed_project(project, tmp_path, monkeypatch, change):
    page = project
    page.seek_frame(1)
    stale = QImage(16, 16, QImage.Format.Format_RGB888)
    stale.fill(QColor("lime"))
    page.video._image = stale
    out = tmp_path / "obsolete.png"

    def choose(*_, **__):
        if change == "cancel":
            return "", ""
        if change == "edit":
            assert page.edit(lambda: page.editor.add_caption(0, 1, "Edit", "en"))
        if change == "tab-cycle":
            host = project_tab_host(page)
            host.add_draft(type(page)())
            host.tabs.setCurrentWidget(page)
        page.video._image = stale
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    invoke(page)
    assert not page.jobs and not out.exists()
    assert (str(tr('The project changed while export was open. Review the timeline and start export again.')) in page.statusBar().currentMessage()) == (change != "cancel")


@pytest.mark.parametrize("race", [False, True])
def test_still_png_does_not_replace_other_files(app, project, tmp_path, monkeypatch, race):
    out = tmp_path / "existing.png"
    original = b"another complete file"
    capture = final_frame_preview.capture_final_frame_preview
    if race:
        def competing(snapshot, frame, **kwargs):
            result = capture(snapshot, frame, **kwargs)
            out.write_bytes(original)
            return result
        monkeypatch.setattr(final_frame_preview, "capture_final_frame_preview", competing)
    else:
        out.write_bytes(original)

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    assert project.export_current_frame_png(str(out)) is not None
    pump(app, lambda: not project.jobs, "Frame export did not finish", timeout=30)
    assert len(warnings) == 1 and "does not overwrite" in warnings[0]
    assert out.read_bytes() == original
    assert not list(tmp_path.glob(".cutcat-still-*"))
