from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.subtitles import read_srt
from test_studio_playback_integration import app, make_editor


def build(window, invalid):
    window.project.fps_num, window.project.fps_den = 30000, 1001
    window.editor.add_caption(24, 20, "第一段")
    bad = window.editor.add_caption(60, 15, invalid)
    first = window.project.captions[0]
    window.editor.add_caption(80, 10, "第三段")
    window.refresh_captions()
    return first, bad


def test_srt_blank_line_locates_then_round_trips(make_editor, monkeypatch, tmp_path):
    window = make_editor()
    first, bad = build(window, "第二段\n\n继续")
    window.select_caption(first.id)
    out = tmp_path / "captions.srt"
    picks, prompts = [], []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **kw: (picks.append(True) or str(out), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: None)
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a: prompts.append(a[2]) or QMessageBox.StandardButton.Yes)
    window.export_srt()
    assert not picks and not out.exists(), "invalid SRT opened the save dialog"
    assert "Caption 2" in prompts[0] and "00:00:02,002" in prompts[0]
    assert window.selected_caption().id == bad.id
    assert window.timeline.playhead == bad.start
    assert window.caption_text.toPlainText() == bad.text

    window.caption_text.setPlainText("第二段\n继续")
    window.update_caption()
    window.export_srt()
    restored = read_srt(out, window.project.fps)
    assert [(c.start, c.duration, c.text) for c in restored] == [
        (24, 20, "第一段"), (60, 15, "第二段\n继续"), (80, 10, "第三段")]


def test_dismissal_and_pending_draft_are_safe(make_editor, monkeypatch):
    window = make_editor()
    first, bad = build(window, "第二段\n   \n继续")
    window.select_caption(first.id)
    cursor = window.caption_text.textCursor()
    cursor.select(cursor.SelectionType.Document)
    window.caption_text.setTextCursor(cursor)
    for answer in [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]:
        window.caption_text.setPlainText("未应用修改")
        cursor = window.caption_text.textCursor()
        cursor.select(cursor.SelectionType.Document)
        window.caption_text.setTextCursor(cursor)
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *a, **kw: ("", ""))
        monkeypatch.setattr(QMessageBox, "question", lambda *a: answer)
        warnings = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
        window.export_srt()
        assert window.selected_caption().id == first.id
        assert window.caption_text.toPlainText() == "未应用修改"
        assert window.caption_text.textCursor().selectedText() == "未应用修改"
        if answer == QMessageBox.StandardButton.Yes:
            assert "Apply the current caption changes" in window.statusBar().currentMessage()
        assert [c.text for c in window.project.captions][:2] == ["第一段", bad.text]




def test_srt_location_ignores_project_change_during_warning(make_editor, monkeypatch):
    window = make_editor()
    first, bad = build(window, "第二段\n\n继续")
    window.select_caption(first.id)

    def choose(*a):
        window.editor.update_caption(bad.id, text="修正")
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", choose)
    window.export_srt()
    assert window.selected_caption().id == first.id
    assert window.caption_text.toPlainText() == "第一段"


def test_srt_locating_same_cue_keeps_correction_draft(make_editor, monkeypatch):
    window = make_editor()
    _, bad = build(window, "第二段\n\n继续")
    window.select_caption(bad.id)
    window.caption_text.setPlainText("第二段\n继续")
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Yes)
    window.export_srt()
    assert window.timeline.playhead == bad.start
    assert window.caption_text.toPlainText() == "第二段\n继续"
    assert window.selected_caption().text == bad.text
