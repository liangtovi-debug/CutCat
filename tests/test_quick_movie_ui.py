import os
from pathlib import Path
import subprocess

import pytest
pytest.importorskip('PySide6')
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.i18n import set_locale
from lumen.i18n_widgets import QDialog, QLabel, QPlainTextEdit, QPushButton
from lumen.media import ffmpeg_binary, probe
from lumen.model import Project
from lumen.render import RenderEngine
from test_ui import app, window, pump_until


def video(path, color, wav=None):
    args = [ffmpeg_binary(), '-v', 'error', '-f', 'lavfi', '-i',
            f'color={color}:s=160x96:r=30']
    if wav:
        args += ['-i', str(wav), '-t', '6', '-shortest', '-c:a', 'aac']
    else:
        args += ['-t', '2']
    subprocess.run([*args, '-c:v', 'libx264', '-threads:v', '1', str(path)],
                   check=True, timeout=30)
    return probe(path)


def install_media(w, media):
    for item in media:
        w.editor.add_media(item)
    w.refresh()
    w.bin.clearSelection()


def launch_sentence(w, app, text, *, reject_and_edit=False):
    results = []
    def fill():
        dialog = next((d for d in w.findChildren(QDialog, 'sentenceMovieDialog') if d.isVisible()), None)
        if dialog is None:
            return
        field = dialog.findChild(QPlainTextEdit, 'sentenceMovieRequest')
        button = dialog.findChild(QPushButton, 'submitSentenceMovie')
        try:
            if reject_and_edit:
                field.setPlainText('自动加背景音乐')
                button.click()
                status = dialog.findChild(QLabel, 'sentenceMovieStatus')
                assert dialog.isVisible() and status.text()
                results.append('unsupported rejected')
            field.setPlainText(text)
            button.click()
            results.append('submitted')
        except BaseException as exc:
            results.append(exc)
            dialog.reject()
    QTimer.singleShot(25, fill)
    timer = QTimer(w)
    timer.setSingleShot(True)
    def escape():
        for d in w.findChildren(QDialog, 'sentenceMovieDialog'):
            if d.isVisible(): d.reject()
    timer.timeout.connect(escape)
    timer.start(1500)
    QTest.mouseClick(w.sentence_movie_button, Qt.MouseButton.LeftButton)
    timer.stop()
    assert results and results[-1] == 'submitted', results


@pytest.fixture
def opened(app, monkeypatch):
    start = set(getattr(app, '_movie_draft_windows', {}))
    def current():
        return [item for key, item in getattr(app, '_movie_draft_windows', {}).items() if key not in start]
    yield current
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.Discard)
    for movie in current():
        movie.dirty = False
        movie.close()
    app.processEvents()


@pytest.mark.parametrize('locale', ('zh-CN','en'))
def test_header_one_click_keeps_source_and_creates_editable_movie(
        window, app, opened, tmp_path, monkeypatch, locale):
    w = window
    set_locale(locale)
    w.resize(1000, 700)
    w.show()
    w.editor.project.width, w.editor.project.height = 160, 96
    install_media(w, [video(tmp_path/'red.mp4', 'red'), video(tmp_path/'blue.mp4', 'blue')])
    saved = tmp_path/'original.lumen'
    w.project.save(saved)
    w.project_path = saved
    before = saved.read_bytes(), w.project.to_dict()
    app.processEvents()
    for button in (w.sentence_movie_button, w.export_button):
        assert button.isVisible() and w.rect().contains(button.mapTo(w, button.rect().center()))
    w.open_asset_panel('ai'); app.processEvents()
    assert w.quick_movie_button.isVisible() and w.rect().contains(w.quick_movie_button.mapTo(w, w.quick_movie_button.rect().center()))
    QTest.mouseClick(w.quick_movie_button, Qt.MouseButton.LeftButton)
    draft, = opened()
    assert draft.editor is not w.editor and draft.project_path is None
    assert draft.isVisible() and draft.dirty
    assert [c.start for c in draft.project.clips] == [0, 60]
    assert draft.project.duration_frames == 120
    ids = [c.media_id for c in draft.project.clips]
    assert ids == [m.id for m in w.project.media]
    draft.editor.add_caption(1, 20, 'Editable')
    draft.refresh()
    assert len(draft.project.captions) == 1 and (saved.read_bytes(),w.project.to_dict()) == before
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(saved),''))
    assert not draft.save_project()
    assert saved.read_bytes() == before[0]
    new_path = tmp_path/'editable-draft.lumen'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(new_path),''))
    assert draft.save_project() and Project.load(new_path).to_dict() == draft.project.to_dict()
    assert draft.export_button.isEnabled()


def test_sentence_button_changes_length_and_canvas_then_exports(
        window, app, opened, tmp_path, monkeypatch):
    w = window
    set_locale('zh-CN')
    w.show()
    w.editor.project.width, w.editor.project.height = 160, 96
    install_media(w, [video(tmp_path/'a.mp4', 'green'), video(tmp_path/'b.mp4', 'yellow')])
    launch_sentence(w, app, '剪个 2 秒竖屏视频，不要字幕', reject_and_edit=True)
    draft, = opened()
    assert (draft.project.width, draft.project.height) == (90, 160)
    assert draft.project.duration_frames == 60
    assert [c.duration for c in draft.project.clips] == [30,30]
    target = tmp_path/'vertical.mp4'
    engine = RenderEngine()
    try:
        produced = engine.render(draft.project, target)
    finally:
        engine.close()
    info = probe(produced)
    assert (info.width,info.height,info.duration) == (90,160,2)
    assert not w.project.clips


def test_sentence_caption_draft_runs_actual_local_recognition(window, app, opened, tmp_path):
    wave = Path(os.environ.get('CUT_CAT_NATIVE_SPEECH_FIXTURE', ''))
    if not wave.is_file():
        pytest.skip('Needs the isolated local speech fixture and installed Whisper runtime')
    w = window
    w.show()
    install_media(w, [video(tmp_path/'narration.mp4', 'purple', wave)])
    launch_sentence(w, app, '剪个 6 秒横屏视频，加字幕')
    pump_until(app, lambda: not w.jobs, timeout=100)
    assert not w.test_warnings, w.test_warnings
    draft, = opened()
    words = ' '.join(c.text.casefold() for c in draft.project.captions)
    assert all(token in words for token in ('morning', 'subtitle', 'train', 'seven')), words
    assert draft.project.captions[-1].end <= draft.project.clips[-1].end
    assert not w.project.captions




def test_draft_captions_map_trimmed_fractional_sources_on_save_reopen(tmp_path, monkeypatch):
    from fractions import Fraction
    from threading import Event
    from lumen import asr, asr_builtin
    from lumen.model import Clip, Media
    from lumen.ui_quick_movie import add_draft_captions

    fps = Fraction(30000, 1001)
    media = [Media(key, str(tmp_path/(key+'.mp4')), key, 45, 160, 96, True, True)
             for key in ('A','B')]
    draft = Project(media=media, fps_num=30000, fps_den=1001)
    track = draft.video_tracks[0]
    draft.clips = [Clip('first', 'A', track, 0, 300, 12),
                   Clip('second', 'B', track, 12, 600, 12)]
    before = draft.to_dict()
    calls = []
    config = asr.ASRConfig('stub-runtime','stub-model')
    monkeypatch.setattr(asr_builtin, 'packaged_asr_config', lambda cancel: config)
    def recognize(path, supplied, *, source_start, source_end, cancel, progress):
        assert supplied is config
        calls.append((Path(path).stem, source_start*fps, source_end*fps))
        progress(0.7)
        return [asr.TranscriptSegment(source_start + 3/fps,
                    source_start + 6/fps, Path(path).stem, 'en')]
    monkeypatch.setattr(asr, 'transcribe', recognize)
    result = add_draft_captions(draft, Event(), lambda *_: None)
    assert calls == [('A',300,312), ('B',600,612)]
    path = tmp_path/'timed-draft.lumen'
    result.save(path)
    assert [(c.start,c.end,c.text) for c in Project.load(path).captions] == [(3,6,'A'), (15,18,'B')]
    assert draft.to_dict() == before


@pytest.mark.parametrize("sentence", (False, True))
def test_audio_selection_does_not_hide_imported_video(window, app, opened, tmp_path, sentence):
    from lumen.model import Media
    from lumen.i18n import set_locale
    w = window
    set_locale('en')
    first = video(tmp_path/'picked-video-a.mp4', 'green')
    second = video(tmp_path/'picked-video-b.mp4', 'blue')
    from test_movie_music import pulse_file
    path = tmp_path / 'calibration.wav'
    pulse_file(path)
    sound = probe(path)
    install_media(w, [first,second,sound])
    w.show()
    def select(media_id):
        for i in range(w.bin.count()):
            if w.bin.item(i).data(Qt.ItemDataRole.UserRole) == media_id:
                w.bin.setCurrentRow(i)
                assert w.selected_media_ids() == [media_id]
                return
        pytest.fail('Fixture selection unavailable')
    select(second.id)
    assert w._movie_media_ids() == (second.id,)
    select(sound.id)
    assert w._movie_media_ids() == (first.id, second.id)
    if sentence:
        launch_sentence(w, app, 'Make a 2-second video')
    else:
        QTest.mouseClick(w.quick_movie_button, Qt.MouseButton.LeftButton)
    pump_until(app, lambda: (opened() or w.test_warnings) and not w.jobs)
    created, = opened()
    assert [c.media_id for c in created.project.clips] == [first.id, second.id, sound.id]
    a, b, bed = created.project.clips
    assert not a.source_audio_enabled and not b.source_audio_enabled
    assert bed.track == created.project.audio_tracks[0] and bed.end == b.end
    assert b.start in {m.start_frame for m in created.project.timeline_markers}
    assert not w.test_warnings


def test_movie_reports_no_video_for_audio_only(window, app, tmp_path):
    from lumen.model import Media
    set_locale('zh-CN')
    w = window
    install_media(w, [Media('audio',str(tmp_path/'audio.wav'),'Music',2,
                            has_video=False,has_audio=True)])
    w.bin.setCurrentRow(0)
    w.quick_movie_button.click()
    assert len(w.test_warnings) == 1
    assert w.test_warnings[0].endswith('素材库还没有可用于成片的视频。请先导入视频文件。')

def test_draft_tab_stays_in_same_native_window_and_preserves_source_history(window, app, opened, tmp_path, monkeypatch):
    from lumen.ui_project_tabs import project_tab_host
    w=window
    set_locale('en')
    host=project_tab_host(w)
    host.resize(1120,740)
    host.show()
    host.activateWindow()
    install_media(w,[video(tmp_path/'inside-red.mp4','red'),video(tmp_path/'inside-blue.mp4','blue')])
    w.editor.add_clip(w.project.media[0].id,w.project.video_tracks[0],0)
    w.editor.add_caption(1,5,'Unsaved original')
    w.timeline.playhead=11
    w.dirty=True
    w.refresh()
    editor=w.editor
    before=w.project.to_dict()
    app.processEvents()
    assert not host.tabs.tabBar().isVisible()
    top=host.winId()
    QTest.mouseClick(w.quick_movie_button, Qt.MouseButton.LeftButton)
    draft,=opened()
    assert host.winId()==top and not draft.isWindow() and not w.isWindow()
    assert draft.window() is w.window() is host
    assert host.tabs.count()==2 and host.tabs.currentWidget() is draft and draft.isVisible() and not w.isVisible()
    assert host.tabs.tabText(0).startswith('Original project') and host.tabs.tabText(1).startswith('AI draft')
    assert host.tabs.tabBar().isVisible()
    p=host.tabs.tabBar().tabRect(0).center()
    QTest.mouseClick(host.tabs.tabBar(),Qt.MouseButton.LeftButton,pos=p)
    assert host.tabs.currentWidget() is w and w.isVisible() and not draft.isVisible()
    assert w.editor is editor and w.dirty and w.project.to_dict()==before and w.timeline.playhead==11
    # A keyboard command must reach only the visible editor sharing the host.
    host.activateWindow()
    w.timeline.setFocus()
    app.processEvents()
    assert app.activeWindow() is host
    QTest.keyClick(w.timeline,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier)
    assert not w.project.captions and draft.dirty
    QTest.mouseClick(host.tabs.tabBar(),Qt.MouseButton.LeftButton,pos=host.tabs.tabBar().tabRect(1).center())
    assert host.tabs.currentWidget() is draft
    draft.editor.add_caption(1,4,'Only the draft')
    draft.refresh()
    draft.timeline.setFocus()
    app.processEvents()
    QTest.keyClick(draft.timeline,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier)
    assert not draft.project.captions and not w.project.captions and draft.dirty
    from PySide6.QtWidgets import QTabBar
    bar=host.tabs.tabBar()
    sides=(QTabBar.ButtonPosition.LeftSide,QTabBar.ButtonPosition.RightSide)
    assert all(bar.tabButton(0,side) is None for side in sides)
    close=next(button for side in sides if (button:=bar.tabButton(1,side)) is not None)
    monkeypatch.setattr(QMessageBox,'question',lambda *a: QMessageBox.StandardButton.Cancel)
    QTest.mouseClick(close,Qt.MouseButton.LeftButton)
    assert host.tabs.count()==2 and draft.isVisible() and not draft.closing
    monkeypatch.setattr(QMessageBox,'question',lambda *a: QMessageBox.StandardButton.Discard)
    QTest.mouseClick(close,Qt.MouseButton.LeftButton)
    app.processEvents()
    assert host.tabs.count()==1 and w.isVisible() and not host.tabs.tabBar().isVisible()
    assert w.dirty and w.editor is editor and host.winId()==top


def test_window_close_cancel_does_not_discard_other_project_tabs(window,app,opened,monkeypatch):
    from lumen.ui_project_tabs import project_tab_host
    w=window
    host=project_tab_host(w)
    host.show()
    w.dirty=True
    draft=w._open_movie_draft(Project())
    answers=iter([QMessageBox.StandardButton.Discard,QMessageBox.StandardButton.Cancel])
    monkeypatch.setattr(QMessageBox,'question',lambda *a:next(answers))
    host.close()
    assert host.tabs.count()==2 and host.tabs.currentWidget() is draft
    assert draft.dirty and w.dirty and host.isVisible()
    monkeypatch.setattr(QMessageBox,'question',lambda *a:QMessageBox.StandardButton.Discard)
    host.close()
    app.processEvents()
    assert not host.isVisible() and host.tabs.count()==0
