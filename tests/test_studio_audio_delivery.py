"""Protect audio-only exports at review and at publication."""
import json
import subprocess
from threading import Event

import pytest
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen import audio_export
from lumen.i18n import tr
from lumen.media import ffprobe_binary
from lumen.ui_project_tabs import project_tab_host
from test_studio_export_resolution import project
from test_studio_paused_trim import pump
from test_studio_playback_integration import app, make_editor


def invoke(page):
    action = next(a for a in page.findChildren(QAction)
                  if a.text().startswith("Export mixed audio (WAV / MP3)"))
    action.trigger()


def assert_clean(root):
    assert not list(root.glob(".cutcat-mixdown-*"))


def test_existing_mixdown_is_never_replaced(project, tmp_path):
    out = tmp_path / "previous.wav"
    out.write_bytes(b"existing recording")
    with pytest.raises(FileExistsError, match="already exists"):
        audio_export.export_project_audio(project.project, out)
    assert out.read_bytes() == b"existing recording"
    assert_clean(tmp_path)


@pytest.mark.parametrize("case", ["competing", "cancelled"])
def test_mixdown_does_not_touch_file_created_during_encode(project, tmp_path, monkeypatch, case):
    out = tmp_path / "mix.wav"
    original = audio_export._encode_audio
    cancel = Event()

    def encode(*args, **kwargs):
        result = original(*args, **kwargs)
        out.write_bytes(b"another producer")
        if case == "cancelled":
            cancel.set()
        return result

    monkeypatch.setattr(audio_export, "_encode_audio", encode)
    if case == "cancelled":
        with pytest.raises(RuntimeError, match="cancelled"):
            audio_export.export_project_audio(project.project, out, cancel=cancel)
    else:
        with pytest.raises(FileExistsError, match="already exists"):
            audio_export.export_project_audio(project.project, out, cancel=cancel)
    assert out.read_bytes() == b"another producer"
    assert_clean(tmp_path)


@pytest.mark.parametrize("change", ["edit", "tab-cycle", "cancel"])
def test_mixed_audio_save_picker_rechecks_reviewed_project(project, tmp_path, monkeypatch, change):
    page = project
    out = tmp_path / "not-exported.wav"
    started = []

    def choose(*_, **__):
        if change == "cancel":
            return "", ""
        if change == "edit":
            assert page.edit(lambda: page.editor.add_caption(0, 1, "New cue", "en"))
        if change == "tab-cycle":
            host = project_tab_host(page)
            host.add_draft(type(page)())
            host.tabs.setCurrentWidget(page)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(page, "start_job", lambda *a, **kw: started.append((a, kw)))
    invoke(page)
    assert not started and not out.exists()
    assert (str(tr('The project changed while export was open. Review the timeline and start export again.')) in page.statusBar().currentMessage()) == (change != "cancel")


@pytest.mark.parametrize("suffix,codec", [(".wav", "pcm_s16le"), (".mp3", "mp3")])
def test_real_qt_audio_delivery_keeps_source_and_project(app, project, tmp_path, monkeypatch, suffix, codec):
    out = tmp_path / ("new mix" + suffix)
    before = project.project.to_dict()
    revision = project.revision
    source = tmp_path / "source.mp4"
    source_bytes = source.read_bytes()
    warnings = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: warnings.append(a[2]))
    invoke(project)
    pump(app, lambda: not project.jobs, "Audio-only export did not finish", timeout=20)
    assert not warnings
    streams = json.loads(subprocess.check_output(
        [ffprobe_binary(), "-v", "error", "-show_streams", "-of", "json", str(out)], timeout=15))["streams"]
    assert len(streams) == 1
    assert (streams[0]["codec_name"], streams[0]["sample_rate"], streams[0]["channels"]) == (codec, "48000", 2)
    assert source.read_bytes() == source_bytes
    assert project.project.to_dict() == before and revision == project.revision
    assert_clean(tmp_path)


def test_failed_encoder_leaves_no_partial_output(project, tmp_path, monkeypatch):
    from pathlib import Path

    out = tmp_path / "failed.wav"

    def fail(command, **kwargs):
        Path(command[-1]).write_bytes(b"partial encoder output")
        return subprocess.CompletedProcess(command, 1, b"", b"synthetic failure")

    monkeypatch.setattr(audio_export, "_encode_audio", fail)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        audio_export.export_project_audio(project.project, out)
    assert not out.exists()
    assert_clean(tmp_path)

@pytest.mark.parametrize("case,suffix", [("after", ".wav"), ("after", ".mp3"),
                                        ("before", ".wav"), ("collision", ".wav")])
def test_cancel_audio_at_delivery_boundary(app, project, tmp_path, monkeypatch, case, suffix):
    import os
    from pathlib import Path

    out = tmp_path / ("boundary" + suffix)
    waiting, resume = Event(), Event()
    warnings = []
    original = audio_export.export_project_audio

    def rendezvous():
        waiting.set()
        if not resume.wait(10):
            raise RuntimeError("boundary test timed out")

    def export(*args, **kwargs):
        result = original(*args, **kwargs)
        if case == "after":
            rendezvous()
        return result

    if case == "before":
        real_run = audio_export._encode_audio
        def encode(command, **kwargs):
            result = real_run(command, **kwargs)
            if Path(command[-1]).parent.name.startswith(".cutcat-mixdown-"):
                rendezvous()
            return result
        monkeypatch.setattr(audio_export, "_encode_audio", encode)

    if case == "collision":
        name = "rename" if os.name == "nt" else "link"
        real_publish = getattr(os, name)
        def publish(source, target, *args, **kwargs):
            if Path(target) == out.resolve():
                rendezvous()
            return real_publish(source, target, *args, **kwargs)
        monkeypatch.setattr(os, name, publish)

    monkeypatch.setattr(audio_export, "export_project_audio", export)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(out), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(str(a[2])))
    invoke(project)
    try:
        pump(app, waiting.is_set, "Did not reach audio delivery boundary", timeout=15)
        assert project.jobs
        if case == "after":
            assert out.is_file() and out.stat().st_size > 0
        else:
            assert not out.exists()
        assert project.progress_bar.value() == 20
        if case == "collision":
            out.write_bytes(b"another producer's recording")
        project.cancel_button.click()
        mid_status = project.progress_label.text()
    finally:
        resume.set()
        pump(app, lambda: not project.jobs, "Audio job did not finish", timeout=15)
    assert_clean(tmp_path)
    if case == "before":
        assert not out.exists() and not warnings
        assert project.progress_label.text().startswith("Canceled")
    elif case == "collision":
        assert out.read_bytes() == b"another producer's recording"
        assert len(warnings) == 1 and "already exists" in warnings[0]
        assert mid_status.startswith("Finishing export")
    else:
        assert out.is_file() and not warnings
        assert "Exported mixed audio to" in project.statusBar().currentMessage()
        assert mid_status.startswith("Finishing export")
        assert not project.progress_label.text().startswith("Canceled")


@pytest.mark.parametrize("suffix,codec,action", [
    (".wav", "pcm_s16le", "cancel"), (".mp3", "mp3", "cancel"), (".wav", "pcm_s16le", "timeout"),
])
def test_interrupt_real_audio_encoder_then_retry(app, project, tmp_path, monkeypatch, suffix, codec, action):
    from pathlib import Path

    output = tmp_path / ("audio-live" + suffix)
    source = tmp_path / "source.mp4"
    original_bytes = source.read_bytes()
    unrelated = tmp_path / "keep.wav"
    unrelated.write_bytes(b"leave this file alone")
    from lumen.media import ffmpeg_binary, probe
    from lumen.model import Clip

    soundtrack = tmp_path / "throttled.wav"
    subprocess.run([ffmpeg_binary(), "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=6", str(soundtrack)],
                   check=True, timeout=10)
    medium = probe(soundtrack)
    project.project.media.append(medium)
    project.project.clips.append(Clip("slow", medium.id, project.project.audio_tracks[0], 0, 0, 150))
    project.project.validate()
    project.refresh()
    before, revision = project.project.to_dict(), project.revision
    original_popen = subprocess.Popen
    started = Event()
    running = []
    warnings = []

    def throttle(command, *args, **kwargs):
        if (isinstance(command, list) and "-/filter_complex" in command
                and Path(command[-1]).parent.name.startswith(".cutcat-mixdown-")
                and not started.is_set()):
            first = command.index(str(soundtrack.resolve())) - 1
            assert command[first] == "-i"
            process = original_popen([*command[:first], "-readrate", "0.01",
                                      "-readrate_initial_burst", "0", *command[first:]],
                                     *args, **kwargs)
            running.append((process, Path(command[-1]).parent))
            started.set()
            return process
        return original_popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", throttle)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(output), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(str(a[2])))
    if action == "timeout":
        with pytest.raises(RuntimeError, match="Audio export timed out"):
            audio_export.export_project_audio(project.project, output, timeout=.8)
        assert running and running[0][0].poll() is not None
        assert not output.exists() and not running[0][1].exists()
    else:
        invoke(project)
        try:
            pump(app, started.is_set, "Real audio encoder did not start", timeout=10)
            process, staged = running[0]
            assert process.poll() is None and staged.is_dir()
            assert project.cancel_button.isEnabled()
            project.cancel_button.click()
            pump(app, lambda: not project.jobs, "Cancel waited for the live encoder", timeout=2.5)
            assert process.poll() is not None
            assert not output.exists() and not staged.exists() and not warnings
            assert project.progress_label.text().startswith("Canceled")
        finally:
            for process, _ in running:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=8)
            pump(app, lambda: not project.jobs, "Worker did not settle", timeout=8)
    invoke(project)
    pump(app, lambda: not project.jobs, "Retry did not finish", timeout=15)
    assert not warnings and output.is_file()
    tracks = json.loads(subprocess.check_output(
        [ffprobe_binary(), "-v", "error", "-show_streams", "-of", "json", str(output)], timeout=10))["streams"]
    assert len(tracks) == 1
    assert (tracks[0]["codec_name"], tracks[0]["sample_rate"], tracks[0]["channels"]) == (codec, "48000", 2)
    assert unrelated.read_bytes() == b"leave this file alone" and source.read_bytes() == original_bytes
    assert project.project.to_dict() == before and project.revision == revision
    assert_clean(tmp_path)



@pytest.mark.parametrize('label,entered,expected,codec', [
    ('WAV audio (*.wav)', '剪辑.mix', '剪辑.mix.wav', 'pcm_s16le'),
    ('MP3 audio (*.mp3)', 'music', 'music.mp3', 'mp3'),
    ('MP3 audio (*.mp3)', 'mix.WAV', 'mix.WAV', 'pcm_s16le'),
])
def test_audio_picker_displays_format_and_supplies_extension_without_changing_explicit_audio_suffix(
        app, project, tmp_path, monkeypatch, label, entered, expected, codec):
    out = tmp_path / expected
    warnings = []

    def pick(parent, caption, suggested, formats, *, selectedFilter, options):
        assert suggested == 'mixdown'
        assert formats == 'WAV audio (*.wav);;MP3 audio (*.mp3)'
        assert selectedFilter == 'WAV audio (*.wav)'
        assert options & QFileDialog.Option.DontConfirmOverwrite
        return str(tmp_path / entered), label

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', pick)
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    invoke(project)
    pump(app, lambda: not project.jobs, 'Audio export did not finish', timeout=20)
    assert not warnings and out.is_file()
    info = json.loads(subprocess.check_output(
        [ffprobe_binary(), '-v', 'error', '-show_streams', '-of', 'json', str(out)], timeout=10))
    [stream] = info['streams']
    assert (stream['codec_name'], stream['sample_rate'], stream['channels']) == (codec, '48000', 2)
    assert_clean(tmp_path)


def test_appended_audio_extension_does_not_overwrite_existing_file(app, project, tmp_path, monkeypatch):
    existing = tmp_path / 'mix.wav'
    existing.write_bytes(b'previous export')
    warnings = []
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        lambda *a, **kw: (str(tmp_path / 'mix'), 'WAV audio (*.wav)'))
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    invoke(project)
    pump(app, lambda: not project.jobs, 'Audio export did not finish', timeout=20)
    assert len(warnings) == 1 and 'already exists' in warnings[0]
    assert existing.read_bytes() == b'previous export'
    assert not (tmp_path / 'mix').exists()
    assert_clean(tmp_path)
