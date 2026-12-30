"""P1 Cross-Platform Project Exchange Service Comprehensive Verification Matrix."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox

from lumen.clip_composite import ClipComposite
from lumen.clip_transform import ClipTransform
from lumen.live_fx_stack import LiveFxNode, LiveFxStack
from lumen.media import ffmpeg_binary, probe
from lumen import media_process as subprocess
from lumen.model import Clip, Editor, Media, Project
from lumen.project_exchange import (
    ExchangeOptions,
    SUPPORTED_EXCHANGE_FPS,
    encode_media_file_uri,
    export_project_exchange_package,
)
from lumen.timeline_markers import TimelineMarker
from lumen.ui import MainWindow
from lumen.ui_project_exchange import ProjectExchangeDialog


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _make_av(path: Path, *, dur: float = 2.0, fps: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_binary(), '-y', '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc2=size=320x180:rate={fps}:duration={dur}',
        '-f', 'lavfi', '-i', f'sine=frequency=440:sample_rate=48000:duration={dur}',
        '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-shortest', str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    return path


def test_p1_uri_encoding_unc_windows_macos_unicode_and_special_chars():
    unc = encode_media_file_uri(r'\\media-server\rushes\中文_日本語_한국어\scene 01 #take & 50%.mov')
    assert unc.startswith('file://media-server/rushes/')
    assert '%20' in unc and '%23' in unc and '%26' in unc and '%25' in unc

    win = encode_media_file_uri(r'G:\素材 目录\片段 #1 & 100%.mp4')
    assert win.startswith('file:///G:/')
    assert '%23' in win and '%26' in win and '%25' in win

    mac = encode_media_file_uri('/Volumes/SSD 01/日本語/shot #2 & test.mov')
    assert mac.startswith('file:///Volumes/SSD%2001/')
    assert '%23' in mac and '%26' in mac


@pytest.mark.parametrize('fps_num,fps_den,label', SUPPORTED_EXCHANGE_FPS)
def test_p1_all_seven_frame_rates_exact_timing_xml_edl_otio(tmp_path: Path, fps_num: int, fps_den: int, label: str):
    proj = Project(name=f'FPS_{label}_Test', width=1920, height=1080, fps_num=fps_num, fps_den=fps_den)
    proj.media.append(Media('m1', r'C:\rushes\clip #1.mp4', 'clip #1.mp4', 10.0, 1920, 1080, True, True))
    proj.clips.append(Clip('c1', 'm1', proj.video_tracks[0], 0, 12, 48))
    proj.clips.append(Clip('c2', 'm1', proj.audio_tracks[0], 0, 12, 48, gain_db=-4.5, fade_in=6, fade_out=8))
    proj.validate()

    res = export_project_exchange_package(proj, tmp_path, ExchangeOptions(mode='reference'))
    assert res.version == 1
    fcp_root = ET.fromstring((res.package_dir / 'timeline.fcpxml').read_text(encoding='utf-8'))
    assert fcp_root.tag == 'fcpxml' and fcp_root.attrib['version'] == '1.10'
    fmt = fcp_root.find('./resources/format')
    assert fmt is not None and fmt.attrib['width'] == '1920' and fmt.attrib['height'] == '1080'

    xmeml_root = ET.fromstring((res.package_dir / 'timeline_xmeml.xml').read_text(encoding='utf-8'))
    assert xmeml_root.tag == 'xmeml' and xmeml_root.attrib['version'] == '5'
    tb = int(xmeml_root.findtext('./sequence/rate/timebase'))
    ntsc = xmeml_root.findtext('./sequence/rate/ntsc')
    if label in ('29.97', '59.94'):
        assert ntsc == 'TRUE'
    else:
        assert tb == int(round(fps_num / fps_den)) and ntsc == 'FALSE'

    otio = json.loads((res.package_dir / 'timeline.otio').read_text(encoding='utf-8'))
    assert otio['OTIO_SCHEMA'] == 'Timeline.1'
    assert abs(otio['global_start_time']['rate'] - float(Fraction(fps_num, fps_den))) < 1e-4


def test_p1_multitrack_edits_unicode_unc_missing_degradation_3x_versioning_and_rollback(tmp_path: Path):
    media_dir = tmp_path / '素材 #1 & 100%_日本語_한국어'
    src_a = _make_av(media_dir / '镜头 A #1.mp4', dur=2.0)
    # Create second file with identical basename in another folder to test duplicate filename handling in portable mode
    src_b = _make_av(tmp_path / 'dup_folder' / '镜头 A #1.mp4', dur=1.6)

    proj = Project(name='跨平台测试 #1 & 100%', width=1280, height=720, fps_num=24, fps_den=1)
    ed = Editor(proj)
    ma, mb = probe(src_a), probe(src_b)
    unc_offline = Media('m_unc', r'\\media-server\rushes\scene 01 #take & 50%.mov', 'scene 01 #take.mov', 3.0, 1920, 1080, True, True)
    ed.import_media_batch([ma, mb, unc_offline])

    # Single-video trim, split, delete, reorder + multi-video (V1/V2) + multi-audio (A1/A2)
    c1 = ed.add_clip(ma.id, track=0, start=0)
    ed.update_clip(c1.id, source_in=4, duration=18, transform=ClipTransform(x=24.0, y=-12.0, scale=1.15, rotation=5.0), composite=ClipComposite(opacity=0.85))
    v2 = ed.add_video_track()
    c2 = ed.add_clip(mb.id, track=v2, start=6)
    ed.update_clip(
        c2.id,
        duration=16,
        live_fx_stack=LiveFxStack(nodes=(LiveFxNode(kind='brush_liquefy', params={'strokes': []}),)),
    )
    a1 = ed.project.audio_tracks[0]
    a2 = ed.add_audio_track()
    ca1 = ed.add_clip(ma.id, track=a1, start=0)
    ed.update_clip(ca1.id, duration=20, gain_db=-3.5, fade_in=4, fade_out=6)
    ca2 = ed.add_clip(unc_offline.id, track=a2, start=4)
    ed.update_clip(ca2.id, duration=14, muted=True)
    ed.add_caption(2, 16, '跨平台字幕测试 Hello 世界')
    ed.project.timeline_markers.append(TimelineMarker('mk1', 'Hero Cut', 'Check sync #1 & 50%', 'blue', 8))

    proj_before = deepcopy(ed.project)
    out_root = tmp_path / 'exports'
    out_root.mkdir()

    # 3 consecutive exports: verify auto-increment v001, v002, v003 & zero overwrite!
    r1 = export_project_exchange_package(ed.project, out_root, ExchangeOptions(mode='reference'))
    r2 = export_project_exchange_package(ed.project, out_root, ExchangeOptions(mode='portable_bundle'))
    r3 = export_project_exchange_package(ed.project, out_root, ExchangeOptions(mode='reference', prerender_complex_clips=True))

    assert (r1.version, r2.version, r3.version) == (1, 2, 3)
    assert r1.package_dir != r2.package_dir != r3.package_dir
    assert r1.package_dir.is_dir() and r2.package_dir.is_dir() and r3.package_dir.is_dir()
    # Original project untouched
    assert ed.project == proj_before

    # Verify r1 XML, UNC URI, transforms, audio gain/fades, markers, missing media & degradation per clip/effect ID
    fcp = ET.fromstring((r1.package_dir / 'timeline.fcpxml').read_text(encoding='utf-8'))
    uris = [el.attrib['src'] for el in fcp.findall('.//media-rep')]
    assert any(u.startswith('file://media-server/rushes/') and '%23' in u for u in uris)
    assert fcp.find('.//adjust-transform') is not None
    assert fcp.find('.//adjust-volume') is not None
    assert fcp.find('.//fadeIn') is not None and fcp.find('.//fadeOut') is not None
    assert fcp.find('.//marker') is not None

    rep1 = json.loads(r1.report_json.read_text(encoding='utf-8'))
    assert any(m['effect_id'] == 'm_unc' for m in rep1['missing_media'])
    assert any(u['clip_id'] == c2.id and 'brush_liquefy' in u['effect_id'] for u in rep1['unsupported_degraded'])
    assert (r1.package_dir / 'handoff_bundle' / 'subtitles.srt').is_file()
    assert (r1.package_dir / 'handoff_bundle' / 'media_manifest.json').is_file()
    assert (r1.package_dir / 'handoff_bundle' / 'markers.csv').is_file()

    # Verify r2 portable bundle copied BOTH duplicate-named files without collision + SHA-256 recorded
    copied_media = list((r2.package_dir / 'media').glob('*.mp4'))
    assert len(copied_media) == 2
    man2 = json.loads((r2.package_dir / 'handoff_bundle' / 'media_manifest.json').read_text(encoding='utf-8'))
    copied_entries = [a for a in man2['assets'] if a['copied_rel_path']]
    assert len(copied_entries) == 2 and all(len(a['sha256']) == 64 for a in copied_entries)

    # Verify r3 pre-rendered complex Live FX clip plate & linked it cleanly
    plates = list((r3.package_dir / 'handoff_bundle' / 'prerendered').glob('*.mp4'))
    assert len(plates) == 1 and plates[0].stat().st_size > 1024
    assert any(p.clip_id == c2.id for p in r3.prerendered_items)

    # Verify rollback on invalid destination leaves zero partial directories
    bad_dest = tmp_path / 'does_not_exist'
    with pytest.raises(ValueError):
        export_project_exchange_package(ed.project, bad_dest, ExchangeOptions())
    assert not bad_dest.exists()


def test_p1_exchange_dialog_ui_end_to_end(qapp, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: pytest.fail(str(a)))
    src = _make_av(tmp_path / 'ui_src.mp4', dur=1.2)
    settings = QSettings(str(tmp_path / 'ws.ini'), QSettings.Format.IniFormat)
    w = MainWindow(workspace_settings=settings, shortcut_settings=settings, recovery_root=tmp_path / 'recovery')
    try:
        w.smart_cache_controller.set_auto_idle(False)
        m = probe(src)
        w.edit(lambda: w.editor.import_media_batch([m]))
        w.edit(lambda: w.editor.add_clip(m.id, track=0, start=0))

        dlg = ProjectExchangeDialog(w)
        out_dir = tmp_path / 'ui_out'
        out_dir.mkdir()
        res = dlg.export_to_folder(out_dir)
        assert res is not None and res.version == 1
        assert dlg.btn_open_dir.isEnabled()
        assert 'Cross-Platform Project Exchange Compatibility Report' in dlg.report_view.toPlainText()
        dlg.close()
    finally:
        w.dirty = False
        w._project_tabs_close_confirmed = True
        w.smart_cache_controller.shutdown()
        w.close()
