"""Tests for CMX 3600 EDL & FCPXML 1.9 multi-track timeline interchange export."""
import pytest
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

from lumen.model import Editor, Media
from lumen.timeline_interchange import (
    export_timeline_interchange,
    format_cmx3600_edl,
    format_fcpxml,
    frames_to_smpte,
)


def test_smpte_timecode_formatting():
    assert frames_to_smpte(0, 30) == '00:00:00:00'
    assert frames_to_smpte(30, 30) == '00:00:01:00'
    assert frames_to_smpte(18015, 30) == '00:10:00:15'


def test_edl_and_fcpxml_unlimited_tracks_and_markers():
    ed = Editor()
    mv = ed.add_media(Media(id='m1', name='anime.mp4', path='E:/漫剪/anime.mp4', duration=10.0,
                            width=1920, height=1080, has_video=True, has_audio=True))
    ma = ed.add_media(Media(id='m2', name='bgm.wav', path='E:/漫剪/bgm.wav', duration=10.0,
                            width=0, height=0, has_video=False, has_audio=True))
    v3 = ed.add_video_track()
    a3 = ed.add_audio_track()
    c1 = ed.add_clip(mv.id, track=0, start=0); ed.update_clip(c1.id, source_in=30, duration=60)
    c3 = ed.add_clip(mv.id, track=v3, start=15); ed.update_clip(c3.id, duration=45)
    ca = ed.add_clip(ma.id, track=a3, start=0); ed.update_clip(ca.id, duration=90)
    ed.add_beat_markers([15, 45, 75], 120.0)

    with pytest.raises(ValueError, match="one video track and one audio track"):
        format_cmx3600_edl(ed.project)

    xml_str = format_fcpxml(ed.project)
    root = ET.fromstring(xml_str)
    assert root.tag == 'fcpxml' and root.attrib['version'] == '1.9'
    clips = root.findall('.//asset-clip')
    markers = root.findall('.//marker')
    assert len(clips) == 3
    assert len(markers) == 3
    lanes = {c.attrib.get('lane', '0') for c in clips}
    assert '0' in lanes and '2' in lanes and '-3' in lanes

    with tempfile.TemporaryDirectory() as td:
        p_xml = export_timeline_interchange(ed.project, Path(td) / 'out.fcpxml')
        assert p_xml.exists()
        with pytest.raises(ValueError, match='one video track and one audio track'):
            export_timeline_interchange(ed.project, Path(td) / 'out.edl')
        assert not (Path(td) / 'out.edl').exists()
