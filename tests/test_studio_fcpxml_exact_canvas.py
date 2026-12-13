"""Interchange uses exact numeric format fields rather than invented presets."""
from fractions import Fraction
import xml.etree.ElementTree as ET

import pytest

from lumen.model import Clip, Media, Project
from lumen.timeline_interchange import _fcpx_time, export_timeline_interchange, format_fcpxml


@pytest.mark.parametrize(('width','height','rate'),[
    (1080,1920,Fraction(30000,1001)), (1080,1080,Fraction(24)), (2560,1080,Fraction(25)),
    (3840,2160,Fraction(60000,1001)), (1080,1920,Fraction(24000,1001))])
def test_project_format_uses_exact_custom_attributes_and_sequence_reference(width,height,rate):
    p=Project(name='中文 <剪輯> & 故事', width=width,height=height,
              fps_num=rate.numerator,fps_den=rate.denominator)
    result=ET.fromstring(format_fcpxml(p))
    fmt=result.find('./resources/format')
    assert 'name' not in fmt.attrib
    assert fmt.attrib=={'id':'r1', 'width':str(width),'height':str(height),
                        'frameDuration':f'{rate.denominator}/{rate.numerator}s'}
    seq=result.find('./library/event/project/sequence')
    assert seq.get('format')=='r1'
    assert result.find('./library/event/project').get('name')==p.name


def test_fcpx_timing_bounds_never_round_or_clamp():
    pos=(1<<63)-1
    assert _fcpx_time(pos,Fraction(1))==f'{pos}/1s'
    assert _fcpx_time(1,Fraction((1<<31)-1,7))=='7/2147483647s'
    with pytest.raises(ValueError,match='cannot be represented'):
        _fcpx_time(1<<63,Fraction(1))
    with pytest.raises(ValueError,match='cannot be represented'):
        _fcpx_time(1,Fraction(1<<31,7))


@pytest.mark.parametrize('field',['project','asset'])
def test_invalid_xml_character_never_publishes(field,tmp_path):
    p=Project()
    if field=='project':
        p.name='Invalid\x00name'
    else:
        p.media=[Media('m',str(tmp_path/'sample.mp4'),'Invalid\x0bname',3,320,180,True,False)]
    path=tmp_path/'check.fcpxml'
    with pytest.raises(ValueError,match='cannot store'):
        export_timeline_interchange(p,path)
    assert not path.exists() and not list(tmp_path.iterdir())


def test_exported_portrait_sequence_survives_source_trim_at_ntsc_rate(tmp_path):
    media = Media('m', str(tmp_path / 'synthetic.mov'), 'Shot', 20, 1920, 1080, True, True)
    p = Project(width=1080, height=1920, fps_num=30000, fps_den=1001,
                media=[media], clips=[Clip('picture', media.id, 0, 3, 12, 60)])
    output = export_timeline_interchange(p, tmp_path / 'edit.fcpxml')
    root = ET.parse(output).getroot()
    seq = root.find('.//sequence')
    fmt = root.find(f"./resources/format[@id='{seq.get('format')}']")
    assert (fmt.get('width'), fmt.get('height'), fmt.get('frameDuration')) == (
        '1080', '1920', '1001/30000s')
    gap, shot = seq.find('spine')
    assert gap.tag == 'gap' and gap.get('duration') == '1001/10000s'
    assert [shot.get(key) for key in ('offset', 'start', 'duration')] == [
        '1001/10000s', '1001/2500s', '1001/500s']
