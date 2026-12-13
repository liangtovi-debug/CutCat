"""FCPXML topology and effective offsets: structural checks, not importer tests."""
from fractions import Fraction
import xml.etree.ElementTree as ET

import pytest

from lumen.model import Clip, Media, Project
from lumen.timeline_interchange import format_fcpxml
from lumen.timing import ClipTimeMap
from lumen.timeline_markers import TimelineMarker


def scene(tmp_path):
    paths=[tmp_path/name for name in ('primary.mov','connected.mov','audio.mov')]
    source=Media('primary',str(paths[0]),'Primary',20,640,360,True,True)
    picture=Media('connected',str(paths[1]),'Connected picture',20,640,360,True,True)
    audio=Media('audio',str(paths[2]),'Sound',20,640,360,True,True)
    p=Project(fps_num=30000,fps_den=1001,media=[source,picture,audio],clips=[
        Clip('primary-at-10','primary',0,10,30,20,muted=True),
        Clip('secondary-at-15','connected',1,15,50,8),
        Clip('audio-as-audio','audio',2,16,9,10),
        Clip('secondary-in-gap','connected',1,35,0,15),
        Clip('primary-at-40','primary',0,40,100,13)],
        timeline_markers=[
            TimelineMarker('lead','Gap lead','note <literal>','blue',5,None),
            TimelineMarker('inside','Inside','note','blue',18,None),
            TimelineMarker('boundary','Boundary','','green',30,None)])
    return p


def as_frame(raw):
    return Fraction(raw.removesuffix('s')) * Fraction(30000,1001)


def test_primary_segments_and_anchored_items_keep_exact_project_times(tmp_path):
    p=scene(tmp_path)
    root=ET.fromstring(format_fcpxml(p))
    spine=root.find('./library/event/project/sequence/spine')
    assert [i.tag for i in spine]==['gap','asset-clip','gap','asset-clip']
    assert [as_frame(i.get('offset')) for i in spine]==[0,10,30,40]
    assert [as_frame(i.get('duration')) for i in spine]==[10,20,10,13]
    first=spine[1]
    assert as_frame(first.get('start'))==30
    assert first.attrib['srcEnable']=='video' and first.get('enabled') is None
    assert [i.tag for i in first]==['asset-clip','asset-clip','marker']
    attached_audio=first[1]
    assert attached_audio.get('lane')=='-1' and attached_audio.get('srcEnable')=='audio'
    for owner, child, target in [(first,first[0],15),(first,attached_audio,16),(spine[2],spine[2][0],35)]:
        rel=as_frame(child.get('offset'))-as_frame(owner.get('start'))
        assert as_frame(owner.get('offset'))+rel==target
    for owner, frame in zip(spine,(5,18,30)):
        marker,=owner.findall('marker')
        assert as_frame(owner.get('offset'))+as_frame(marker.get('start'))-as_frame(owner.get('start'))==frame
        assert as_frame(marker.get('duration'))==1
    assert spine[0].find('marker').get('note')=='note <literal>' and spine.findall('marker')==[]


@pytest.mark.parametrize('kind',['range','outside','retime'])
def test_unrepresentable_records_decline_instead_of_mislabeling(tmp_path,kind):
    p=scene(tmp_path)
    if kind=='range':
        p.timeline_markers.append(TimelineMarker('range','Interval','','blue',3,8))
    elif kind=='outside':
        p.timeline_markers.append(TimelineMarker('outside','Outside','','blue',80,None))
    else:
        p.clips[0].time_map = ClipTimeMap(Fraction(30), Fraction(70), Fraction(2))
    with pytest.raises(ValueError,match='point markers' if kind!='retime' else 'normal speed'):
        format_fcpxml(p)


def test_audio_only_story_uses_real_gap_and_keeps_last_frame_marker(tmp_path):
    m = Media('sound', str(tmp_path / 'sound.wav'), 'Sound', 20, 0, 0, False, True)
    p = Project(media=[m], clips=[Clip('sound', m.id, 2, 5, 0, 8)],
                timeline_markers=[TimelineMarker('last', 'Last', '', 'blue', 12, None)])
    spine = ET.fromstring(format_fcpxml(p)).find('.//spine')
    gap, = spine
    assert gap.tag == 'gap' and gap.get('duration') == '13/30s'
    assert gap.find('asset-clip').get('lane') == '-1'
    assert gap.find('asset-clip').get('offset') == '1/6s'
    assert gap.find('marker').get('start') == '2/5s'


def test_bad_marker_never_leaves_output_or_staging(tmp_path):
    from lumen.timeline_interchange import export_timeline_interchange

    p = scene(tmp_path)
    p.timeline_markers.append(TimelineMarker('bad', 'Name', 'bad\x00comment', 'blue', 52, None))
    with pytest.raises(ValueError, match='FCPXML cannot store'):
        export_timeline_interchange(p, tmp_path / 'export.fcpxml')
    assert not list(tmp_path.iterdir())
