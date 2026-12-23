import json
from types import SimpleNamespace
import pytest
from lumen.mcp_server import CutCatMCPHandler
from lumen.movie_plan_api import MoviePlanApiError
from lumen.cutcat_agent import _extract_agent_reply
from lumen.model import Project,Editor,Clip,Media,ClipEffect
from lumen.clip_motion import evaluate_clip_motion


def fixture():
    ed=Editor(Project(media=[Media('m','source.mov','Name',4,160,90)],clips=[Clip('v','m',0,0,0,80)]))
    drafts=[]
    handler=CutCatMCPHandler(lambda:ed,window=SimpleNamespace(_open_movie_draft=lambda p,**kwargs:drafts.append(p)))
    return ed,handler,drafts


def test_editable_storyboard_is_independent_and_has_source_timing():
    ed,handler,drafts=fixture()
    orig=ed.project.to_dict()
    result=handler.call_tool('create_storyboard_draft',dict(clip_id='v',brand=dict(text='#FF00FF'),
                  shots=[dict(first=32,end=50,title='Intro'),dict(first=0,end=10,title='End',easing='linear')]))
    assert result==dict(ok=True,opened_new_tab=True,shots=2,frames=28)
    assert ed.project.to_dict()==orig and not ed.can_undo
    assert [c.source_in for c in drafts[0].clips]==[32,0]
    assert [cue.text for cue in drafts[0].captions]==['Intro','End']
    assert drafts[0].caption_style.color=='#FF00FF'
    drafts[0].validate()


def test_clip_layer_and_effect_mix_are_independent_and_undoable():
    ed,h,_=fixture()
    h.call_tool('add_caption',dict(text='Caption',duration_seconds=1))
    h.call_tool('add_caption',dict(text='Title',layer=1,duration_seconds=1))
    assert [c.layer for c in ed.project.captions]==[0,1]
    fx=ed.add_effect_clip([ClipEffect('fx','negative',1)],start=0,duration=30)
    before=ed.project.to_dict()
    h.call_tool('set_effect_mix',dict(effect_clip_id=fx.id,keys=[dict(frame=0,opacity=0),dict(frame=24,opacity=1)]))
    assert evaluate_clip_motion(fx.mix_keys,12)[3]==.5
    args=dict(clip_id='v',keys=[dict(frame=0,x=0,y=0,scale=1,opacity=1,interpolation='bezier(0.1,0.2,0.9,1)'),
                               dict(frame=24,x=10,y=0,scale=1.5,opacity=.5)])
    h.call_tool('set_layer_motion',args)
    assert 0<evaluate_clip_motion(ed._clip('v').motion_keyframes,12)[0]<10
    assert ed.undo() and ed.undo() and ed.project.to_dict()==before


@pytest.mark.parametrize('invalid',[[],[{'frame':23,'opacity':1,'other':'!'}],
                                     [{'frame':0,'opacity':2}], [{'frame':False,'opacity':.7}]])
def test_model_nested_calls_are_checked_before_dispatch(invalid):
    payload=json.dumps({'choices':[{'message':{'tool_calls':[
        {'function':{'name':'set_canvas_size','arguments':'{"width":500,"height":400}'}},
        {'function':{'name':'set_effect_mix','arguments':json.dumps({'effect_clip_id':'ec','keys':invalid})}}]}}]})
    with pytest.raises(MoviePlanApiError):
        _extract_agent_reply(payload,SimpleNamespace(key='',protocol='openai'))




def test_provider_batch_rejects_semantically_invalid_later_steps_without_changes():
    from lumen.cutcat_agent import CutCatAgent, AgentTurnResult, PlannedToolCall
    ed, handler, drafts = fixture()
    before = ed.project.to_dict()
    notifications = []
    handler._on_changed = lambda: notifications.append(True)
    first = PlannedToolCall('add_caption', dict(text='hello', duration_seconds=1))
    invalid = PlannedToolCall('set_layer_motion', dict(
        clip_id='v', keys=[dict(frame=80, x=0, y=0, opacity=1, scale=1)]))
    agent = CutCatAgent(handler)
    for last in [invalid, PlannedToolCall('create_storyboard_draft', dict(
            clip_id='v', shots=[dict(first=0, end=10, title='draft')]))]:
        result = agent.execute_turn(AgentTurnResult('edits', 'api:test', '', [first, last]))
        assert not result.changed and all(not r['ok'] for r in result.results)
        assert not ed.can_undo and ed.project.to_dict() == before and not drafts and not notifications
    valid = PlannedToolCall('set_layer_motion', dict(
        clip_id='v', keys=[dict(frame=79, x=12, y=0, opacity=1, scale=1)]))
    result = agent.execute_turn(AgentTurnResult('edits', 'api:test', '', [first, valid]))
    assert result.changed and len(notifications) == 2
    assert len(ed.project.captions) == 1 and ed.project.clips[0].motion_keyframes[0].x == 12
    assert ed.undo() and ed.undo() and ed.project.to_dict() == before
