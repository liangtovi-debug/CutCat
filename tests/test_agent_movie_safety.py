"""Movie commands must be scoped to the bin selection and one transaction."""
from copy import deepcopy
from types import SimpleNamespace
from threading import Event

import pytest

from lumen.cutcat_agent import CutCatAgent, PlannedToolCall, AgentTurnResult, plan_with_builtin_agent
from lumen.mcp_server import CutCatMCPHandler
from lumen.model import Caption, Clip, Editor, Project
from test_quick_movie import asset


def setup_editor(root):
    videos = [asset(root, name, 4) for name in 'ABCD']
    audio = [asset(root, name, 6, has_video=False) for name in ('pulse', 'second')]
    return Editor(Project(name='Original', media=videos + audio,
                          clips=[Clip('original', 'D', 0, 0, 0, 87)],
                          captions=[Caption('words', 0, 15, 'Preserve in original')]))


def snapshot(editor):
    return deepcopy((editor.session_id, editor.revision, editor.project.to_dict(),
                     editor._undo, editor._redo))


def invoke(handler, **kwargs):
    return handler.call_tool('assemble_movie_draft', kwargs)


def test_scope_in_live_agent_state_and_exact_prompt(tmp_path):
    ed = setup_editor(tmp_path)
    window = SimpleNamespace(selected_media_ids=lambda: ['B', 'A', 'pulse'])
    handler = CutCatMCPHandler(lambda: ed, window=window)
    original = '  用选中素材做四秒电影感情绪混剪，跟配乐卡点，不要口播。\n  '
    state = handler.call_tool('get_project_state')
    calls = plan_with_builtin_agent(original, state)
    assert [c.name for c in calls] == ['assemble_movie_draft']
    assert calls[0].arguments == dict(media_ids=['B', 'A'], music_ids=['pulse'],
                                      prompt=original, seconds=4, orientation='keep', open_new_tab=True)


def test_default_opens_separate_draft_never_modifies_original(tmp_path):
    ed = setup_editor(tmp_path)
    before = snapshot(ed)
    opened = []
    def show(draft, **kwargs):
        opened.append(draft)
        return SimpleNamespace(project=draft)
    window = SimpleNamespace(selected_media_ids=lambda: ['A', 'B'], _open_movie_draft=show)
    result = invoke(CutCatMCPHandler(lambda: ed, window=window), seconds=2)
    assert snapshot(ed) == before
    assert result['opened_new_tab'] and result['ok']
    draft, = opened
    assert [c.media_id for c in draft.clips] == ['A', 'B']
    assert [m.id for m in draft.media] == ['A', 'B']
    assert draft.duration_frames == 60 and not draft.captions


@pytest.mark.parametrize('new', [{}, {'open_new_tab': True}])
def test_no_tab_host_never_falls_back_to_in_place(tmp_path, new):
    ed = setup_editor(tmp_path)
    before = snapshot(ed)
    with pytest.raises(ValueError):
        invoke(CutCatMCPHandler(lambda: ed), **new)
    assert snapshot(ed) == before


@pytest.mark.parametrize('selection', [[], ['B', 'A']])
def test_single_action_in_place_then_full_undo_redo(tmp_path, selection):
    ed = setup_editor(tmp_path)
    original = deepcopy(ed.project)
    noticed = []
    handler = CutCatMCPHandler(lambda: ed, on_changed=lambda: noticed.append(ed.revision),
                               window=SimpleNamespace(selected_media_ids=lambda: selection))
    result = invoke(handler, seconds=3, open_new_tab=False, orientation='portrait')
    done = deepcopy(ed.project)
    actual = [c.media_id for c in done.clips]
    assert actual == (selection or list('ABCD'))
    assert result['ok'] and not result['opened_new_tab'] and result['duration_frames'] == 90
    assert result['source_audio'] == 'preserved'
    assert done.media == original.media and done.height > done.width and not done.captions
    assert noticed == [1] and ed.revision == 1
    assert handler.call_tool('undo')['ok'] and ed.project == original and not ed.can_undo
    assert handler.call_tool('redo')['ok'] and ed.project == done and not ed.can_redo
    assert noticed == [1, 2, 3]


@pytest.mark.parametrize('args', [
    {'media_ids': []}, {'media_ids': ['A', 'A']}, {'media_ids': ['A', 'missing']},
    {'media_ids': ['pulse']}, {'media_ids': ['C', 'D']}, {'music_ids': ['B']},
    {'music_ids': ['pulse', 'second']}, {'music_ids': ['missing']}, {'seconds': True},
    {'seconds': '30'}, {'orientation': 'square'}, {'open_new_tab': 0}, {'unknown': 3},
    {'prompt': '剪成3秒，添加特效，字幕和风格调色'}, {'prompt': '剪成4秒', 'seconds': 5},
    {'prompt': '剪成情绪混剪，按人物表情选片'}, {'prompt': '剪成0秒'}, {'prompt': ' '},
    {'prompt': '剪成30秒'}, {'seconds': 30}, {'prompt': '剪成3秒加字幕'}, {'prompt': '剪成3秒和5秒'}, {'prompt': '剪成1.5秒'},
])
def test_bad_or_unsupported_requests_do_not_edit(tmp_path, args):
    ed = setup_editor(tmp_path)
    state = snapshot(ed)
    handler = CutCatMCPHandler(lambda: ed, window=SimpleNamespace(selected_media_ids=lambda: ['A', 'B']))
    with pytest.raises(ValueError):
        invoke(handler, **{'open_new_tab': False, **args})
    assert snapshot(ed) == state


def test_locked_or_failed_notification_restores_redo_too(tmp_path):
    ed = setup_editor(tmp_path)
    ed.set_track_edit_lock(0, True)
    before = snapshot(ed)
    with pytest.raises(ValueError):
        invoke(CutCatMCPHandler(lambda: ed), open_new_tab=False, orientation='portrait')
    assert snapshot(ed) == before
    assert ed.undo() and ed.can_redo
    before = snapshot(ed)
    def fail():
        raise OSError('save failed')
    with pytest.raises(OSError, match='save failed'):
        invoke(CutCatMCPHandler(lambda: ed, on_changed=fail), open_new_tab=False, orientation='portrait')
    assert snapshot(ed) == before


@pytest.mark.parametrize('backend', ['api:fake', 'cutcat-builtin-agent'])
def test_draft_cannot_be_batched_with_edits_to_original(tmp_path, backend):
    ed = setup_editor(tmp_path)
    before = snapshot(ed)
    plan = AgentTurnResult('剪成3秒', backend, '', [
        PlannedToolCall('set_canvas_size', {'width': 1080, 'height': 1920}),
        PlannedToolCall('assemble_movie_draft', {'open_new_tab': False})])
    result = CutCatAgent(CutCatMCPHandler(lambda: ed)).execute_turn(plan)
    assert not result.changed and not any(row['ok'] for row in result.results)
    assert snapshot(ed) == before


def test_cancelled_turn_and_stale_bin_are_rejected(tmp_path):
    ed = setup_editor(tmp_path)
    before = snapshot(ed)
    ids = ['B', 'A']
    handler = CutCatMCPHandler(lambda: ed, window=SimpleNamespace(selected_media_ids=lambda: list(ids)))
    agent = CutCatAgent(handler)
    cancel = Event()
    cancel.set()
    result = agent.run_prompt('剪成3秒', open_new_tab=False, cancel=cancel)
    assert not result.changed and snapshot(ed) == before
    plan = agent.prepare_turn('剪成3秒', handler.call_tool('get_project_state'), open_new_tab=False)
    ids.clear()
    result = agent.execute_turn(plan)
    assert not result.changed and snapshot(ed) == before


def test_provider_cannot_authorize_replacement(tmp_path):
    ed = setup_editor(tmp_path)
    before = snapshot(ed)
    plan = AgentTurnResult('剪成3秒', 'api:fake', '', [
        PlannedToolCall('assemble_movie_draft', {'open_new_tab': False})])
    answer = CutCatAgent(CutCatMCPHandler(lambda: ed)).execute_turn(plan)
    assert not answer.changed and snapshot(ed) == before


@pytest.mark.parametrize(('text', 'duration'), [('加柔光', 0), ('加柔光3秒', 3), ('加柔光四秒', 4)])
def test_non_movie_fx_still_works(text, duration):
    calls = plan_with_builtin_agent(text, {'media_count': 3})
    assert [call.name for call in calls] == ['add_fx_track_clip']
    assert calls[0].arguments['duration_seconds'] == duration


def test_mood_short_is_never_a_canvas_command(tmp_path):
    from lumen.movie_assembly import check_music_policy, check_visual_result
    ed = setup_editor(tmp_path)
    handler = CutCatMCPHandler(lambda: ed, window=SimpleNamespace(selected_media_ids=lambda: ['A', 'B']))
    state = snapshot(ed)
    prompt = '用选中素材做一支15秒竖屏情绪短片'
    plan, = plan_with_builtin_agent(prompt, handler.call_tool('get_project_state'))
    assert plan.name == 'assemble_movie_draft'
    assert plan.arguments['media_ids'] == ['A', 'B']
    assert not CutCatAgent(handler).run_prompt(prompt, open_new_tab=False).changed
    assert state == snapshot(ed)
    for request, music in [('去掉视频原声', None), ('保留原声', ['pulse']), ('不加音乐', ['pulse'])]:
        with pytest.raises(ValueError):
            check_music_policy(request, music)
    with pytest.raises(ValueError):
        check_visual_result('保留原画幅', Project(width=1080, height=1920), source=ed.project)
    with pytest.raises(ValueError):
        check_visual_result('剪成5秒', ed.project, source=ed.project, short_plan=100)


@pytest.mark.parametrize('change', ['session', 'revision'])
def test_old_plan_cannot_arrive_in_a_new_project_or_edit(tmp_path, change):
    ed = setup_editor(tmp_path)
    handler = CutCatMCPHandler(lambda: ed, window=SimpleNamespace(selected_media_ids=lambda: ['A', 'B']))
    agent = CutCatAgent(handler)
    plan = agent.prepare_turn('剪成3秒', handler.call_tool('get_project_state'), open_new_tab=False)
    if change == 'session':
        ed = Editor(deepcopy(ed.project))
    else:
        ed.set_canvas_size(720, 1280)
    before = snapshot(ed)
    result = agent.execute_turn(plan)
    assert not result.changed and snapshot(ed) == before


@pytest.mark.parametrize('text', ['剪成3秒，不要撤销', '剪成3秒并重做调色', '剪成3秒，去掉视频原声'])
def test_unsupported_compound_commands_never_modify_active_canvas(tmp_path, text):
    ed = setup_editor(tmp_path)
    ed.set_canvas_size(720, 1280)
    before = snapshot(ed)
    result = CutCatAgent(CutCatMCPHandler(lambda: ed)).run_prompt(text, open_new_tab=False)
    assert not result.changed and snapshot(ed) == before and not any(x['ok'] for x in result.results)
