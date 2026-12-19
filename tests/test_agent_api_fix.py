"""Agent API selection and failure visibility regressions."""
from lumen.api_settings import validated_session
from lumen.cutcat_agent import CutCatAgent
from lumen.mcp_server import CutCatMCPHandler
from lumen.model import Clip, Editor, Media, Project


def test_configured_api_is_attempted_without_movie_engine_selector(monkeypatch):
    media = Media('m', 'clip.mp4', 'clip.mp4', 4.0, 640, 360, True, True)
    editor = Editor(Project(media=[media], clips=[Clip('c', 'm', 0, 0, 0, 30)]))
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    session = validated_session('Fixture', 'https://gateway.example/v1', 'fixture-model', 'fixture-key')
    calls = []
    def planner(prompt, state, session, **kwargs):
        calls.append((prompt, session.model))
        return []
    monkeypatch.setattr('lumen.cutcat_agent._plan_with_openai_api', planner)
    result = agent.run_prompt('应用青橙电影调色', api_session=session, prefer_api=True)
    assert calls == [('应用青橙电影调色', 'fixture-model')]
    # A provider that returns no tool call still falls back to the deterministic
    # built-in planner, so ordinary commands remain usable.
    assert result.changed is True


def test_api_transport_error_is_visible_and_does_not_mutate_project(monkeypatch):
    editor = Editor(Project())
    agent = CutCatAgent(CutCatMCPHandler(lambda: editor))
    session = validated_session('Fixture', 'https://gateway.example/v1', 'fixture-model', 'fixture-key')
    monkeypatch.setattr('lumen.cutcat_agent._plan_with_openai_api',
                        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError('fixture timeout')))
    result = agent.run_prompt('请分析当前项目', api_session=session, prefer_api=True)
    assert result.backend == 'api-error'
    assert 'API Agent' in result.reply and 'fixture timeout' in result.reply
    assert not result.changed and not editor.can_undo


def test_anthropic_protocol_routes_custom_gateway(monkeypatch):
    from lumen import cutcat_agent
    session = validated_session('Claude gateway', 'https://gateway.example/claude', 'claude-model', 'key', protocol='anthropic')
    seen = []
    monkeypatch.setattr(cutcat_agent, '_plan_with_anthropic_api',
                        lambda prompt, state, session, **kwargs: seen.append(session.base_url) or [])
    monkeypatch.setattr(cutcat_agent, 'Request', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('OpenAI path used')))
    assert cutcat_agent._plan_with_openai_api('x', {}, session) == []
    assert seen == ['https://gateway.example/claude']
