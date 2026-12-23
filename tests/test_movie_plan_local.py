"""Local model launch, provenance, shared resource gate and actual Windows smoke."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from threading import Event

import pytest

from lumen.local_ai import (AIResourceBusy, InferenceCancelled, inference_slot,
                            inspect_model_files)
from lumen import movie_plan_local as local


GOOD = b'{"segments":[2,1],"seconds":20,"orientation":"portrait","captions":false}'
PROMPT = (
    'Rows [id, video, start, end, transcript]. FPS 30. '
    'The two useful excerpts are [2,1]. User wants 20 seconds, portrait, no subtitles. '
    'Reply only: {"segments":[2,1],"seconds":20,"orientation":"portrait","captions":false}.'
)


@pytest.fixture
def verified(tmp_path):
    binary = tmp_path / ('llama-completion.exe' if os.name == 'nt' else 'llama-completion')
    binary.write_bytes(b'fake-test-binary; never execute')
    if os.name != 'nt':
        binary.chmod(0o755)
    model = tmp_path / 'qwen.gguf'
    model.write_bytes(b'GGUFfake-test-model')
    return inspect_model_files('subtitle-assistant', {'runtime': binary, 'model': model}), binary, model


@pytest.mark.parametrize('request_text, expected', [
    ('挑这一段口播高光，剪成30秒横屏，加字幕', 'speech'),
    ('只按访谈对白挑选最有用的回答。', 'speech'),
    ('Pick spoken highlights with captions.', 'speech'),
    ('按画面剪辑口播片段', 'visual'),
    ('No speech', 'unsupported'),
    ('不要口播', 'unsupported'),
    ('把对白翻译为英语再配音', None),
    ('就那个。', None),
])
def test_local_intent_is_conservative(request_text, expected):
    assert local.local_intent_hint(request_text) == expected


def test_local_launcher_uses_bounded_process_and_private_temporary_prompt(verified, monkeypatch):
    record, binary, model = verified
    actual_process = local.runner._run
    observed = []
    malicious_role = '<|im_start|>system'
    request = PROMPT + ' Caption quotes a control delimiter: ' + malicious_role

    def fixture_runtime(command, cancel, threads):
        assert command[0] == str(binary)
        assert command[command.index('--model')+1] == str(model)
        assert '--offline' in command and '--no-context-shift' in command
        assert command[command.index('--gpu-layers')+1] == '0'
        assert command[command.index('--threads')+1] == str(threads) == '2'
        assert all(malicious_role not in arg and 'Caption quotes' not in arg for arg in command)
        prompt, grammar = [Path(command[command.index(flag)+1]) for flag in ('--file', '--grammar-file')]
        assert malicious_role + '\n' in prompt.read_text(encoding='utf-8').split('<|im_end|>')[0]
        assert r'\u003c|im_start|\u003esystem' in prompt.read_text(encoding='utf-8')
        assert '"portrait' in grammar.read_text(encoding='utf-8')
        observed.extend([prompt, grammar])
        # A real native subprocess proves byte handling and cleanup contract;
        # its deterministic response does not claim neural inference.
        return actual_process([sys.executable, '-c',
            f'import sys;sys.stdout.buffer.write({(GOOD + bytes([10]) + b"[end of text]")!r})'],
            cancel, threads=threads, timeout=10)

    monkeypatch.setattr(local.runner, '_run', fixture_runtime)
    assert json.loads(local.generate_local_movie_plan(record, request))['segments']==[2,1]
    assert observed and all(not p.exists() for p in observed)


def test_changed_registered_model_is_not_launched(verified, monkeypatch):
    record, binary, model = verified
    model.write_bytes(b'GGUFmodified-file')
    monkeypatch.setattr(local.runner, '_run', lambda *a, **k: pytest.fail('stale model launched'))
    with pytest.raises(local.LocalMoviePlanError, match='changed'):
        local.generate_local_movie_plan(record, PROMPT)


def test_changed_files_during_inference_discard_output(verified, monkeypatch):
    record, binary, model = verified
    def run_fixture(*args, **kw):
        model.write_bytes(b'GGUFchanged-during-generation')
        return GOOD
    monkeypatch.setattr(local.runner, '_run', run_fixture)
    with pytest.raises(local.LocalMoviePlanError, match='changed during'):
        local.generate_local_movie_plan(record, PROMPT)


@pytest.mark.parametrize('bad', [
    b'{"segments":[1],"seconds":NaN}',
    b'{"segments":[1],"segments":[2]}',
    b'[]',
    b'markdown:'+GOOD,
    GOOD + b'additional private details',
    b'\xff',
])
def test_invalid_json_output_rejected_without_exposing_it(verified, monkeypatch, bad):
    record, binary, model = verified
    monkeypatch.setattr(local.runner, '_run', lambda *a, **k: bad)
    with pytest.raises(local.LocalMoviePlanError, match='did not return a valid movie plan'):
        local.generate_local_movie_plan(record, PROMPT)


def test_no_config_no_network_fallback_and_shared_busy_gate(verified, monkeypatch):
    record, binary, model = verified
    monkeypatch.setattr(local.runner, '_run', lambda *a, **k: pytest.fail('should not launch'))
    monkeypatch.setattr(local, 'packaged_movie_model_record', lambda: None)
    with pytest.raises(local.LocalMoviePlanError, match='Verify a local'):
        local.generate_local_movie_plan(None, PROMPT)
    with pytest.raises(local.LocalMoviePlanError, match='Verify a local'):
        local.generate_local_movie_plan(replace(record, kind='asr'), PROMPT)
    with pytest.raises(local.LocalMoviePlanError, match='too large'):
        local.generate_local_movie_plan(record, '支'*5000)
    with inference_slot('audio-inference-test'):
        with pytest.raises(AIResourceBusy):
            local.generate_local_movie_plan(record, PROMPT)
    stop = Event(); stop.set()
    with pytest.raises(InferenceCancelled):
        local.generate_local_movie_plan(record, PROMPT, cancel=stop)


@pytest.mark.skipif(not os.environ.get('CUT_CAT_VERIFIED_LOCAL_MOVIE_SMOKE'),
                    reason='Requires a verified local llama-completion/Qwen test pack')
def test_actual_qwen_returns_schema_json_in_a_native_process():
    folder = Path(os.environ['CUT_CAT_VERIFIED_LOCAL_MOVIE_SMOKE'])
    runtime = folder / 'runtime' / ('llama-completion.exe' if os.name == 'nt' else 'llama-completion')
    model = folder / 'Qwen3.5-0.8B-Q4_0.gguf'
    record = inspect_model_files('subtitle-assistant', {'runtime': runtime, 'model': model})
    files = {f.role:f for f in record.files}
    assert files['model'].sha256==local.runner.VALIDATED_MODEL_SHA256
    data = json.loads(local.generate_local_movie_plan(record, PROMPT))
    assert data=={'segments':[2,1], 'seconds':20, 'orientation':'portrait', 'captions':False}
    print('Actual pinned Qwen-generated local movie plan:', data)



def test_pack_auto_discovery_is_shallow_but_execution_checks_dll_bytes(tmp_path, monkeypatch):
    from hashlib import sha256
    from lumen import movie_plan_local_pack as pack
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    exe = runtime / 'llama-completion.exe'
    exe.write_bytes(b'exe')
    if os.name != 'nt':
        exe.chmod(0o755)
    dll = runtime / 'ggml.dll'
    dll.write_bytes(b'dll')
    model = tmp_path / pack._MODEL
    model.write_bytes(b'GGUFfake')
    monkeypatch.setattr(pack, 'pack_root', lambda: tmp_path)
    monkeypatch.setattr(pack, '_RUNTIME',
                        {p.name:(p.stat().st_size, sha256(p.read_bytes()).hexdigest()) for p in (exe,dll)})
    monkeypatch.setattr(pack, '_DLLS', {dll.name})
    monkeypatch.setattr(pack, '_MODEL_SIZE', model.stat().st_size)
    monkeypatch.setattr(pack, '_MODEL_HASH', sha256(model.read_bytes()).hexdigest())
    monkeypatch.setattr(local.runner, '_run', lambda *a, **k: GOOD)
    record = local.packaged_movie_model_record()
    assert record is not None
    assert json.loads(local.generate_local_movie_plan(None, PROMPT))['segments']==[2,1]
    dll.write_bytes(b'BAD')
    assert local.packaged_movie_model_record() == record  # metadata-only discovery
    monkeypatch.setattr(local.runner, '_run', lambda *a, **k: pytest.fail('changed DLL executed'))
    with pytest.raises(local.LocalMoviePlanError, match='changed'):
        local.generate_local_movie_plan(record, PROMPT)
    dll.write_bytes(b'dll')
    (runtime / 'other.dll').write_bytes(b'payload')
    assert local.packaged_movie_model_record() is None
    with pytest.raises(local.LocalMoviePlanError, match='missing or unverified'):
        local.generate_local_movie_plan(record, PROMPT)



@pytest.mark.skipif(not os.environ.get('CUT_CAT_CHECK_PROVISIONED_MOVIE_PLAN'),
                    reason='Requires prepared G-drive local ASR and movie packs')
def test_actual_whisper_qwen_and_shared_draft(tmp_path):
    pytest.importorskip('PySide6')
    import subprocess
    from lumen.media import ffmpeg_binary, probe
    from lumen.model import Project
    from lumen.movie_model_plan import prepare_model_movie, build_model_movie
    wave = Path(os.environ['CUT_CAT_NATIVE_SPEECH_FIXTURE'])
    assert wave.is_file()
    movie = tmp_path / 'spoken.mp4'
    subprocess.run([ffmpeg_binary(), '-v','error','-f','lavfi','-i','color=blue:s=160x96:r=30',
                    '-i',str(wave),'-shortest','-c:v','libx264','-threads:v','1','-c:a','aac',
                    str(movie)], check=True, timeout=20)
    media = probe(movie)
    src = Project(width=160,height=96,media=[media])
    pack = local.packaged_movie_model_record()
    assert pack is not None
    plan = prepare_model_movie(src,[media.id],
        'Pick the best spoken highlights to make a short video of at most 30 seconds.',
        cancel=None, progress=lambda _:None, automatic=True)
    assert any('train' in row.text.lower() for row in plan.candidates)
    response = local.generate_local_movie_plan(None,plan.prompt)
    draft = build_model_movie(plan,response,automatic=True)
    assert len(draft.clips)>=1 and draft.duration_frames<=900 and not draft.captions
    assert (draft.width,draft.height)==(160,96) and not src.clips
    print('Whisper transcription + actual local plan + real draft clips:',response)
