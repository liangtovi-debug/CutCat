"""Synthetic RGB cards, hand-authored measurements and offline request inspection."""
from fractions import Fraction
from io import BytesIO
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from lumen import movie_local_vision as local
from lumen.movie_model_plan import Candidate
from lumen.movie_tools import MovieToolSpec, movie_tool_spec
from lumen.movie_visual_plan import MUSIC_SYNC


def _card(color, size=(96, 54), **kwargs):
    output = BytesIO()
    Image.new('RGB', size, color).save(output, 'JPEG', **kwargs)
    return output.getvalue()


def _data():
    return dict(fps=[30000, 1001], candidates=[[1, 1, 2, 60], [2, 2, 14, 60]],
                sample_frames=[5, 45, 14, 53], images_per_candidate=2,
                music_sync=MUSIC_SYNC, music_shot_limits=[[1, 2]])


def test_enhanced_context_requires_explicit_local_choice_and_numeric_evidence():
    prompt = 'caption\n' + json.dumps(dict(_data(), rhythm_evidence={'text': 'PRIVATE'}))
    assert 'rhythm_evidence' not in movie_tool_spec(prompt, 'visual').context
    assert 'rhythm_evidence' not in movie_tool_spec(prompt, 'speech').context
    with pytest.raises(ValueError):
        movie_tool_spec(prompt, 'visual', local_rhythm=True)
    with pytest.raises(ValueError):
        movie_tool_spec(prompt, 'speech', local_rhythm=True)


def _pulse(**kw):
    values = dict(events=((0, .25, 120.), (15, .75, None), (34, 1., 89.3)),
                  sections=((0, 23, 'build', .05, .25), (23, 119, 'high', .95, .75)),
                  warnings=4)
    values.update(kw)
    return SimpleNamespace(evidence=values, available=119, path='PRIVATE')


def _evidence(info, images, pulse=None):
    from lumen.movie_rhythm_evidence import evidence
    candidates = tuple(Candidate(n, source - 1, first, last, 'PRIVATE')
                       for n, source, first, last in info['candidates'])
    return evidence(pulse or _pulse(), Fraction(*info['fps']), images, tuple(info['sample_frames']),
                    candidates, info['images_per_candidate'])


def _context():
    info = _data()
    images = (_card('black'), _card('white'), _card('blue'), _card('blue'))
    info['rhythm_evidence'] = _evidence(info, images)
    return info, images


def _key(data, prefix):
    found, = (k for k in data if k.startswith(prefix))
    return found


def _tool(info):
    prompt = 'PRIVATE\n' + json.dumps(dict(info, request='PRIVATE'))
    return movie_tool_spec(prompt, 'visual', local_rhythm=True)


def _plan(info, images):
    tool = MovieToolSpec('visual', json.dumps(dict(info, candidate_fields=[
        'id', 'source', 'start_frame', 'end_frame_exclusive'])))
    config = local.validated_local_vision('http://127.0.0.1:8081/v1', 'fixture')
    return local._requests(config, '  剪辑测试 ABC  ', images, tool)


def test_numeric_context_before_contact_and_exact_image_correspondence():
    info, images = _context()
    notes = info['rhythm_evidence']
    assert notes[_key(notes, 'measured_')] == [[0, 250, 1200], [15, 750, 0], [34, 1000, 893]]
    assert notes[_key(notes, 'energy_')] == [[0, 23, 1, 50, 250], [23, 119, 3, 950, 750]]
    assert notes[_key(notes, 'picture_')] == [[1, 5, 45, 1000], [2, 14, 53, 0]]
    assert notes['analysis_warnings'] == 4
    modified = _tool(info)
    assert 'PRIVATE' not in modified.context and len(modified.context.encode()) < 16384
    original = movie_tool_spec(json.dumps(info), 'visual')
    assert json.loads(original.context).keys() == json.loads(modified.context).keys() - {'rhythm_evidence'}
    assert [(n, s) for n, _, s in modified.definitions] == [(n, s) for n, _, s in original.definitions]
    assert '不能据此断定情绪' in modified.definitions[0][1]
    assert '不能据此断定情绪' not in original.definitions[0][1]
    probe, _, plan, reviewed = _plan(info, images)
    assert reviewed == {1: [5, 45], 2: [14, 53]}
    assert b'rhythm_evidence' not in probe.body and b'PRIVATE' not in plan.body
    system, user = json.loads(plan.body)['messages']
    assert json.loads(system['content']) == json.loads(modified.context)
    assert user['content'][0]['text'] == '  剪辑测试 ABC  '
    assert len(user['content']) == 5


@pytest.mark.parametrize('case', ['single', 'same-frame', 'unequal-size'])
def test_only_real_distinct_pairs_have_a_difference(case):
    info, images = _context()
    if case == 'single':
        info.update(images_per_candidate=1, sample_frames=[5, 14])
        images = images[::2]
    elif case == 'same-frame':
        info.update(sample_frames=[5, 5, 14, 14])
        images = (images[0], images[0], images[2], images[2])
    else:
        images = (images[0], _card('white', (32, 32)), images[2], _card('blue', (8, 4)))
    info['rhythm_evidence'] = notes = _evidence(info, images)
    assert notes[_key(notes, 'picture_')] == []
    _plan(info, images)


def test_sampling_is_bounded_monotonic_and_preserves_first_and_last():
    info, images = _context()
    pulse = _pulse(events=tuple((i, i/118, 120) for i in range(119)),
                   sections=tuple((i, i+1, 'steady', 1, .5) for i in range(119)))
    info['rhythm_evidence'] = notes = _evidence(info, images, pulse)
    for prefix, count in [('measured_', 96), ('energy_', 24)]:
        positions = [row[0] for row in notes[_key(notes, prefix)]]
        assert len(positions) == len(set(positions)) == count
        assert positions == sorted(positions)
        assert (positions[0], positions[-1]) == (0, 118)
    assert notes['onset_count'] == notes['section_count'] == 119
    _plan(info, images)


@pytest.mark.parametrize('variant', [
    'unknown', 'boolean', 'infinite', 'nan', 'bad_count', 'end', 'bpm', 'free_text',
    'repeated_hit', 'reversed', 'fractional', 'role', 'overlap', 'bad_confidence', 'warnings',
    'missing_key', 'missing_sync', 'wrong_limit', 'oversize', 'fps', 'reversed_pair',
    'picture_id', 'wrong_rgb', 'extra_attachment_data', 'wrong_frames', 'missing_pair', 'mismatch',
    'empty_events', 'oversize_list', 'nested', 'unknown_schema', 'bad_stop', 'over_window'])
def test_malformed_rhythm_metadata_cannot_reach_the_challenge(monkeypatch, variant):
    info, imgs = _context()
    notes = info['rhythm_evidence']
    hits = notes[_key(notes, 'measured_')]
    spans = notes[_key(notes, 'energy_')]
    diffs = notes[_key(notes, 'picture_')]
    if variant == 'unknown':
        notes['label'] = 'PRIVATE'
    elif variant == 'boolean':
        hits[0][0] = False
    elif variant == 'infinite':
        hits[1][1] = float('inf')
    elif variant == 'nan':
        hits[1][2] = float('nan')
    elif variant == 'bad_count':
        notes['section_count'] = 0
    elif variant == 'end':
        hits[-1][0] = notes['available_audio_frames']
    elif variant == 'bpm':
        hits[1][2] = 299
    elif variant == 'free_text':
        spans[0][-1] = 'PRIVATE'
    elif variant == 'repeated_hit':
        hits[1][0] = hits[0][0]
    elif variant == 'reversed':
        hits.reverse()
    elif variant == 'fractional':
        spans[0][0] = 0.0
    elif variant == 'role':
        spans[1][2] = 6
    elif variant == 'overlap':
        spans[1][0] -= 1
    elif variant == 'bad_confidence':
        spans[1][4] = 1001
    elif variant == 'warnings':
        notes['analysis_warnings'] = 10001
    elif variant == 'missing_key':
        del notes['onset_count']
    elif variant == 'missing_sync':
        del info['music_sync'], info['music_shot_limits']
    elif variant == 'wrong_limit':
        info['music_shot_limits'].append([1, 2])
    elif variant == 'oversize':
        notes['analysis_warnings'] = '字' * 5700
    elif variant == 'fps':
        info['fps'] = [1001, 1]
    elif variant == 'reversed_pair':
        info['sample_frames'][:2] = [45, 5]
    elif variant == 'picture_id':
        diffs[0][0] = True
    elif variant == 'wrong_rgb':
        diffs[0][-1] -= 1
    elif variant == 'extra_attachment_data':
        imgs = (_card('black', comment=b'PRIVATE'), *imgs[1:])
    elif variant == 'wrong_frames':
        diffs[1][1] += 1
    elif variant == 'missing_pair':
        diffs.pop()
    elif variant == 'mismatch':
        imgs = (imgs[1], *imgs[1:])
    elif variant == 'empty_events':
        hits.clear()
        notes['onset_count'] = 0
    elif variant == 'oversize_list':
        hits.extend(hits * 60)
    elif variant == 'nested':
        hits[1][2] = {'attack': ['PRIVATE']}
    elif variant == 'unknown_schema':
        info['rhythm_evidence'] = 'PRIVATE'
    elif variant == 'bad_stop':
        notes['available_audio_frames'] = -1
    elif variant == 'over_window':
        notes['available_audio_frames'] = 3597  # floor(120 * 30000 / 1001) == 3596
    else:
        pytest.fail(variant)
    monkeypatch.setattr(local, '_chart', lambda: pytest.fail('prepared an unreviewed request'))
    with pytest.raises(local.LocalVisionError, match='Review') as exc:
        _plan(info, imgs)
    assert 'PRIVATE' not in str(exc.value)


@pytest.mark.parametrize('bad', [False, None, '1', -1, 1.01, float('inf'), float('nan')])
def test_invalid_even_if_the_measurement_would_have_been_dropped(bad):
    info, images = _context()
    hits = [(i, 1.0, 120.) for i in range(119)]
    hits[5] = 5, bad, None
    with pytest.raises(ValueError):
        _evidence(info, images, _pulse(events=tuple(hits)))


def test_dense_analysis_and_twenty_pairs_fit_existing_16kib_context():
    pulse = _pulse(events=tuple((f, 1., 300.) for f in range(2048)),
                   sections=tuple((f, f+1, 'steady', 1., 1.) for f in range(2048)))
    pulse.available = 2048
    base = 123456789
    images = (_card('black'), _card('white')) * 20
    info = dict(_data(), candidates=[[n, 1, base+n*100, base+n*100+90] for n in range(1, 21)],
                sample_frames=[base+n*100+k for n in range(1, 21) for k in (20, 70)],
                music_shot_limits=[[n, n] for n in range(1, 21)])
    info['rhythm_evidence'] = notes = _evidence(info, images, pulse)
    assert len(notes[_key(notes, 'picture_')]) == 20
    assert len(_tool(info).context.encode('utf-8')) <= 16384
    assert len(_plan(info, images)[3]) == 20


def test_audio_identity_and_local_sample_counts_do_not_leave_the_editor():
    info, images = _context()
    pulse = _pulse(sha256='a' * 64, analysis_sha256='b' * 64, samples=191999,
                   private_note='PRIVATE')
    info['rhythm_evidence'] = _evidence(info, images, pulse)
    plan = _plan(info, images)[2]
    for forbidden in (b'PRIVATE', b'a' * 64, b'b' * 64, b'191999', b'sha256'):
        assert forbidden not in plan.body


def test_duplicate_fields_rejected_before_review_and_again_at_transport_boundary():
    info, images = _context()
    raw = _tool(info).context.replace('"onset_count":3', '"onset_count":3,"onset_count":3')
    assert raw.count('"onset_count"') == 2
    with pytest.raises(ValueError):
        movie_tool_spec(raw, 'visual', local_rhythm=True)
    config = local.validated_local_vision('http://127.0.0.1:8081/v1', 'fixture')
    with pytest.raises(local.LocalVisionError, match='Review'):
        local._requests(config, 'ABC', images, MovieToolSpec('visual', raw))
