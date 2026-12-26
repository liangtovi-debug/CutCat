"""Small, reviewable numeric hints for the opt-in local picture planner.

Only analysis measurements and differences between pictures already in the
review dialog are eligible. The edit still uses all verified onsets locally.
"""
from fractions import Fraction
from io import BytesIO
import math

from PIL import Image, ImageChops, ImageStat

from .movie_model_plan import reviewed_sample_map


_ROLES = ('silent', 'build', 'release', 'high', 'steady', 'calm')
_IMPACTS = 'measured_onset_sample_frame_accent1000_localBpm10or0'
_SECTIONS = 'energy_sample_start_endExclusive_role0to5_silent_build_release_high_steady_calm_level1000_confidence1000'
_CHANGE = 'picture_change_only_id_frameA_frameB_meanAbsRGB1000'
_KEYS = {'available_audio_frames', 'analysis_warnings', 'onset_count', 'section_count',
         _IMPACTS, _SECTIONS, _CHANGE}


def _integer(n, low, high):
    if type(n) is not int or not low <= n <= high:
        raise ValueError()
    return n


def _scaled(n, low=0, high=1, scale=1000):
    if type(n) not in (int, float) or not low <= n <= high or not math.isfinite(n):
        raise ValueError()
    return round(n * scale)


def _sample(rows, limit):
    # Deterministic subset in time order, including the actual first and last.
    if len(rows) <= limit:
        return rows
    return [rows[i * (len(rows) - 1) // (limit - 1)] for i in range(limit)]


def _picture(raw):
    with Image.open(BytesIO(raw), formats=['JPEG']) as image:
        if image.width > 320 or image.height > 192 or image.mode != 'RGB' or image.info.get('progressive'):
            raise ValueError()
        return image.copy()


def _changes(images, reviewed, per):
    if (type(images) is not tuple or len(images) != len(reviewed) * per
            or any(type(raw) is not bytes or not 4 <= len(raw) <= 128 * 1024 for raw in images)
            or sum(map(len, images)) > 1536 * 1024):
        raise ValueError()
    result = []
    if per == 2:
        for number, (first, last) in reviewed.items():
            if first > last:
                raise ValueError()
            if first == last:
                continue
            a, b = map(_picture, images[2 * number - 2:2 * number])
            if a.size != b.size:
                continue
            diff = ImageChops.difference(a, b)
            score = round(1000 * sum(ImageStat.Stat(diff).sum) / (3 * 255 * a.width * a.height))
            result.append([number, first, last, score])
    return result


def _check_rows(data, fps):
    if type(data) is not dict or set(data) != _KEYS or not Fraction(1, 1000) <= fps <= 1000:
        raise ValueError()
    stop = _integer(data['available_audio_frames'], 1, int(120 * fps))
    _integer(data['analysis_warnings'], 0, 10000)
    events = _integer(data['onset_count'], 3, min(stop, 2048))
    sections = _integer(data['section_count'], 0, min(stop, 2048))
    for key, width, count in ((_IMPACTS, 3, min(96, events)), (_SECTIONS, 5, min(24, sections))):
        if (type(data[key]) is not list or len(data[key]) != count
                or any(type(row) is not list or len(row) != width for row in data[key])):
            raise ValueError()
    prev = -1
    for frame, strength, tempo in data[_IMPACTS]:
        prev = _integer(frame, prev + 1, stop - 1)
        _integer(strength, 0, 1000)
        if _integer(tempo, 0, 3000) and tempo < 300:
            raise ValueError()
    prev = 0
    for start, end, role, energy, confidence in data[_SECTIONS]:
        _integer(start, prev, stop - 1)
        prev = _integer(end, start + 1, stop)
        _integer(role, 0, len(_ROLES) - 1)
        _integer(energy, 0, 1000)
        _integer(confidence, 0, 1000)


def _check_changes(rows, reviewed):
    if type(rows) is not list or len(rows) > len(reviewed):
        raise ValueError()
    prev = 0
    for row in rows:
        if type(row) is not list or len(row) != 4 or any(type(x) is not int for x in row):
            raise ValueError()
        number, first, last, change = row
        prev = _integer(number, prev + 1, len(reviewed))
        if first >= last or list(reviewed[number]) != [first, last]:
            raise ValueError()
        _integer(change, 0, 1000)


def validate_context(context, images=None):
    """Recheck the wire format and, before any connection, remeasure the supplied RGB samples."""
    if ('music_sync' not in context or not context.get('music_shot_limits')
            or type(context.get('fps')) is not list or len(context['fps']) != 2):
        raise ValueError()
    fps = Fraction(*(_integer(i, 1, 1000000) for i in context['fps']))
    per = context.get('images_per_candidate')
    reviewed = reviewed_sample_map(context.get('candidates'), context.get('sample_frames'), per)
    if not reviewed or any(not 1 <= row[1] <= 8 for row in context['candidates']):
        raise ValueError()
    if per == 2 and any(first > last for first, last in reviewed.values()):
        raise ValueError()
    steps = context['music_shot_limits']
    if type(steps) is not list or len(steps) > len(reviewed) + 1:
        raise ValueError()
    second, limit = 0, -1
    for row in steps:
        if type(row) is not list or len(row) != 2:
            raise ValueError()
        second = _integer(row[0], second + 1, 120)
        limit = _integer(row[1], limit + 1, len(reviewed))
    if steps[0][0] != 1:
        raise ValueError()
    data = context.get('rhythm_evidence')
    _check_rows(data, fps)
    _check_changes(data[_CHANGE], reviewed)
    if images is not None and data[_CHANGE] != _changes(images, reviewed, per):
        raise ValueError()


def evidence(pulse, fps, images, sample_frames, candidates, per) -> dict:
    """Project frames use the audio clock. Picture frame numbers stay source-relative."""
    if type(fps) is not Fraction or not Fraction(1, 1000) <= fps <= 1000:
        raise ValueError()
    rows = [[c.number, c.source + 1, c.start, c.end] for c in candidates]
    reviewed = reviewed_sample_map(rows, sample_frames, per)
    if not reviewed or any(not 1 <= row[1] <= 8 for row in rows):
        raise ValueError()
    info = pulse.evidence
    events, sections = info['events'], info['sections']
    stop = _integer(pulse.available, 1, int(120 * fps))
    _integer(len(events), 3, min(stop, 2048))
    _integer(len(sections), 0, min(stop, 2048))
    hits, spans = [], []
    last = -1
    for frame, accent, tempo in events:
        last = _integer(frame, last + 1, stop - 1)
        hits.append([frame, _scaled(accent), 0 if tempo is None else _scaled(tempo, 30, 300, 10)])
    last = 0
    for start, end, role, energy, confidence in sections:
        _integer(start, last, stop - 1)
        last = _integer(end, start + 1, stop)
        spans.append([start, end, _ROLES.index(role), _scaled(energy), _scaled(confidence)])
    data = {
        'available_audio_frames': stop, 'analysis_warnings': info['warnings'],
        'onset_count': len(hits), 'section_count': len(spans),
        _IMPACTS: _sample(hits, 96), _SECTIONS: _sample(spans, 24),
        _CHANGE: _changes(images, reviewed, per),
    }
    _check_rows(data, fps)
    _check_changes(data[_CHANGE], reviewed)
    return data
