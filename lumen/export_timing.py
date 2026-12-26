"""Delivery-only CFR conversion; the timeline and audio clocks do not change."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from subprocess import SubprocessError

from . import media_process as subprocess


EXPORT_FPS = (
    ('23.976', Fraction(24000, 1001)), ('24', Fraction(24)), ('25', Fraction(25)),
    ('29.97', Fraction(30000, 1001)), ('30', Fraction(30)), ('48', Fraction(48)),
    ('50', Fraction(50)), ('59.94', Fraction(60000, 1001)), ('60', Fraction(60)),
)
_OPTICAL_PROFILES = frozenset(('h264_8bit', 'hevc_8bit', 'av1_8bit'))
_RATES = frozenset(rate for _, rate in EXPORT_FPS)


def frame_bounds(project, frame_window=None):
    """Resolve half-open In/Out marks without altering the edit or its clocks."""
    if frame_window is None:
        return 0, project.duration_frames
    if (type(frame_window) is not tuple or len(frame_window) != 2
            or any(type(i) is not int for i in frame_window)
            or not 0 <= frame_window[0] < frame_window[1] <= project.duration_frames):
        raise ValueError('Choose a nonempty existing integer frame range.')
    return frame_window


def audio_bounds(project, frame_window=None):
    from .timing import sample_boundary
    first, end = frame_bounds(project, frame_window)
    # Rounding is tied to timeline zero, not the start of the selection.
    return sample_boundary(first, project.fps), sample_boundary(end, project.fps)


@dataclass(frozen=True)
class ExportTiming:
    fps: Fraction | None = None
    optical_flow: bool = False

    def __post_init__(self):
        if self.fps is not None and (type(self.fps) is not Fraction or self.fps not in _RATES):
            raise ValueError('Choose a supported export frame rate.')

        if type(self.optical_flow) is not bool:
            raise ValueError('Choose whether to enable optical flow.')

    def optical_flow_error(self, project, profile, output_size=None):
        if self.fps is None or self.fps <= project.fps or profile not in _OPTICAL_PROFILES:
            return 'Optical flow requires a higher export frame rate and a supported 8-bit format.'
        for width, height in ((project.width, project.height), output_size or (project.width, project.height)):
            if min(width, height) < 32 or max(width, height) > 3840 or width * height > 3840 * 2160:
                return 'Optical flow supports canvases from 32 pixels per side up to 4K UHD.'
        return None

    def validate_optical_flow(self, project, profile, output_size=None):
        if self.optical_flow and (error := self.optical_flow_error(project, profile, output_size)):
            raise ValueError(error)

    def rate(self, project):
        return self.fps if self.fps is not None else project.fps

    def frame_count(self, project, *, frame_window=None):
        # Count frame starts inside the half-open source timeline.
        start, end = frame_bounds(project, frame_window)
        return ceil((end - start) * self.rate(project) / project.fps)

    def filter_graph(self, project, *, frame_window=None):
        return ';' + self.filter_fragment(project, input_label='vout', output_label='vrate',
                                          frame_window=frame_window)

    def filter_fragment(self, project, *, input_label, output_label, frame_window=None):
        # Input is already cut to this interval and starts at delivery tick zero.
        start, end = frame_bounds(project, frame_window)
        total = self.frame_count(project, frame_window=frame_window)
        target = self.rate(project)
        clock = f'{project.fps_den}/{project.fps_num}'
        # Rebase the completed composite to exact source-frame ticks. Only
        # clone the last in-range frame for filter lookahead, then trim back.
        # Rounding input timestamps up samples the existing frame at each
        # output start, without anticipating a later source frame.
        rate = f'{target.numerator}/{target.denominator}'
        # Limit interpolation lookahead to the final composite, not the
        # next source frame beyond the trim point.
        bound = f'trim=end_frame={end - start},' if self.optical_flow else ''
        mode = (f'minterpolate=fps={rate}:mi_mode=mci:mc_mode=aobmc:me_mode=bilat:vsbmc=1:scd=fdiff'
                if self.optical_flow else f'fps=fps={rate}:start_time=0:round=up')
        # Use structural edits rather than trusting motion estimation on
        # hard cuts or double-exposed dissolve frames. The guard affects
        # delivery samples only; the compositor has already rendered the fade.
        if self.optical_flow:
            spans = _protected_spans(project, target / project.fps, total, offset=start)
            if spans:
                guard = _frame_gate(spans)
                a, b = output_label + '_flow_src', output_label + '_repeat_src'
                flow, repeat = output_label + '_flow', output_label + '_repeat'
                return (
                    f'[{input_label}]settb=expr={clock},setpts=N,{bound}tpad=stop=4:stop_mode=clone,split=2[{a}][{b}];'
                    f'[{a}]{mode},trim=end_frame={total},setpts=N[{flow}];'
                    f'[{b}]fps=fps={rate}:start_time=0:round=up,trim=end_frame={total},setpts=N[{repeat}];'
                    f"[{flow}][{repeat}]blend=all_expr=B:enable='{guard}':shortest=1:repeatlast=0[{output_label}]"
                )
        return (f'[{input_label}]settb=expr={clock},setpts=N,{bound}tpad=stop=4:stop_mode=clone,'
                f'{mode},'
                f'trim=end_frame={total},setpts=N[{output_label}]')


def _protected_spans(project, ratio, total, *, offset=0):
    """Half-open delivery ticks for hard cuts and rendered cross dissolves."""
    video_ids = {media.id for media in project.media if media.has_video}
    tracks = set(project.video_tracks)
    clips = [c for c in project.clips if c.track in tracks and c.media_id in video_ids]
    if not clips:
        return []
    clips.sort(key=lambda c: c.start)
    by_id = {c.id: c for c in clips}
    stacked = len({c.track for c in clips}) > 1
    if stacked:
        starts = [c.start for c in clips]
        ends = sorted(c.end for c in clips)
    transitions, source_spans = {}, []
    for transition in project.video_transitions:
        right = by_id[transition.right_clip_id]
        cut = right.start
        before = transition.duration_frames // 2
        start, end = cut - before, cut - before + transition.duration_frames
        transitions.setdefault(right.track, []).append((start, end))
        if transition.kind == 'cross_dissolve' and not stacked:
            # Hold the compositor's opacity steps on the single-picture-track path.
            source_spans.append((start, end))
    for track_spans in transitions.values():
        track_spans.sort()

    previous_by_track, transition_indices = {}, {}
    for right in clips:
        left = previous_by_track.get(right.track)
        previous_by_track[right.track] = right
        if left is None or left.end != right.start:
            continue
        cut = right.start
        # A split can be continuous in source time yet visibly jump when
        # one side is mirrored. The luma scene detector can miss the jump.
        if (left.media_id == right.media_id and left.source_out == right.source_in
                and left.transform.mirror_x == right.transform.mirror_x
                and left.transform.mirror_y == right.transform.mirror_y):
            continue
        first, stop = cut - 1, cut + 1
        if stacked:
            # Both adjacent clips intersect this half-open window. A third
            # intersecting clip means another track may affect what is visible.
            # A clip elsewhere in the edit cannot invalidate this hard cut.
            visible_candidates = bisect_left(starts, stop) - bisect_right(ends, first)
            if visible_candidates != 2:
                continue
        track_spans = transitions.get(right.track, ())
        index = transition_indices.get(right.track, 0)
        while index < len(track_spans) and track_spans[index][1] <= first:
            index += 1
        transition_indices[right.track] = index
        if index < len(track_spans) and track_spans[index][0] < stop:
            continue  # Do not replace any part of an intentional transition.
        source_spans.append((first, stop))

    spans = []
    for first, stop in sorted(source_spans):
        start = max(0, ceil((first - offset) * ratio))
        end = min(total, ceil((stop - offset) * ratio))
        if start >= end:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def _frame_gate(spans):
    """Balanced FFmpeg expression: logarithmic evaluation depth per frame."""
    def gate(lo, hi):
        if hi - lo == 1:
            start, end = spans[lo]
            return f'between(n,{start},{end - 1})'
        mid = (lo + hi) // 2
        return f'if(lt(n,{spans[mid][0]}),{gate(lo, mid)},{gate(mid, hi)})'

    return gate(0, len(spans))


def check_optical_flow(ffmpeg):
    try:
        info = subprocess.run([ffmpeg, '-hide_banner', '-nostdin', '-h', 'filter=minterpolate'],
                              capture_output=True, check=True, timeout=5)
        if b'Filter minterpolate' in info.stdout and b'mi_mode' in info.stdout:
            return
    except (OSError, SubprocessError):
        pass
    raise ValueError('This FFmpeg build does not support optical-flow interpolation.')
