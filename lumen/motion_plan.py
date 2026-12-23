"""Local storyboard interchange and script-free branded title previews.

CutCat's own Motion.md schema contains clip-relative project frames, never a
file reference or executable instruction. A storyboard can be applied to a
different clip at the same project rate when all source ranges fit.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction
import html
import json
import math
from pathlib import Path
import re

from .audio_bus import MASTER, track_key
from .model import CAPTION_SLIDE_EASINGS, Caption, Project
from .movie_model_plan import _object_no_duplicates
from .transcript_edit import clip_slice

EASINGS = CAPTION_SLIDE_EASINGS
MAX_SHOTS = 201
MAX_BYTES = 512 * 1024
INVALID_PLAN = 'Invalid storyboard. Check titles, colors, frame ranges and project rate.'
MAX_REFERENCE_FRAMES = 90
MAX_REFERENCE_SECONDS = 5
TARGET_CONFLICT = 'Use a target clip without existing motion, stabilization, opacity or transforms.'


def _plain(value, limit):
    return (isinstance(value, str) and 0 < len(value) <= limit and bool(value.strip())
            and value.isprintable())


@dataclass(frozen=True)
class BrandKit:
    name: str = 'CutCat'
    accent: str = '#68E1C3'
    background: str = '#141527'
    text: str = '#FFFFFF'

    def __post_init__(self):
        if (not _plain(self.name, 64)
                or any(not isinstance(v, str) or not re.fullmatch('#[a-fA-F0-9]{6}', v)
                       for v in (self.background, self.text, self.accent))):
            raise ValueError(INVALID_PLAN)


@dataclass(frozen=True)
class MotionPoint:
    """Shot-local frame, canvas-relative offsets and center-based zoom."""
    frame: int
    x: float
    y: float
    scale: float

    def __post_init__(self):
        if (type(self.frame) is not int or not 0 <= self.frame < MAX_REFERENCE_FRAMES
                or any(type(n) not in (int, float) or not low <= n <= high or not math.isfinite(n)
                       for n, low, high in ((self.x, -.5, .5), (self.y, -.5, .5), (self.scale, .5, 2.)))):
            raise ValueError(INVALID_PLAN)


def slice_motion(points, start, end):
    """Keep sparse edited linear paths continuous across a storyboard split."""
    if not points:
        return ()
    from .clip_motion import ClipMotionKeyframe, evaluate_clip_motion
    curve = [ClipMotionKeyframe(k.frame, k.x, k.y, k.scale) for k in points]
    frames = sorted({start, end-1} | {k.frame for k in points if start <= k.frame < end})
    return tuple(MotionPoint(f-start, *evaluate_clip_motion(curve, f)[:3]) for f in frames)


def check_motion_target(clip):
    if (clip.motion_keyframes or clip.stabilization.enabled or not clip.transform.is_identity()
            or not clip.composite.is_legacy()):
        raise ValueError(TARGET_CONFLICT)


@dataclass(frozen=True)
class Shot:
    first: int
    end: int
    title: str
    easing: str = 'ease-out'
    keep: bool = True
    motion: tuple[MotionPoint, ...] = ()

    def __post_init__(self):
        if (type(self.first) is not int or type(self.end) is not int
                or not 0 <= self.first < self.end or self.easing not in EASINGS
                or not _plain(self.title, 160) or type(self.keep) is not bool
                or type(self.motion) is not tuple or len(self.motion) > MAX_REFERENCE_FRAMES
                or (self.motion and self.end - self.first > MAX_REFERENCE_FRAMES)
                or not all(isinstance(k, MotionPoint) and k.frame < self.end-self.first for k in self.motion)
                or any(a.frame >= b.frame for a, b in zip(self.motion, self.motion[1:]))):
            raise ValueError(INVALID_PLAN)


@dataclass(frozen=True)
class Storyboard:
    fps_num: int
    fps_den: int
    brand: BrandKit
    shots: tuple[Shot, ...]

    def __post_init__(self):
        if (type(self.fps_num) is not int or type(self.fps_den) is not int
                or not 1 <= self.fps_num <= 1_000_000 or not 1 <= self.fps_den <= 1_000_000
                or not isinstance(self.brand, BrandKit) or not isinstance(self.shots, tuple)
                or not 1 <= len(self.shots) <= MAX_SHOTS
                or not all(isinstance(shot, Shot) for shot in self.shots)
                or any(s.motion and (s.end-s.first)*self.fps_den > MAX_REFERENCE_SECONDS*self.fps_num
                       for s in self.shots)
                or not any(shot.keep for shot in self.shots)):
            raise ValueError(INVALID_PLAN)

    def check(self, project, clip):
        if (project.fps != Fraction(self.fps_num, self.fps_den)
                or not project.is_video_track(clip.track) or any(shot.end > clip.duration for shot in self.shots)):
            raise ValueError(INVALID_PLAN)

    @property
    def frames(self):
        return sum(s.end - s.first for s in self.shots if s.keep)


def detect_board(project, clip, cancel=None):
    from .scene_detect import detect_clip_scene_cuts
    from .ui_media_bins import local_import_path
    media = next(m for m in project.media if m.id == clip.media_id)
    if not project.is_video_track(clip.track) or not media.has_video or media.compound_id:
        raise ValueError('Select a local video clip on the timeline.')
    path = local_import_path(media.path)
    if not path.is_file():
        raise ValueError('Relink each selected video to a local file first.')
    # A copy protects a caller whose media path still contains "~".
    source = deepcopy(media)
    source.path = str(path.resolve(strict=True))
    from dataclasses import replace
    result = detect_clip_scene_cuts(replace(project, media=[source]), clip, cancel=cancel, local_only=True)
    boundaries = (clip.start, *result.cut_frames, clip.end)
    shots = []
    for first, end in zip(boundaries, boundaries[1:]):
        cue = next((c for c in project.captions if c.start < end and c.end > first), None)
        title = ' '.join(cue.text.split())[:160] if cue else ''
        if not _plain(title, 160):
            title = f'Shot {len(shots) + 1:02}'
        shots.append(Shot(first - clip.start, end - clip.start, title))
    return Storyboard(project.fps_num, project.fps_den, BrandKit(), tuple(shots))


def board_draft(project, clip, board):
    board.check(project, clip)
    source = next(m for m in project.media if m.id == clip.media_id)
    if source.compound_id:
        raise ValueError('Select a local video clip on the timeline.')
    draft = Project(name='Storyboard draft', width=project.width, height=project.height,
                    fps_num=project.fps_num, fps_den=project.fps_den, media=[deepcopy(source)],
                    master_gain_db=project.master_gain_db, caption_style=deepcopy(project.caption_style))
    # Only the selected clip is carried into V1. Keep its own audio strip,
    # the routed bus and master, never an unrelated original V1 strip.
    target = draft.video_tracks[0]
    route = project.audio_strips.get(track_key(clip.track))
    if route is not None:
        draft.audio_strips[track_key(target)] = deepcopy(route)
        if route.output != MASTER and route.output in project.audio_strips:
            draft.audio_strips[route.output] = deepcopy(project.audio_strips[route.output])
    if MASTER in project.audio_strips:
        draft.audio_strips[MASTER] = deepcopy(project.audio_strips[MASTER])
    # A solo on another track has no corresponding lane here. Represent
    # that isolation as a reversible track mute, retaining manual clip mutes.
    if clip.track in project.muted_tracks or project.solo_track_id not in (None,clip.track):
        draft.muted_tracks = [target]
    draft.caption_style.color = board.brand.text
    draft.caption_style.outline_color = board.brand.background
    draft.caption_style.animation = 'slide_up'
    cursor = 0
    for shot in board.shots:
        if not shot.keep:
            continue
        piece = clip_slice(clip, clip.start + shot.first, clip.start + shot.end, cursor, project.fps)
        if shot.motion:
            from .clip_motion import ClipMotionKeyframe
            check_motion_target(clip)
            piece.motion_keyframes = [
                ClipMotionKeyframe(k.frame, k.x*project.width, k.y*project.height, k.scale)
                for k in shot.motion]
        piece.track = target
        if draft.muted_tracks:
            draft.track_clip_mutes[piece.id] = project.clip_manually_muted(clip)
            piece.muted = True
        draft.clips.append(piece)
        draft.captions.append(Caption(f'title-{len(draft.clips)}', cursor, piece.duration, shot.title, slide_easing=shot.easing))
        cursor += piece.duration
    draft.validate()
    return draft


def encode_motion(board):
    version = 'cutcat-motion-v2' if any(s.motion for s in board.shots) else 'cutcat-motion-v1'
    data = {'schema': version, **asdict(board)}
    for shot in data['shots']:
        if not shot['motion']:
            del shot['motion']
    text = '# Motion.md\n\n```json\n' + json.dumps(data, ensure_ascii=False, indent=2) + '\n```\n'
    if len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError(INVALID_PLAN)
    return text


def encode_brand(brand):
    return json.dumps({'schema': 'cutcat-brand-v1', **asdict(brand)}, ensure_ascii=False, indent=2) + '\n'


def read_document(path, *, brand=False):
    """Parse a bounded, exact, non-executable interchange document."""
    try:
        with Path(path).open('rb') as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError
        text = raw.decode('utf-8-sig').replace('\r\n', '\n').strip()
        if not brand:
            prefix = '# Motion.md\n\n```json\n'
            if not text.startswith(prefix) or not text.endswith('\n```'):
                raise ValueError
            text = text[len(prefix):-4]
        data = json.loads(text, object_pairs_hook=_object_no_duplicates)
        if brand and data.pop('schema') == 'cutcat-brand-v1':
            return BrandKit(**data)
        version = data.pop('schema')
        if brand or version not in ('cutcat-motion-v1', 'cutcat-motion-v2'):
            raise ValueError
        if not isinstance(data['shots'], list) or len(data['shots']) > MAX_SHOTS:
            raise ValueError
        for shot in data['shots']:
            if 'motion' in shot:
                points = shot['motion']
                if (version != 'cutcat-motion-v2' or type(points) is not list
                        or not 1 <= len(points) <= MAX_REFERENCE_FRAMES):
                    raise ValueError
                shot['motion'] = tuple(MotionPoint(**point) for point in points)
        data['shots'] = tuple(Shot(**shot) for shot in data['shots'])
        data['brand'] = BrandKit(**data['brand'])
        return Storyboard(**data)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise ValueError(INVALID_PLAN) from None


def preview_html(board, width, height):
    """Generate animated title cards with only escaped text and inline styles."""
    if any(type(n) is not int or not 1 <= n <= 16384 for n in (width, height)):
        raise ValueError(INVALID_PLAN)
    brand = board.brand
    cards = []
    elapsed = 0
    selected = [s for s in board.shots if s.keep]
    for i, shot in enumerate(selected, 1):
        delay = elapsed * board.fps_den / board.fps_num
        duration = (shot.end - shot.first) * board.fps_den / board.fps_num
        cards.append(f'<section style="--delay:{delay:.8f}s;--duration:{duration:.8f}s;--ease:{shot.easing}">'
                     f'<small>{html.escape(brand.name)} &nbsp; / &nbsp; {i:02} – {len(selected):02}</small>'
                     f'<h1>{html.escape(shot.title)}</h1><div></div></section>')
        elapsed += shot.end - shot.first
    return f"""<!doctype html>
<html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(brand.name)} · CutCat</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;display:grid;min-height:100vh;place-items:center;background:#080910}}
main{{position:relative;overflow:hidden;container-type:inline-size;background:{brand.background};color:{brand.text};
width:min(100vw,{100*width/height:.5f}vh);aspect-ratio:{width}/{height};font-family:system-ui,sans-serif}}
section{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:center;padding:9%;
opacity:0;overflow-wrap:anywhere;animation:show var(--duration) linear var(--delay)}}
section:last-child{{animation-name:stay;animation-fill-mode:forwards}}
small{{font-weight:600;letter-spacing:.12em;color:{brand.accent};font-size:2cqw}}
h1{{line-height:1.12;font-size:clamp(12px,6cqw,10vh);margin:3% 0;animation:rise min(.65s,var(--duration) * .35) var(--ease) var(--delay) both}}
div{{height:.5cqw;background:{brand.accent};transform-origin:left;animation:grow var(--duration) linear var(--delay) both}}
@keyframes grow{{from{{transform:scaleX(0)}}to{{transform:scaleX(1)}}}}
@keyframes rise{{from{{opacity:0;transform:translateY(.55em)}}to{{opacity:1;transform:none}}}}
@keyframes show{{0%,100%{{opacity:0}}8%,93%{{opacity:1}}}}
@keyframes stay{{from{{opacity:0}}8%,100%{{opacity:1}}}}
@media(prefers-reduced-motion:reduce){{main{{aspect-ratio:auto}}section{{position:relative;opacity:1}}section,h1,div{{animation:none!important}}}}
</style></head><body><main>{''.join(cards)}</main></body></html>
"""
