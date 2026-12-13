"""Build a short, editable picture draft from ordered, local media.

This is an assembly rule, not scene understanding: it takes at most one
continuous prefix per source and leaves clip edits to the user. No original
project objects are mutated; no files are saved or rendered here.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import islice
from pathlib import Path
from typing import Iterable

from .model import Clip, Media, Project
from .source_overwrite import complete_source_frames

MAX_DRAFT_SECONDS = 3600
MAX_DRAFT_SOURCES = 100


def _canvas(source: Project, orientation: str) -> tuple[int, int]:
    if (type(source.width) is not int or type(source.height) is not int
            or not 1 <= source.width <= 16384 or not 1 <= source.height <= 16384):
        raise ValueError('Invalid source canvas size.')
    if orientation == 'keep':
        return source.width, source.height
    # A 32-pixel multiple makes both axes even, while retaining exactly 16:9.
    long_side = max(32, (max(source.width, source.height) // 32) * 32)
    short_side = long_side * 9 // 16
    return (short_side, long_side) if orientation == 'portrait' else (long_side, short_side)


def _allocation(caps: list[int], budget: int) -> list[int]:
    """Water-fill the target budget, sharing remainder in the selected order."""
    budget = min(budget, sum(caps))
    lo, hi = 1, budget
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(cap, mid) for cap in caps) <= budget:
            lo = mid
        else:
            hi = mid - 1
    frames = [min(cap, lo) for cap in caps]
    remainder = budget - sum(frames)
    for i, cap in enumerate(caps):
        if remainder and frames[i] < cap:
            frames[i] += 1
            remainder -= 1
    return frames


def _ordered_video(source: Project, media_ids: Iterable[str]) -> list[Media]:
    if isinstance(media_ids, (bytes, str, set, frozenset, dict)):
        raise ValueError('Select video sources in an explicit order.')
    try:
        ids = list(islice(iter(media_ids), MAX_DRAFT_SOURCES + 1))
    except TypeError as exc:
        raise ValueError('Select video sources to build a movie draft.') from exc
    if not 1 <= len(ids) <= MAX_DRAFT_SOURCES:
        raise ValueError('Select between 1 and 100 video sources.')
    if any(type(mid) is not str or not mid for mid in ids) or len(set(ids)) != len(ids):
        raise ValueError('Select distinct video sources.')
    selected = set(ids)
    by_id = {}
    for media in source.media:
        if isinstance(media, Media) and isinstance(media.id, str) and media.id in selected:
            if media.id in by_id:
                raise ValueError('The source project contains duplicate media IDs.')
            by_id[media.id] = media
    if len(by_id) != len(ids):
        raise ValueError('A selected video is no longer in the media library.')
    result = []
    for media_id in ids:
        media = by_id[media_id]
        if (media.has_video is not True or type(media.width) is not int or media.width <= 0
                or type(media.height) is not int or media.height <= 0):
            raise ValueError('Each selected source must contain a video stream.')
        if not isinstance(media.path, str) or media.path.startswith(('//', chr(92)*2)):
            raise ValueError('Relink each selected video to a local file first.')
        try:
            path = Path(media.path)
            local = path.is_absolute() and path.is_file()
        except (OSError, ValueError):
            local = False
        if not local:
            raise ValueError('Relink each selected video to a local file first.')
        result.append(deepcopy(media))
    return result


def build_movie_draft(source: Project, media_ids: Iterable[str], *, seconds: int | None = None,
                      orientation: str = 'keep', captions: bool = False) -> Project:
    """Return a detached clip sequence, optionally bounded by requested whole seconds.

    When seconds is None, all selected sources keep their complete natural duration
    without an artificial 30-second cap. Media keep their original audio, color
    interpretation and file references. Other edit objects from the source project
    are deliberately not copied. Optional transcription must be run separately.
    """
    if not isinstance(source, Project):
        raise ValueError('A source project is required.')
    if seconds is not None and (type(seconds) is not int or not 1 <= seconds <= MAX_DRAFT_SECONDS):
        raise ValueError('Movie draft length must be 1 to 3600 whole seconds.')
    if not isinstance(orientation, str) or orientation not in ('keep', 'portrait', 'landscape'):
        raise ValueError('Choose keep, portrait, or landscape for the movie draft.')
    if captions is not False:
        raise ValueError('Generate subtitles separately after building the movie draft.')
    width, height = _canvas(source, orientation)
    draft = Project(name='Movie draft', width=width, height=height,
                    fps_num=source.fps_num, fps_den=source.fps_den,
                    media=_ordered_video(source, media_ids))
    draft.validate()
    caps = [complete_source_frames(media, draft.fps) for media in draft.media]
    if not all(caps):
        raise ValueError('A selected video is too short for one complete project frame.')
    # Format duration down to complete project frames; None preserves full natural length.
    budget = sum(caps) if seconds is None else int(seconds * draft.fps)
    if budget < len(caps):
        raise ValueError('Increase the duration to fit all selected clips.')
    start = 0
    for i, (media, duration) in enumerate(zip(draft.media, _allocation(caps, budget)), 1):
        clip = Clip(f'quick-movie-{i:03d}', media.id, draft.video_tracks[0], start, 0, duration)
        clip.grade.input_encoding = media.input_encoding
        draft.clips.append(clip)
        start += duration
    draft.validate()
    return draft
