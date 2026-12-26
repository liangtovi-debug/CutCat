"""Scoped, offline movie planning. Never send or publish from this module."""
from __future__ import annotations

import re
from pathlib import Path
import unicodedata

from .asr import _cancelled
from .movie_intent import MovieIntentError, movie_duration, parse_movie_intent, visual_constraints
from .movie_model_plan import _fingerprint
from .movie_music import fit_music, prepare_music
from .movie_visual_plan import (attach_soundtrack, build_visual_movie_with_timing,
                                prepare_visual_movie, requires_visual_movie)
from .quick_movie import build_movie_draft

STALE = 'The source project changed. Generate the draft again from the current project.'
UNSUPPORTED = 'This draft request is unsupported. No changes were made.'
ONE_TRACK = 'Several audio files are imported. Select one imported audio file as the soundtrack and try again.'
NEEDS_VISUAL = 'This request needs visual analysis. Choose an image-capable API model. No speech draft was substituted.'
MUSIC = re.compile(r'卡点|卡點|踩点|踩點|节拍|節拍|鼓点|鼓點|配乐|配樂|音乐|音樂|bgm|'
                   r'\b(?:beats?|soundtrack|music)\b', re.I)
MOOD = re.compile(r'混剪|漫剪|蒙太奇|情绪|情緒|氛围|氛圍|心碎|按画面|运镜|'
                  r'\b(?:montage|mood|moody|emotional|cinematic|heartbreak|heartbroken)\b', re.I)


def wants_movie(text):
    if MOOD.search(text) and re.search(
            r'短片|视频|影片|剪辑|剪出|做一|生成|制作|剪个|剪支|剪段|剪一|'
            r'\b(?:video|film|reel|edit|make|create|produce|cut)\b', text, re.I):
        return True
    return bool(re.search(
        r'剪成|成片|拼接|自动剪|一键剪|生成草稿|剪一个|剪一段|剪一条|大片|卡点|踩点|混剪|漫剪|蒙太奇|按画面|心碎|'
        r'放进时间线|添加到时间线|\b(?:assemble|(?:make|create) (?:a |an )?(?:video|movie|draft)|'
        r'montage|auto[ -]?edit|beat[ -]?sync)\b', text, re.I))


def visual_request(text):
    return bool(MOOD.search(text) or requires_visual_movie(text))


def selected_sources(project, picked):
    """Use bin order, not import order. Never expand an invalid selection."""
    by_id = {m.id: m for m in project.media if not m.compound_id}
    if any(mid not in by_id for mid in picked):
        raise ValueError(STALE)
    videos = [mid for mid in picked if by_id[mid].has_video]
    sounds = [mid for mid in picked if by_id[mid].has_audio and not by_id[mid].has_video]
    if len(videos) + len(sounds) != len(picked):
        raise ValueError(STALE)
    return videos, sounds


def resolve_sources(project, picked, args):
    chosen, sounds = selected_sources(project, picked)
    videos = args.get('media_ids', chosen or [m.id for m in project.media if m.has_video and not m.compound_id])
    music = args.get('music_ids', sounds)
    if not videos:
        raise ValueError('No imported videos available to assemble.')
    if len(music) > 1 or len(sounds) > 1:
        raise ValueError(ONE_TRACK)
    if (len(set(videos)) != len(videos) or (chosen and not set(videos) <= set(chosen))
            or (sounds and music != sounds) or selected_sources(project, videos + music) != (videos, music)):
        raise ValueError(STALE)
    if music:
        source = next(m for m in project.media if m.id == music[0])
        if (source.path.startswith(('//', chr(92)*2)) or not Path(source.path).is_absolute()
                or not Path(source.path).is_file()):
            raise ValueError('Relink the selected soundtrack to a local file first.')
    return videos, music


def quick_soundtrack(source, ids, sound_id, seconds, orientation, cancel, progress, *, rhythm=None):
    """Fit an ordered assembly to a measured grid, without claiming visual analysis."""
    if rhythm is not None:
        from .movie_rhythm import snapshot, check_sources, LENGTH
        sources = snapshot(m for m in source.media if m.id in ids or m.id == sound_id)
    _, music = resolve_sources(source, (), dict(media_ids=list(ids), music_ids=[sound_id]))
    sound = next(m for m in source.media if m.id == music[0])
    draft = build_movie_draft(source, ids, orientation=orientation)
    before = _fingerprint(draft.media)
    profiles = prepare_music(draft, ids, (sound,), cancel=cancel, progress=progress,
                             **({'rhythm': rhythm} if rhythm is not None else {}))
    _cancelled(cancel)
    budget = int(seconds * draft.fps) if seconds is not None else min(
        draft.duration_frames, profiles[0].available)
    pulse, lengths = fit_music(profiles, [c.duration for c in draft.clips], budget, draft.fps,
                               allow_short_soundtrack=rhythm is not None and seconds is None,
                               cancel=cancel)
    if rhythm is not None and seconds is not None and sum(lengths) != budget:
        raise ValueError(LENGTH)
    start = 0
    for clip, length in zip(draft.clips, lengths, strict=True):
        clip.start, clip.duration = start, length
        start += length
    if before != _fingerprint(draft.media):
        raise ValueError(STALE)
    attach_soundtrack(draft, pulse)
    if rhythm is not None:
        check_sources(sources)
        draft._measured_sources = sources
    _cancelled(cancel)
    return draft


def check_music_policy(text, music):
    # No fallback to soundtrack detection when the request contradicts it.
    if not music and not MUSIC.search(text) and re.search(
            r'(?:关闭|去掉|去除|移除|不要|消除|静音)(?:视频|影片|素材)?(?:的)?原[声音]|'
            r'\b(?:mute|disable|remove|without) (?:the )?(?:original|source) (?:audio|sound)\b', text, re.I):
        raise ValueError(UNSUPPORTED)
    if (music or MUSIC.search(text)) and re.search(
            r'(?:保留|保有|混入|混合|保持)(?:视频|影片|素材)?(?:的)?原[声音]|'
            r'(?:不要|不用|不加|无须|无需|不需要|去掉|关闭|取消|禁止|别|无)\s*(?:加|用|添加|使用)?'
            r'(?:背景|任何|额外)?(?:卡点|踩点|配乐|音乐|BGM)|'
            r'\b(?:retain|keep|mix) (?:the )?(?:original|source) (?:audio|sound)|'
            r'\b(?:no|without|remove|do not add|don.t add) (?:background )?(?:music|soundtrack|beats?|bgm)\b',
            text, re.I):
        raise ValueError(UNSUPPORTED)


def check_visual_request(text):
    # Visual models select sampled shots; no effect, subtitle or audio-mixing
    # capability is available in this tool schema.
    if re.search(r'特效|美颜|滤镜|调色|转场|画中画|慢动作|加速|变速|生成音乐|下载音乐|'
                 r'\b(?:filters?|transitions?|effects?|slow motion|speed up|generate music)\b',
                 text, re.I):
        raise ValueError(UNSUPPORTED)
    try:
        return visual_constraints(text)
    except MovieIntentError:
        raise ValueError(UNSUPPORTED) from None


def check_visual_result(request, draft, *, source, short_plan=None):
    seconds, orientation = check_visual_request(request)
    target = int(seconds * draft.fps) if seconds else None
    # Accept a reviewed short draft only when the plan itself matched the prompt.
    short = short_plan == target and target is not None and draft.duration_frames < target
    if ((target is not None and not short and draft.duration_frames != target)
            or (orientation == 'keep' and (source.width, source.height) != (draft.width, draft.height))
            or (orientation == 'portrait' and draft.height <= draft.width)
            or (orientation == 'landscape' and draft.width <= draft.height)):
        raise ValueError(UNSUPPORTED)


def ordered_music_prompt(request):
    # Remove only operations supplied by the selected track. Everything
    # else must still pass the strict local intent parser.
    text = unicodedata.normalize('NFKC', request).casefold()
    return re.sub(r'(?:使用|用|按|跟随)(?:所选|选中|指定)?(?:的)?(?:配乐|音乐)|卡点|踩点|关闭(?:视频)?原声|'
                  r'\b(?:beat sync|sync to (?:the )?music)\b', ' ', text)


def build_requested_movie(source, ids, music, args, *, planner=None, cancel=None, progress=lambda _: None):
    """Only an explicitly supplied planner may see candidate images."""
    _cancelled(cancel)
    request = args.get('prompt', '')
    seconds = args.get('seconds')
    orientation = args.get('orientation', 'keep')
    if 'prompt' in args:
        if not request.strip():
            raise ValueError(UNSUPPORTED)
        try:
            requested = movie_duration(request)
        except MovieIntentError:
            raise ValueError(UNSUPPORTED) from None
        if requested is not None:
            if seconds is not None and seconds != requested:
                raise ValueError(UNSUPPORTED)
            seconds = requested
        check_music_policy(request, music)
        if visual_request(request):
            check_visual_request(request)
            if planner is None:
                raise ValueError(NEEDS_VISUAL)
            prepared = prepare_visual_movie(source, ids, request, cancel=cancel, progress=progress,
                                            music_ids=music if music or MUSIC.search(request) else None)
            _cancelled(cancel)
            reply = planner(prepared, request, cancel)
            _cancelled(cancel)
            draft, _ = build_visual_movie_with_timing(prepared, reply)
            check_visual_result(request, draft, source=source)
            if ((seconds and draft.duration_frames != int(seconds * draft.fps))
                    or (orientation == 'portrait' and draft.height <= draft.width)
                    or (orientation == 'landscape' and draft.width <= draft.height)):
                raise ValueError(UNSUPPORTED)
            return draft
        # Accept only a constrained local vocabulary. Never swallow unsupported
        # operations such as adding subtitles, filters, transitions or effects.
        text = unicodedata.normalize('NFKC', request).casefold()
        if music:
            text = ordered_music_prompt(request)
        text = re.sub(r'拼接|自动剪辑?|一键成片|生成草稿|剪一条|选中(?:的)?(?:素材|视频)|'
                      r'\b(?:assemble|auto[ -]?edit|movie|draft)\b', ' ', text)
        try:
            intent = parse_movie_intent('剪 ' + text)
        except MovieIntentError:
            raise ValueError(UNSUPPORTED) from None
        if intent.captions or (intent.orientation != 'keep' and orientation not in ('keep', intent.orientation)):
            raise ValueError(UNSUPPORTED)
        if intent.orientation != 'keep':
            orientation = intent.orientation
    if music:
        draft = quick_soundtrack(source, ids, music[0], seconds, orientation, cancel, progress)
    else:
        draft = build_movie_draft(source, ids, seconds=seconds, orientation=orientation)
    if seconds is not None and draft.duration_frames != int(seconds * draft.fps):
        raise ValueError('The selected media cannot fill the requested duration. No changes were made.')
    return draft


def apply_reviewed_draft(editor, draft, window, notify):
    """A failed view refresh must not leave a rolled-back edit on screen."""
    touched = False
    dirty = getattr(window, 'dirty', None)

    def changed():
        nonlocal touched
        touched = True
        notify()

    try:
        editor.apply_movie_draft(draft, on_changed=changed)
    except Exception:
        if touched and dirty is not None and getattr(window, 'editor', None) is editor:
            window.dirty = dirty
            # Keep the UI invalidation epoch monotone. Never call the failed
            # notifier a second time or mask its exception with a redraw error.
            try:
                window.invalidate_preview_frame()
                window.refresh()
                window._update_timecode_label()
            except Exception:
                pass
        raise
