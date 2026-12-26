"""Visual candidate sampling, without speech extraction or provider calls."""
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import json
import re
from . import media_process as subprocess

from .asr import _cancelled
from .media import ffmpeg_binary
from .model import Clip, Project
from .movie_model_plan import (MAX_VISUAL_SAMPLES, Candidate, PlanInput, _fingerprint,
                               build_model_movie, check_movie_inputs, reviewed_sample_map)
from .quick_movie import _allocation, _ordered_video
from .source_overwrite import complete_source_frames

VISUAL_PACING = (
    'Select distinct shots in emotional story order. Use create_paced_edit_draft to choose a cadence: '
    'build makes shots progressively shorter, relaxed lengthens them and steady keeps an even rhythm. '
    'Select enough distinct shots for the short climax; do not substitute spoken highlights.')
MUSIC_SYNC = (
    'Choose at least two shots in story order. Use the last row of music_shot_limits '
    'whose first value is at most your seconds. Its second value is the maximum number '
    'of shots one soundtrack could fit; choose fewer when ranges are short. '
    'CutCat validates spacing and syncs cuts to detected beats locally.')

VISUAL_INTENT = re.compile(
    r'情绪漫剪|情緒漫剪|漫剪|动漫混剪|動漫混剪|按(?:画面|畫面|镜头|鏡頭)|挑(?:表情|眼神|动作|動作)|'
    r'(?:anime|visual|cinematic|emotional)\s+montage|visual highlights',re.I)

def requires_visual_movie(request):
    return bool(VISUAL_INTENT.search(request))


@dataclass(frozen=True, repr=False)
class VisualMovie:
    plan: PlanInput
    images: tuple[bytes,...] = field(repr=False)
    music: tuple = field(default=(), repr=False)
    images_per_candidate: int = 2
    sample_frames: tuple[int, ...] = ()
    measured_sources: tuple = field(default=(), repr=False)


def _capture(item, at, cancel):
    _cancelled(cancel)
    try:
        proc = subprocess.run(
            [ffmpeg_binary(),'-v','error','-nostdin','-protocol_whitelist','file,pipe',
             '-ss',f'{float(at):.6f}','-i',item.path,'-map','0:v:0','-an',
             '-frames:v','1','-vf','scale=320:192:force_original_aspect_ratio=decrease:force_divisible_by=2',
             '-threads','1','-c:v','mjpeg','-q:v','6','-f','image2pipe','pipe:1'],
            capture_output=True,timeout=16,check=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        raise ValueError('Could not extract candidate pictures. Check that the videos play locally.') from None
    _cancelled(cancel)
    if not proc.stdout.startswith(b'\xff\xd8') or not proc.stdout.endswith(b'\xff\xd9') or len(proc.stdout)>128*1024:
        raise ValueError('Could not extract candidate pictures. Check that the videos play locally.')
    return proc.stdout


def _shot_windows(project, item, index, last, cancel):
    from .scene_detect import detect_clip_scene_cuts

    fps = project.fps
    width = max(1, int(36*fps))
    minimum = max(2, round(.22*fps))
    flash = max(1, int(.12*fps))
    windows = [(0,last)] if last <= 3*width else [
        (left,left+width) for left in (0, (last-width)//2, last-width)]
    spans = []
    found = False
    for left,right in windows:
        _cancelled(cancel)
        try:
            sample = Clip('scan',item.id,project.video_tracks[0],left,left,right-left)
            cuts = detect_clip_scene_cuts(project,sample,threshold=.27,min_shot_seconds=.001,
                                          max_cuts=360,timeout=20,cancel=cancel,local_only=True).cut_frames
        except (OSError, RuntimeError):
            _cancelled(cancel)
            return ()
        # Two transitions inside a short flash are not two usable shots.
        stable = []
        i = 0
        while i<len(cuts):
            if i+1<len(cuts) and cuts[i+1]-cuts[i]<=flash:
                i += 2
                continue
            if cuts[i]-(stable[-1] if stable else left)>=minimum and right-cuts[i]>=minimum:
                stable.append(cuts[i])
            i += 1
        found |= bool(stable)
        for a,b in zip((left,*stable),(*stable,right)):
            length=min(b-a,max(1,round(6*fps)))
            start=a+(b-a-length)//2
            spans.append((index,start,start+length))
    return tuple(spans) if found else ()


def _even_subset(items, count):
    if len(items)<=count:
        return items
    # Include both ends and preserve the density of short shots in busy parts.
    return [items[i*(len(items)-1)//(count-1)] for i in range(count)] if count>1 else items[:1]


def prepare_visual_movie(source, media_ids, request, *, cancel, progress, music_ids=None, rhythm=None):
    if not isinstance(request,str) or not 1 <= len(request.strip()) <= 420:
        raise ValueError('Enter a short editing request (1–420 characters).')
    if not 1 <= len(media_ids) <= 8:
        raise ValueError('For model editing, choose up to 8 videos.')
    media = _ordered_video(source,media_ids)
    project = Project(width=source.width,height=source.height,fps_num=source.fps_num,
                      fps_den=source.fps_den,media=media)
    project.validate()
    music = ()
    sources = ()
    if rhythm is not None:
        from .movie_rhythm import snapshot, check_sources, PICK
        if not music_ids or len(music_ids) != 1:
            raise ValueError(PICK)
    if music_ids is not None:
        from .movie_music import NoReliableBeatError, prepare_music
        standalone = tuple(m for m in source.media if m.has_audio and not m.has_video)
        explicit = tuple(m for m in standalone if m.id in music_ids)
        if len(explicit) > 1:
            raise ValueError('Several audio files are imported. Select one imported audio file as the soundtrack and try again.')
        if not set(music_ids) <= set(media_ids) | {m.id for m in explicit}:
            raise ValueError('The source project changed. Generate the draft again from the current project.')
        if rhythm is not None:
            if len(explicit) != 1:
                raise ValueError(PICK)
            sources = snapshot([*media, *explicit])
        fallback = () if explicit else standalone
        first_budget = .15 if len(fallback) == 1 else .30
        try:
            music = prepare_music(project,media_ids,explicit,cancel=cancel,
                                  progress=lambda val:progress(first_budget*val),
                                  **({'rhythm': rhythm} if rhythm is not None else {}))
        except NoReliableBeatError:
            # Keep the explicit choice (even if it has no clear beat), and
            # prefer usable embedded music before inferring a soundtrack.
            if not fallback:
                raise
            if len(fallback) != 1:
                raise ValueError('Several audio files are imported. Select one imported audio file as the soundtrack and try again.') from None
            music = prepare_music(project,media_ids,fallback,cancel=cancel,
                                  progress=lambda val:progress(.15+.15*val))
        base_progress = progress
        progress = lambda val:base_progress(.30+.70*val)
    fps = project.fps
    fingerprints = _fingerprint(media)
    slots = 12 // len(media)
    full_width = max(1,int(4*fps))
    grouped = []
    any_shots = False
    for index, item in enumerate(media):
        last = complete_source_frames(item,fps)
        if last < 1:
            raise ValueError('A selected video is too short for one complete project frame.')
        n = min(slots,max(1,last//full_width))
        if not Path(item.path).is_absolute():
            raise ValueError('Could not extract candidate pictures. Check that the videos play locally.')
        shots = _shot_windows(project,item,index,last,cancel)
        if shots:
            any_shots = True
            grouped.append(list(shots))
            continue
        ranges = []
        for i in range(n):
            left,right = last*i//n,last*(i+1)//n
            width = min(full_width,right-left)
            start = (left+right-width)//2
            end = start+width
            ranges.append((index,start,end))
        grouped.append(ranges)
    if any_shots:
        caps = [len(ranges) for ranges in grouped]
        counts = _allocation(caps,min(sum(caps),MAX_VISUAL_SAMPLES))
        spans = [shot for ranges,count in zip(grouped,counts) for shot in _even_subset(ranges,count)]
    else:
        spans = [shot for ranges in grouped for shot in ranges]
    # Keep the wide shot search for dense edits, but show temporal evidence
    # when all candidates fit in paired samples within the existing image cap.
    per = 2 if len(spans) <= 20 else 1

    def sample_images(count, low, high):
        images, sample_frames = [], []
        encoded_size = 0
        for done, (index, start, end) in enumerate(spans, 1):
            width = end - start
            positions = ((start + width // 2,) if count == 1 else
                         (start + width // 4, min(end - 1, start + 3 * width // 4)))
            for pos in positions:
                image = _capture(media[index], pos / fps, cancel)
                encoded_size += len(image)
                if encoded_size > 1536 * 1024:
                    return None
                images.append(image)
                sample_frames.append(pos)
            progress(low + (high - low) * done / len(spans))
        return tuple(images), tuple(sample_frames)

    samples = sample_images(per, .35, .83)
    if samples is None and per == 2 and any_shots:
        per = 1
        samples = sample_images(per, .83, .98)
    if samples is None:
        raise ValueError('Too many candidate pictures. Choose fewer videos.')
    images, sample_frames = samples
    rows = [Candidate(number, index, start, end, '')
            for number, (index, start, end) in enumerate(spans, 1)]
    details = {'request': request.strip(), 'fps': [project.fps_num, project.fps_den],
               'candidates': [[c.number, c.source+1, c.start, c.end] for c in rows],
               'images_per_candidate': per,
               'sample_frames': list(sample_frames)}
    if len(rows)>=3:
        details['pacing'] = VISUAL_PACING
    if music:
        from .movie_music import music_shot_limits
        details['music_shot_limits'] = music_shot_limits(music, fps, len(rows))
        details['music_sync'] = MUSIC_SYNC
        if rhythm is not None:
            from .movie_rhythm_evidence import evidence
            check_sources(sources)
            details['rhythm_evidence'] = evidence(music[0], fps, images, sample_frames, tuple(rows), per)
    prompt = (
        'Design an emotional montage based only on the sampled images. No whole video or audio is available. '
        'Candidate rows are [id, anonymous source number, start frame, exclusive end frame]. '
        'Images are in exact row order. Each candidate has the same number of images; sample_frames lists the '
        'source frame of each image in attachment order. Where there are pairs, compare the earlier and later view. '
        'Compare composition, expressions and visual contrasts, '
        'choose and order clips to build a coherent emotional arc matching the request. Do not invent footage or infer dialogue. '
        'Return only JSON: {"segments":[1,2],"seconds":45,"orientation":"keep","captions":false}. '
        'Select existing unique IDs and decide the optimal total duration (seconds) based on the visual arc and pacing unless the request specifies a length. '
        'Set orientation keep, portrait or landscape as requested, seconds integer 1 to 3600. Set captions false; '
        'Do not invent a track or subtitles. If nothing fits, return {"unsupported":true}.\n'
        + json.dumps(details,ensure_ascii=False,separators=(',',':')))
    plan = PlanInput(project,tuple(rows),fingerprints,prompt)
    check_movie_inputs(plan)
    progress(1.0)
    return VisualMovie(plan,images,music,per,sample_frames,sources)


def build_visual_movie(prepared, reply, *, allow_short_soundtrack=False):
    draft, _ = build_visual_movie_with_timing(
        prepared, reply, allow_short_soundtrack=allow_short_soundtrack)
    return draft


def build_visual_movie_with_timing(prepared, reply, *, allow_short_soundtrack=False, cancel=None):
    """Return the editable draft and the validated timing budget, when used."""
    pulse = None
    planned_frames = None
    def timing(lengths,budget,fps,pace):
        from .movie_music import fit_music, paced_lengths
        nonlocal pulse, planned_frames
        planned_frames = budget
        if not prepared.music:
            return paced_lengths(lengths,min(sum(lengths),budget),pace)
        pulse, frames = fit_music(prepared.music,lengths,budget,fps,pace=pace,
                                  allow_short_soundtrack=allow_short_soundtrack, cancel=cancel)
        if prepared.measured_sources and sum(frames) != budget:
            from .movie_rhythm import LENGTH
            raise ValueError(LENGTH)
        return frames
    reviewed = {}
    if prepared.sample_frames and len(prepared.sample_frames) == len(prepared.images):
        rows = [(row.number, row.source + 1, row.start, row.end) for row in prepared.plan.candidates]
        reviewed = reviewed_sample_map(rows, prepared.sample_frames, prepared.images_per_candidate)
    draft = build_model_movie(prepared.plan, reply, trim_visual=True, visual_sample_frames=reviewed,
                              visual_timing=timing if prepared.music or len(prepared.plan.candidates)>=3 else None)
    if pulse is not None:
        attach_soundtrack(draft, pulse)
    if prepared.measured_sources:
        from .movie_rhythm import check_sources, FAILED
        if pulse is None or pulse.evidence is None:
            raise ValueError(FAILED)
        check_sources(prepared.measured_sources)
        draft._measured_sources = prepared.measured_sources
    if draft.captions:
        raise ValueError('The model returned an invalid edit plan.')
    return draft, planned_frames


def attach_soundtrack(draft, pulse):
    """Install the verified soundtrack and its beats on a detached picture edit."""
    from copy import deepcopy
    from uuid import uuid4
    from .model import Clip
    if _fingerprint([pulse.media])[0] != pulse.fingerprint:
        raise ValueError('A video changed or is unavailable. Import it again.')
    if all(m.id != pulse.media.id for m in draft.media):
        draft.media.append(deepcopy(pulse.media))
    end = draft.duration_frames
    for clip in draft.clips:
        clip.source_audio_enabled = False
    soundtrack = Clip('model-movie-music',pulse.media.id,draft.audio_tracks[0],0,0,end)
    draft.clips.append(soundtrack)
    from .timeline_markers import TimelineMarker
    local_bpm = {p: bpm for p, _, bpm in pulse.evidence['events']} if pulse.evidence else {}
    def label(pos):
        if pulse.evidence:
            bpm = local_bpm[pos]
            return 'auto-beat · impact' + (f' · ~{bpm:.1f} BPM' if bpm is not None else '')
        return f'auto-beat · {pulse.bpm:.0f} BPM'
    draft.timeline_markers = [
        TimelineMarker(uuid4().hex,f'Beat {i}',label(pos),'cyan',pos,None,soundtrack_clip_id=soundtrack.id)
        for i,(pos,_) in enumerate(((f,s) for f,s in pulse.beats if 0<=f<end),1)
    ]
    draft.validate()
