"""Smart SFX Auto-Matcher: automatically places bundled CC0 whoosh/pop/riser SFX on cuts & transitions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .media import probe
from .sound_library import builtin_sounds, extended_builtin_sounds


def _all_builtin_sounds():
    out = list(builtin_sounds())
    try:
        out.extend(extended_builtin_sounds())
    except Exception:
        pass
    return out


@dataclass(frozen=True)
class AutoSfxPlacement:
    frame: int
    reason: str
    sound_id: str
    sound_name: str
    sound_path: str
    gain_db: float = -6.0


def _pick_sound(sounds, keywords: tuple[str, ...]):
    for kw in keywords:
        for s in sounds:
            blob = f'{s.id} {s.name_en} {s.name_zh} {s.category} {" ".join(getattr(s, "tags", ()))}'.lower()
            if kw in blob and Path(s.path).is_file():
                return s
    return next((s for s in sounds if Path(s.path).is_file()), None)


def plan_auto_sfx_placements(project, *, max_placements: int = 24) -> list[AutoSfxPlacement]:
    """Analyze timeline transitions, cuts & caption pops and propose matching CC0 SFX placements."""
    sounds = _all_builtin_sounds()
    if not sounds:
        return []
    whoosh = _pick_sound(sounds, ('whoosh', 'swoosh', 'whip', 'swish', 'transition'))
    impact = _pick_sound(sounds, ('impact', 'hit', 'boom', 'thud', 'bass'))
    pop = _pick_sound(sounds, ('pop', 'click', 'ding', 'chime', 'ui', 'bell'))
    riser = _pick_sound(sounds, ('riser', 'sweep', 'build', 'up'))

    placements: list[AutoSfxPlacement] = []
    used_frames: set[int] = set()
    fps = max(1, int(round(float(project.fps))))

    def add_if_clear(frame: int, reason: str, snd, gain_db: float):
        if snd is None or len(placements) >= max_placements:
            return
        f = max(0, int(frame))
        if any(abs(f - existing) < max(6, fps // 2) for existing in used_frames):
            return
        used_frames.add(f)
        placements.append(AutoSfxPlacement(f, reason, snd.id, snd.name_en, str(snd.path), gain_db))

    # 1) Video transitions -> whoosh / riser centered on cut
    clips_by_id = {c.id: c for c in project.clips}
    for tr_item in getattr(project, 'video_transitions', ()):
        lc = clips_by_id.get(tr_item.left_clip_id)
        if lc is not None:
            chosen = riser if 'zoom' in tr_item.kind or 'flash' in tr_item.kind else whoosh
            add_if_clear(lc.end - max(2, tr_item.duration_frames // 2), f'Transition ({tr_item.kind})', chosen or impact, -6.0)

    # 2) Hard cuts on primary video track V1 -> subtle whoosh / impact
    v1_clips = sorted((c for c in project.clips if c.track == project.video_tracks[0]), key=lambda c: c.start)
    for left, right in zip(v1_clips, v1_clips[1:]):
        if left.end == right.start:
            add_if_clear(left.end - 2, 'Video cut', whoosh or impact, -8.0)

    # 3) Caption/Title entrances -> soft UI pop
    for cap in sorted(getattr(project, 'captions', ()), key=lambda c: c.start):
        add_if_clear(cap.start, 'Title / caption entrance', pop or whoosh, -10.0)

    return sorted(placements, key=lambda x: x.frame)


def apply_auto_sfx_to_editor(editor, placements: list[AutoSfxPlacement]) -> int:
    """Import and place proposed SFX clips on a dedicated audio track in a single Undo step."""
    if not placements:
        return 0
    probed_cache: dict[str, object] = {}
    for pl in placements:
        if pl.sound_path not in probed_cache and Path(pl.sound_path).is_file():
            probed_cache[pl.sound_path] = probe(pl.sound_path)

    def change():
        # Prefer an empty audio track, else add a fresh SFX track
        used_tracks = {c.track for c in editor.project.clips}
        free_track = next((t for t in editor.project.audio_tracks if t not in used_tracks), None)
        if free_track is None:
            free_track = max(editor.project.all_tracks) + 1
            editor.project.audio_tracks.append(free_track)
        media_ids: dict[str, str] = {}
        inserted = 0
        last_end = -1
        for pl in sorted(placements, key=lambda item: item.frame):
            m = probed_cache.get(pl.sound_path)
            if m is None:
                continue
            mid = media_ids.get(pl.sound_path)
            if mid is None:
                existing = next((item for item in editor.project.media if item.path == m.path), None)
                if existing is not None:
                    mid = existing.id
                else:
                    editor.project.media.append(m)
                    mid = m.id
                media_ids[pl.sound_path] = mid
            start_f = max(pl.frame, last_end)
            m_obj = next(item for item in editor.project.media if item.id == mid)
            dur_f = max(1, min(editor.project.media_frames(m_obj), int(round(float(editor.project.fps) * 2.0))))
            from .model import Clip
            from uuid import uuid4
            clip = Clip(id=uuid4().hex, media_id=mid, track=free_track, start=start_f, source_in=0, duration=dur_f, gain_db=pl.gain_db)
            editor.project.clips.append(clip)
            last_end = clip.end
            inserted += 1
        return inserted

    return editor._commit(change)
