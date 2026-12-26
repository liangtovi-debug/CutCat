"""Editorial Clip Logging (Favorite / Reject / Star Rating) & One-Click Auto Rough-Cut Story Assembly."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from uuid import uuid4

from .model import Clip
from .video_transition import VideoTransition


VALID_FLAGS = ('favorite', 'neutral', 'reject')
SORT_MODES: tuple[tuple[str, str], ...] = (
    ('name', 'Natural Filename Order'),
    ('duration_asc', 'Shortest Clips First'),
    ('duration_desc', 'Longest Clips First'),
    ('mtime', 'Capture Time (Oldest -> Newest)'),
)


@dataclass(frozen=True)
class MediaRating:
    flag: str = 'neutral'  # 'favorite' | 'neutral' | 'reject'
    stars: int = 0         # 0..5
    note: str = ''


def default_ratings_path() -> Path:
    root = Path.home() / '.cutcat'
    root.mkdir(parents=True, exist_ok=True)
    return root / 'media_ratings.json'


def load_media_ratings(ratings_path: str | Path | None = None) -> dict[str, MediaRating]:
    path = Path(ratings_path).expanduser() if ratings_path else default_ratings_path()
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        out: dict[str, MediaRating] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                flag = v.get('flag', 'neutral')
                if flag not in VALID_FLAGS:
                    flag = 'neutral'
                stars = max(0, min(5, int(v.get('stars', 0))))
                out[str(k)] = MediaRating(flag=flag, stars=stars, note=str(v.get('note', '')))
        return out
    except Exception:
        return {}


def set_media_rating(
    media_path: str | Path,
    *,
    flag: str = 'neutral',
    stars: int = 0,
    note: str = '',
    ratings_path: str | Path | None = None,
) -> MediaRating:
    """Persist Favorite/Reject flag & 0..5 star rating for a media file without altering source media."""
    if flag not in VALID_FLAGS:
        raise ValueError('Rating flag must be favorite, neutral or reject.')
    rating = MediaRating(flag=flag, stars=max(0, min(5, int(stars))), note=str(note).strip())
    path = Path(ratings_path).expanduser() if ratings_path else default_ratings_path()
    data = load_media_ratings(path)
    key = str(Path(media_path).expanduser().resolve())
    data[key] = rating
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: asdict(v) for k, v in data.items()}, ensure_ascii=False, indent=2), encoding='utf-8')
    return rating


def get_media_rating(media_path: str | Path, ratings_path: str | Path | None = None) -> MediaRating:
    key = str(Path(media_path).expanduser().resolve())
    return load_media_ratings(ratings_path).get(key, MediaRating())


def _natural_key(name: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', name)]


def assemble_rough_cut(
    editor,
    *,
    filter_mode: str = 'exclude_rejects',  # 'all' | 'exclude_rejects' | 'favorites_only'
    sort_mode: str = 'name',               # 'name' | 'duration_asc' | 'duration_desc' | 'mtime'
    trim_head_sec: float = 0.0,
    trim_tail_sec: float = 0.0,
    max_clip_sec: float = 0.0,
    crossfade_frames: int = 0,
    replace_v1: bool = False,
    ratings_path: str | Path | None = None,
) -> int:
    """Auto-assemble filtered & sorted video clips onto V1 with head/tail trim & optional dissolves in 1 Undo."""
    ratings = load_media_ratings(ratings_path)
    candidates = [m for m in editor.project.media if m.has_video and not getattr(m, 'compound_id', '')]

    picked = []
    for m in candidates:
        key = str(Path(m.path).expanduser().resolve()) if Path(m.path).expanduser().exists() else m.path
        r = ratings.get(key, MediaRating())
        if filter_mode == 'favorites_only' and r.flag != 'favorite':
            continue
        if filter_mode == 'exclude_rejects' and r.flag == 'reject':
            continue
        picked.append(m)

    if not picked:
        raise ValueError('No matching video clips available for rough-cut assembly.')

    if sort_mode == 'duration_asc':
        picked.sort(key=lambda m: (float(m.duration), _natural_key(m.name)))
    elif sort_mode == 'duration_desc':
        picked.sort(key=lambda m: (-float(m.duration), _natural_key(m.name)))
    elif sort_mode == 'mtime':
        picked.sort(key=lambda m: (Path(m.path).stat().st_mtime if Path(m.path).is_file() else 0.0, _natural_key(m.name)))
    else:
        picked.sort(key=lambda m: _natural_key(m.name))

    fps_f = float(editor.project.fps) if float(editor.project.fps) > 0 else 30.0
    head_f = max(0, int(round(max(0.0, float(trim_head_sec)) * fps_f)))
    tail_f = max(0, int(round(max(0.0, float(trim_tail_sec)) * fps_f)))
    cap_f = max(0, int(round(max(0.0, float(max_clip_sec)) * fps_f)))
    xf_f = max(0, min(60, int(crossfade_frames)))

    def _assemble():
        if replace_v1:
            editor.project.clips[:] = [c for c in editor.project.clips if c.track != 0]
            cursor = 0
        else:
            cursor = max((c.end for c in editor.project.clips if c.track == 0), default=0)
        added: list[Clip] = []
        handle_f = (xf_f + 1) // 2 + 1 if xf_f > 0 else 0
        for idx, m in enumerate(picked):
            total_f = max(1, int(round(float(m.duration) * fps_f)))
            need_head = max(head_f, handle_f if idx > 0 else 0)
            need_tail = max(tail_f, handle_f if idx < len(picked) - 1 else 0)
            if total_f <= need_head + need_tail + 2:
                s_in = min(head_f, max(0, total_f - 2))
                usable = max(1, total_f - s_in - tail_f)
            else:
                s_in = need_head
                usable = max(1, total_f - s_in - need_tail)
            if cap_f > 0:
                usable = min(usable, cap_f)
            clip = Clip(id=uuid4().hex, media_id=m.id, track=0, start=cursor, source_in=s_in, duration=usable)
            editor.project.clips.append(clip)
            added.append(clip)
            cursor += usable

        if xf_f > 0 and len(added) >= 2:
            from .video_transition import plan_video_transition
            for left_c, right_c in zip(added, added[1:]):
                safe_xf = min(xf_f, left_c.duration // 2, right_c.duration // 2)
                if safe_xf >= 2:
                    cand = VideoTransition(uuid4().hex, left_c.id, right_c.id, safe_xf, kind='cross_dissolve')
                    try:
                        plan_video_transition(editor.project, cand)
                        editor.project.video_transitions.append(cand)
                    except ValueError:
                        pass
        return len(added)

    return editor._commit(_assemble)
