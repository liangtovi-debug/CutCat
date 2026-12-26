"""Render-in-Place Clip Pre-Render Cache & Sequence / Version Snapshot Diff Inspector."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any
from uuid import uuid4

from .audio_fx_rack import AudioFxRack
from .beauty import BeautySettings
from .cinema_optics import CinemaOpticsSettings
from .clip_composite import ClipComposite
from .clip_mask import ClipMask, SpatialKeySettings
from .clip_transform import ClipTransform
from .media import probe
from .model import Clip, Grade, Media, Project
from .render import RenderEngine
from .restoration_settings import RestorationSettings
from .stabilization_settings import StabilizationSettings
from .timing import ClipTimeMap


@dataclass(frozen=True)
class RenderInPlaceResult:
    clip_id: str
    rendered_path: Path
    new_media_id: str
    duration_frames: int


def render_clip_in_place(
    editor,
    clip_id: str,
    output_dir: str | Path,
    *,
    profile: str = 'h264_8bit',
    cancel=None,
    progress=None,
) -> RenderInPlaceResult:
    """Pre-render a heavy graded/VFX clip into a clean intermediate file and swap it in 1 Undo.

    Original source media remains untouched in the media bin. All heavy per-frame effects
    (grade, beauty, optics, masks, spatial key, restoration, transform, audio DSP) are baked
    into the intermediate file so timeline scrubbing stays instant.
    """
    project = editor.project
    clip = next((c for c in project.clips if c.id == clip_id), None)
    if clip is None:
        raise ValueError('Selected clip not found on timeline.')
    media = next((m for m in project.media if m.id == clip.media_id), None)
    if media is None:
        raise ValueError('Source media for clip is missing.')

    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = '.mov' if profile == 'prores_10bit' else '.mp4'
    stem = Path(media.name).stem[:32] or 'clip'
    out_path = out_dir / f'{stem}_rip_{uuid4().hex[:8]}{ext}'

    # Build isolated single-clip sub-project starting at frame 0 preserving exact project specs
    sub = Project(
        name=f'{project.name} (Render-in-Place)',
        width=project.width,
        height=project.height,
        fps_num=project.fps_num,
        fps_den=project.fps_den,
    )
    sub.media.append(deepcopy(media))
    solo_clip = deepcopy(clip)
    solo_clip.id = uuid4().hex
    solo_clip.track = 0
    solo_clip.start = 0
    solo_clip.enabled = True
    sub.clips.append(solo_clip)

    engine = RenderEngine()
    try:
        engine.render(
            sub,
            out_path,
            progress=progress,
            cancel=cancel,
            preview=False,
            export_profile=profile,
        )
    finally:
        engine.close()

    probed = probe(out_path)
    baked_media = replace(
        probed,
        path=str(out_path.resolve()),
        name=f'{Path(media.name).stem} [Rendered]{ext}',
    )

    def _swap():
        live_clip = editor._clip(clip_id)
        editor.project.media.append(deepcopy(baked_media))
        live_clip.media_id = baked_media.id
        editor._set_clip_timing(live_clip, ClipTimeMap(Fraction(0), Fraction(live_clip.duration), Fraction(1)))
        live_clip.grade = Grade()
        live_clip.beauty = BeautySettings()
        live_clip.optics = CinemaOpticsSettings()
        live_clip.mask = ClipMask()
        live_clip.spatial_key = SpatialKeySettings()
        live_clip.transform = ClipTransform()
        live_clip.composite = ClipComposite()
        live_clip.restoration = RestorationSettings()
        live_clip.stabilization = StabilizationSettings()
        live_clip.effects = []
        live_clip.motion_keyframes = []
        live_clip.audio_fx_rack = AudioFxRack()
        live_clip.audio_gain_keyframes = []
        live_clip.motion_blur_shutter = 0.0
        return live_clip

    editor._commit(_swap)
    return RenderInPlaceResult(
        clip_id=clip_id,
        rendered_path=out_path,
        new_media_id=baked_media.id,
        duration_frames=clip.duration,
    )


@dataclass(frozen=True)
class TimelineDiffEntry:
    category: str   # 'added_clip' | 'removed_clip' | 'moved_clip' | 'modified_clip' | 'caption_change' | 'meta'
    target_id: str
    detail: str


@dataclass(frozen=True)
class TimelineDiffReport:
    label_a: str
    label_b: str
    duration_delta_frames: int
    duration_delta_sec: float
    clip_count_a: int
    clip_count_b: int
    caption_count_a: int
    caption_count_b: int
    entries: tuple[TimelineDiffEntry, ...] = field(default_factory=tuple)

    @property
    def has_changes(self) -> bool:
        return bool(self.entries) or self.duration_delta_frames != 0

    def format_summary(self) -> str:
        lines = [
            f'Diff: [{self.label_a}] -> [{self.label_b}]',
            f'Duration delta: {self.duration_delta_frames:+d} frames ({self.duration_delta_sec:+.2f}s)',
            f'Clips: {self.clip_count_a} -> {self.clip_count_b} | Captions: {self.caption_count_a} -> {self.caption_count_b}',
        ]
        if not self.entries:
            lines.append('No clip or caption differences detected.')
        else:
            for item in self.entries:
                lines.append(f'• [{item.category}] {item.detail}')
        return '\n'.join(lines)


def _as_project_dict(state: Project | dict[str, Any]) -> dict[str, Any]:
    if isinstance(state, Project):
        return state.to_dict()
    if isinstance(state, dict):
        return state
    raise ValueError('Timeline state must be a Project or serialized project dictionary.')


def _fps_float(data: dict[str, Any]) -> float:
    num = data.get('fps_num')
    den = data.get('fps_den')
    if isinstance(num, (int, float)) and isinstance(den, (int, float)) and num > 0 and den > 0:
        return float(num) / float(den)
    raw = data.get('fps', 30)
    if isinstance(raw, (int, float)) and raw > 0:
        return float(raw)
    if isinstance(raw, list) and len(raw) == 2 and raw[1]:
        return float(raw[0]) / float(raw[1])
    if isinstance(raw, str) and '/' in raw:
        n, d = raw.split('/', 1)
        return float(n) / max(1.0, float(d))
    return 30.0


def _total_frames(data: dict[str, Any]) -> int:
    end = 0
    for c in data.get('clips', []):
        end = max(end, int(c.get('start', 0)) + int(c.get('duration', 0)))
    for cap in data.get('captions', []):
        end = max(end, int(cap.get('start', 0)) + int(cap.get('duration', 0)))
    return end


def diff_timeline_states(
    state_a: Project | dict[str, Any],
    state_b: Project | dict[str, Any],
    *,
    label_a: str = 'Baseline',
    label_b: str = 'Current',
) -> TimelineDiffReport:
    """Compare two sequences or version snapshots and return structured editorial differences."""
    da = _as_project_dict(state_a)
    db = _as_project_dict(state_b)
    fps = _fps_float(db) or _fps_float(da) or 30.0
    dur_a = _total_frames(da)
    dur_b = _total_frames(db)

    media_a = {m['id']: m.get('name', m['id']) for m in da.get('media', [])}
    media_b = {m['id']: m.get('name', m['id']) for m in db.get('media', [])}
    clips_a = {c['id']: c for c in da.get('clips', [])}
    clips_b = {c['id']: c for c in db.get('clips', [])}
    entries: list[TimelineDiffEntry] = []

    if (da.get('width'), da.get('height')) != (db.get('width'), db.get('height')):
        entries.append(TimelineDiffEntry(
            'meta', 'canvas',
            f"Resolution changed: {da.get('width')}x{da.get('height')} -> {db.get('width')}x{db.get('height')}",
        ))

    for cid, c in clips_b.items():
        if cid not in clips_a:
            name = media_b.get(c.get('media_id', ''), cid[:8])
            entries.append(TimelineDiffEntry(
                'added_clip', cid,
                f"Added '{name}' on T{c.get('track', 0)} at f{c.get('start', 0)} ({c.get('duration', 0)}f)",
            ))

    for cid, c in clips_a.items():
        if cid not in clips_b:
            name = media_a.get(c.get('media_id', ''), cid[:8])
            entries.append(TimelineDiffEntry(
                'removed_clip', cid,
                f"Removed '{name}' from T{c.get('track', 0)} at f{c.get('start', 0)}",
            ))

    for cid in sorted(set(clips_a) & set(clips_b)):
        ca, cb = clips_a[cid], clips_b[cid]
        name = media_b.get(cb.get('media_id', ''), cid[:8])
        if (ca.get('track'), ca.get('start'), ca.get('duration')) != (cb.get('track'), cb.get('start'), cb.get('duration')):
            entries.append(TimelineDiffEntry(
                'moved_clip', cid,
                f"Moved/Trimmed '{name}': T{ca.get('track')} f{ca.get('start')}+{ca.get('duration')} -> T{cb.get('track')} f{cb.get('start')}+{cb.get('duration')}",
            ))
        changed_fields: list[str] = []
        for field_name in ('grade', 'effects', 'beauty', 'optics', 'mask', 'transform', 'composite', 'audio_fx_rack', 'enabled', 'color_label', 'gain_db'):
            if ca.get(field_name) != cb.get(field_name):
                changed_fields.append(field_name)
        if changed_fields:
            entries.append(TimelineDiffEntry(
                'modified_clip', cid,
                f"Modified '{name}': {', '.join(changed_fields)}",
            ))

    caps_a = {c['id']: c for c in da.get('captions', [])}
    caps_b = {c['id']: c for c in db.get('captions', [])}
    for cap_id, cap in caps_b.items():
        if cap_id not in caps_a:
            entries.append(TimelineDiffEntry('caption_change', cap_id, f"Added caption: \"{str(cap.get('text', ''))[:40]}\""))
        elif caps_a[cap_id].get('text') != cap.get('text') or caps_a[cap_id].get('start') != cap.get('start'):
            entries.append(TimelineDiffEntry('caption_change', cap_id, f"Edited caption: \"{str(cap.get('text', ''))[:40]}\""))
    for cap_id, cap in caps_a.items():
        if cap_id not in caps_b:
            entries.append(TimelineDiffEntry('caption_change', cap_id, f"Removed caption: \"{str(cap.get('text', ''))[:40]}\""))

    delta_f = dur_b - dur_a
    return TimelineDiffReport(
        label_a=label_a,
        label_b=label_b,
        duration_delta_frames=delta_f,
        duration_delta_sec=delta_f / fps,
        clip_count_a=len(clips_a),
        clip_count_b=len(clips_b),
        caption_count_a=len(caps_a),
        caption_count_b=len(caps_b),
        entries=tuple(entries),
    )
