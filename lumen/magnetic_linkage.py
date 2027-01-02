"""Magnetic Main-Track (V1) Ripple & Cross-Track Parent-Anchor Attachment Solver.

Uses our native Rust ``cc_rust_solve_magnetic_attachments`` solver (``cutcat_rust_core.dll``)
so deleting, ripple-trimming, gap-closing, or reordering clips on the main video track (V1)
keeps attached B-roll (V2+), captions, stickers (overlays), FX clips, and SFX (A1+) cleanly
locked to their parent V1 scene with zero overlaps in a single Undo step.
"""
from __future__ import annotations

from dataclasses import replace

from .rust_core import rust_solve_magnetic_attachments


def _collect_secondary_items(project, main_track: int):
    """Gather all secondary-lane timeline items with deterministic integer lane IDs."""
    records = []  # (kind, obj, lane_id, start, duration, is_locked)
    for clip in project.clips:
        if clip.track == main_track:
            continue
        locked = project.is_track_edit_locked(clip.track)
        records.append(('clip', clip, 1000 + int(clip.track), int(clip.start), max(1, int(clip.duration)), locked))
    for cap in project.captions:
        records.append(('caption', cap, 2000 + int(cap.layer), int(cap.start), max(1, int(cap.duration)), False))
    for ov in project.overlays:
        records.append(('overlay', ov, 3000 + int(ov.z_order), int(ov.start), max(1, int(ov.duration)), False))
    for fx in getattr(project, 'effect_clips', ()):
        records.append(('effect', fx, 4000 + int(fx.track), int(fx.start), max(1, int(fx.duration)), False))
    return records


def apply_magnetic_attachment_shifts(project, main_track: int, main_changes: list[tuple[int, int, int, int]]) -> int:
    """Mutate ``project`` in-place (inside an Editor transaction) to shift anchored secondary items."""
    if not main_changes:
        return 0
    records = _collect_secondary_items(project, main_track)
    if not records:
        return 0
    spans = [(lane, start, dur, locked) for _, _, lane, start, dur, locked in records]
    new_starts = rust_solve_magnetic_attachments(main_changes, spans)

    moved = 0
    new_captions = list(project.captions)
    cap_index = {c.id: idx for idx, c in enumerate(new_captions)}
    new_overlays = list(project.overlays)
    ov_index = {o.id: idx for idx, o in enumerate(new_overlays)}
    new_fx = list(getattr(project, 'effect_clips', ()))
    fx_index = {f.id: idx for idx, f in enumerate(new_fx)}

    for (kind, obj, _lane, old_start, _dur, locked), new_start in zip(records, new_starts):
        if locked or new_start == old_start:
            continue
        moved += 1
        if kind == 'clip':
            obj.start = int(new_start)
        elif kind == 'caption':
            idx = cap_index[obj.id]
            new_captions[idx] = replace(obj, start=int(new_start))
        elif kind == 'overlay':
            idx = ov_index[obj.id]
            new_overlays[idx] = replace(obj, start=int(new_start))
        elif kind == 'effect':
            idx = fx_index[obj.id]
            new_fx[idx] = replace(obj, start=int(new_start))

    project.captions = new_captions
    project.overlays = new_overlays
    project.effect_clips = new_fx
    return moved
