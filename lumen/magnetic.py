"""Opt-in V1 reorder with connected clips. Rendering and stable IDs stay unchanged."""
from copy import deepcopy


def reorder(project, anchor_id, delta):
    """Create a detached proposal. Refuse to tear an item across two shots."""
    primary = project.video_tracks[0]
    sequence = sorted((c for c in project.clips if c.track == primary), key=lambda c:c.start)
    subject = next((c for c in sequence if c.id == anchor_id), None)
    if subject is None or type(delta) is not int:
        raise ValueError('Select a primary storyline clip.')
    draft = deepcopy(project)
    if not delta:
        return draft
    centre = subject.start*2 + subject.duration + 2*delta
    order = [c for c in sequence if c is not subject]
    dest = sum(c.start*2+c.duration < centre for c in order)
    order.insert(dest, subject)
    offsets = {}
    cursor = 0
    for shot in order:
        offsets[shot.id] = cursor-shot.start
        cursor += shot.duration
    for link in project.av_links:
        if link.video_clip_id in offsets:
            offsets[link.audio_clip_id] = offsets[link.video_clip_id]

    def offset(item):
        connected = [c for c in sequence if c.start <= item.start and item.end <= c.end]
        return offsets[connected[0].id] if connected else 0

    for c in draft.clips:
        # A continuous music bed spanning shots stays at its own absolute time.
        shift = offsets[c.id] if c.id in offsets else offset(c)
        if shift and project.is_track_edit_locked(c.track):
            raise ValueError('This track is locked. Choose an unlocked track.')
        c.start += shift
    for items in (draft.captions, draft.overlays, draft.effect_clips):
        for item in items:
            item.start += offset(item)
    for group in project.clip_groups:
        moves = {a.start-b.start for a,b in zip(draft.clips,project.clips) if a.id in group.clip_ids}
        if len(moves) > 1:
            raise ValueError('Ungroup clips before moving only part of a group')
    return draft
