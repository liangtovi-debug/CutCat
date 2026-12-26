"""Broadcast Pre-Export Timeline QC Auditor & One-Click Auto-Fixer (Gaps, Flash Frames, Offline Media, Clipping & Collisions)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QcIssue:
    severity: str       # 'ERROR' | 'WARNING' | 'INFO'
    code: str           # 'offline_media' | 'v1_gap' | 'flash_frame' | 'audio_clipping' | 'caption_overlap' | 'disabled_clip'
    frame: int
    target_id: str
    message: str


@dataclass(frozen=True)
class QcAuditReport:
    project_name: str
    issues: tuple[QcIssue, ...]

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == 'ERROR')

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == 'WARNING')

    @property
    def passed(self) -> bool:
        return self.error_count == 0 and self.warning_count == 0

    def format_summary(self) -> str:
        header = (
            f'QC Audit — {self.project_name}: '
            f'{self.error_count} Error(s), {self.warning_count} Warning(s), {len(self.issues)} Total'
        )
        if not self.issues:
            return header + '\nAll broadcast timeline checks passed cleanly.'
        lines = [header]
        for item in self.issues:
            lines.append(f'[{item.severity}] f{item.frame} ({item.code}): {item.message}')
        return '\n'.join(lines)


def audit_timeline_qc(project, *, flash_frame_max: int = 3, gain_warn_db: float = 9.0) -> QcAuditReport:
    """Scan the timeline for gaps, flash frames, offline files, audio clipping risk & caption overlaps."""
    issues: list[QcIssue] = []
    media_map = {m.id: m for m in project.media}

    # 1) Offline / missing source files referenced by active clips
    checked_missing: set[str] = set()
    for clip in project.clips:
        if not getattr(clip, 'enabled', True):
            issues.append(QcIssue(
                'INFO', 'disabled_clip', clip.start, clip.id,
                f"Disabled clip on T{clip.track} at f{clip.start} ({clip.duration}f) will be skipped on export.",
            ))
            continue
        m = media_map.get(clip.media_id)
        if m is None:
            issues.append(QcIssue('ERROR', 'offline_media', clip.start, clip.id, f'Clip references missing media ID {clip.media_id[:8]}.'))
        elif not getattr(m, 'compound_id', '') and m.id not in checked_missing and not Path(m.path).expanduser().is_file():
            checked_missing.add(m.id)
            issues.append(QcIssue('ERROR', 'offline_media', clip.start, m.id, f"Offline source file missing on disk: '{m.name}'."))

    # 2) Unintentional black gaps on V1 (track 0)
    v1_clips = sorted(
        [c for c in project.clips if c.track == 0 and getattr(c, 'enabled', True)],
        key=lambda c: (c.start, c.end),
    )
    if v1_clips and v1_clips[0].start > 0:
        issues.append(QcIssue(
            'WARNING', 'v1_gap', 0, v1_clips[0].id,
            f'Leading black gap on V1: f0..f{v1_clips[0].start} ({v1_clips[0].start} frames).',
        ))
    for prev, nxt in zip(v1_clips, v1_clips[1:]):
        if nxt.start > prev.end:
            gap = nxt.start - prev.end
            issues.append(QcIssue(
                'WARNING', 'v1_gap', prev.end, nxt.id,
                f'Black gap on V1 between clips: f{prev.end}..f{nxt.start} ({gap} frames).',
            ))

    # 3) Accidental flash frames (1..flash_frame_max frames)
    for clip in project.clips:
        if getattr(clip, 'enabled', True) and 1 <= clip.duration <= max(1, int(flash_frame_max)):
            m_name = media_map[clip.media_id].name if clip.media_id in media_map else clip.id[:8]
            issues.append(QcIssue(
                'WARNING', 'flash_frame', clip.start, clip.id,
                f"Stray flash frame on T{clip.track}: '{m_name}' is only {clip.duration} frame(s) long.",
            ))

    # 4) Audio clipping risk (excessive positive clip gain)
    for clip in project.clips:
        if getattr(clip, 'enabled', True) and not getattr(clip, 'muted', False) and float(clip.gain_db) > float(gain_warn_db):
            m_name = media_map[clip.media_id].name if clip.media_id in media_map else clip.id[:8]
            issues.append(QcIssue(
                'WARNING', 'audio_clipping', clip.start, clip.id,
                f"High audio gain (+{clip.gain_db:.1f} dB) on '{m_name}' risks digital clipping.",
            ))

    # 5) Same-layer overlapping subtitle collisions
    by_layer: dict[int, list] = {}
    for cap in getattr(project, 'captions', []):
        by_layer.setdefault(int(getattr(cap, 'layer', 0)), []).append(cap)
    for layer, caps in by_layer.items():
        caps.sort(key=lambda c: (c.start, c.start + c.duration))
        for a, b in zip(caps, caps[1:]):
            if a.start + a.duration > b.start:
                issues.append(QcIssue(
                    'WARNING', 'caption_overlap', b.start, b.id,
                    f'Overlapping captions on layer {layer} at f{b.start}: "{a.text[:20]}" vs "{b.text[:20]}".',
                ))

    issues.sort(key=lambda x: ({'ERROR': 0, 'WARNING': 1, 'INFO': 2}[x.severity], x.frame))
    return QcAuditReport(project_name=project.name, issues=tuple(issues))


def auto_fix_timeline_qc(editor, *, close_v1_gaps: bool = True, remove_flash_frames: bool = True, fix_caption_overlaps: bool = True, flash_frame_max: int = 3) -> int:
    """Automatically resolve V1 black gaps, stray flash frames & caption overlaps in 1 Undo."""
    def _fix():
        fixes = 0
        if remove_flash_frames:
            before = len(editor.project.clips)
            editor.project.clips[:] = [
                c for c in editor.project.clips
                if not (getattr(c, 'enabled', True) and 1 <= c.duration <= max(1, int(flash_frame_max)))
            ]
            fixes += before - len(editor.project.clips)

        if close_v1_gaps:
            v1 = sorted([c for c in editor.project.clips if c.track == 0 and getattr(c, 'enabled', True)], key=lambda c: c.start)
            cursor = 0
            for c in v1:
                if c.start != cursor:
                    c.start = cursor
                    fixes += 1
                cursor += c.duration

        if fix_caption_overlaps and editor.project.captions:
            by_layer: dict[int, list] = {}
            for cap in editor.project.captions:
                by_layer.setdefault(int(getattr(cap, 'layer', 0)), []).append(cap)
            for caps in by_layer.values():
                caps.sort(key=lambda c: (c.start, c.start + c.duration))
                for a, b in zip(caps, caps[1:]):
                    if a.start + a.duration > b.start:
                        new_dur = max(1, b.start - a.start)
                        if new_dur != a.duration:
                            a.duration = new_dur
                            fixes += 1
        return fixes

    return editor._commit(_fix)
