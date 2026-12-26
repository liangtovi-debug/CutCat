"""LRC Synchronized Music Lyrics Importer & Multi-Screen Split / Collage Grid Templates."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
from uuid import uuid4

from .clip_composite import ClipComposite
from .clip_transform import ClipTransform
from .model import Caption


_LRC_TIME_RE = re.compile(r'\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]')
_LRC_OFFSET_RE = re.compile(r'\[offset:\s*([+-]?\d+)\s*\]', re.IGNORECASE)


@dataclass(frozen=True)
class LyricCue:
    start_frame: int
    duration_frames: int
    text: str
    layer: int = 0


def parse_lrc_lyrics(
    lrc_text: str,
    fps: Fraction | float,
    *,
    default_tail_sec: float = 3.0,
) -> list[LyricCue]:
    """Parse standard ``[mm:ss.xx]`` LRC lyrics (including multi-tag choruses & stacked bilingual lines)."""
    fps_val = float(fps) if float(fps) > 0 else 30.0
    offset_sec = 0.0
    m_off = _LRC_OFFSET_RE.search(lrc_text)
    if m_off:
        try:
            offset_sec = int(m_off.group(1)) / 1000.0
        except ValueError:
            offset_sec = 0.0

    raw_events: list[tuple[float, int, str]] = []
    for line_idx, raw_line in enumerate(lrc_text.splitlines()):
        matches = list(_LRC_TIME_RE.finditer(raw_line))
        if not matches:
            continue
        lyric = _LRC_TIME_RE.sub('', raw_line).strip()
        if not lyric:
            continue
        for m in matches:
            mins = int(m.group(1))
            secs = int(m.group(2))
            frac_s = m.group(3) or '0'
            sub = int(frac_s) / (1000.0 if len(frac_s) == 3 else 100.0 if len(frac_s) == 2 else 10.0)
            t = max(0.0, mins * 60.0 + secs + sub + offset_sec)
            raw_events.append((t, line_idx, lyric))

    if not raw_events:
        return []
    raw_events.sort(key=lambda e: (e[0], e[1]))

    # Group events sharing the exact same start timestamp (within 40 ms) into stacked layers (bilingual lyrics!)
    groups: list[tuple[float, list[str]]] = []
    for t, _idx, txt in raw_events:
        if groups and abs(groups[-1][0] - t) <= 0.04:
            groups[-1][1].append(txt)
        else:
            groups.append((t, [txt]))

    cues: list[LyricCue] = []
    tail_frames = max(1, int(round(max(0.5, default_tail_sec) * fps_val)))
    for i, (t_start, texts) in enumerate(groups):
        sf = max(0, int(round(t_start * fps_val)))
        if i + 1 < len(groups):
            nf = max(sf + 1, int(round(groups[i + 1][0] * fps_val)))
            dur = max(1, min(nf - sf, int(round(12.0 * fps_val))))
        else:
            dur = tail_frames
        for layer_idx, txt in enumerate(texts[:3]):
            cues.append(LyricCue(start_frame=sf, duration_frames=dur, text=txt, layer=layer_idx))
    return cues


def import_lrc_to_editor(editor, lrc_path_or_text: str | Path, *, replace: bool = False) -> int:
    """Import an ``.lrc`` file or raw LRC string directly onto the subtitle track in 1 Undo."""
    if isinstance(lrc_path_or_text, Path) or (
        isinstance(lrc_path_or_text, str)
        and '\n' not in lrc_path_or_text
        and Path(lrc_path_or_text).is_file()
    ):
        text = Path(lrc_path_or_text).read_text(encoding='utf-8', errors='replace')
    else:
        text = str(lrc_path_or_text)

    cues = parse_lrc_lyrics(text, editor.project.fps)
    if not cues:
        raise ValueError('No valid [mm:ss.xx] timestamped lyric lines found in LRC.')

    captions: list[Caption] = []
    for cue in cues:
        cap = Caption(
            id=uuid4().hex,
            start=cue.start_frame,
            duration=cue.duration_frames,
            text=cue.text,
            language='und',
            layer=cue.layer,
        )
        if cue.layer == 0:
            cap.pos_x = 0.5
            cap.pos_y = 0.84
        elif cue.layer == 1:
            cap.pos_x = 0.5
            cap.pos_y = 0.91
        else:
            cap.pos_x = 0.5
            cap.pos_y = 0.14
        captions.append(cap)

    editor.import_captions(captions, replace=replace)
    return len(captions)


@dataclass(frozen=True)
class CollageCell:
    cx_norm: float   # cell center X in [0..1]
    cy_norm: float   # cell center Y in [0..1]
    scale: float     # uniform scale factor in [0.1..1.0]


@dataclass(frozen=True)
class CollageLayoutSpec:
    key: str
    label: str
    cells: tuple[CollageCell, ...]


COLLAGE_LAYOUTS: tuple[CollageLayoutSpec, ...] = (
    CollageLayoutSpec(
        '2_side', '2-Up Side by Side',
        (CollageCell(0.25, 0.50, 0.48), CollageCell(0.75, 0.50, 0.48)),
    ),
    CollageLayoutSpec(
        '2_stack', '2-Up Stacked (Top / Bottom)',
        (CollageCell(0.50, 0.25, 0.48), CollageCell(0.50, 0.75, 0.48)),
    ),
    CollageLayoutSpec(
        '3_cols', '3-Panel Split',
        (CollageCell(0.17, 0.50, 0.32), CollageCell(0.50, 0.50, 0.32), CollageCell(0.83, 0.50, 0.32)),
    ),
    CollageLayoutSpec(
        '2x2_quad', '2x2 Quad Multi-Cam Grid',
        (
            CollageCell(0.25, 0.25, 0.48), CollageCell(0.75, 0.25, 0.48),
            CollageCell(0.25, 0.75, 0.48), CollageCell(0.75, 0.75, 0.48),
        ),
    ),
    CollageLayoutSpec(
        '1_plus_3', '1 Hero + 3 Side Strip',
        (
            CollageCell(0.35, 0.50, 0.66),
            CollageCell(0.84, 0.18, 0.30),
            CollageCell(0.84, 0.50, 0.30),
            CollageCell(0.84, 0.82, 0.30),
        ),
    ),
    CollageLayoutSpec(
        '3x3_wall', '3x3 Video Wall (9 Clips)',
        tuple(
            CollageCell((col + 0.5) / 3.0, (row + 0.5) / 3.0, 0.31)
            for row in range(3) for col in range(3)
        ),
    ),
)

_COLLAGE_MAP = {spec.key: spec for spec in COLLAGE_LAYOUTS}


def compute_collage_placements(
    layout_key: str,
    canvas_width: int,
    canvas_height: int,
    count: int,
) -> list[tuple[ClipTransform, ClipComposite]]:
    """Compute exact pixel-centered ``(ClipTransform, ClipComposite)`` pairs for a collage grid."""
    if layout_key not in _COLLAGE_MAP:
        raise ValueError(f'Unknown collage layout: {layout_key}')
    spec = _COLLAGE_MAP[layout_key]
    n = min(max(1, int(count)), len(spec.cells))
    placements: list[tuple[ClipTransform, ClipComposite]] = []
    for cell in spec.cells[:n]:
        dx = round((cell.cx_norm - 0.5) * float(canvas_width), 2)
        dy = round((cell.cy_norm - 0.5) * float(canvas_height), 2)
        trf = ClipTransform(x=dx, y=dy, scale=float(cell.scale), rotation=0.0)
        comp = ClipComposite(transparent_outside_transform=True, opacity=1.0)
        placements.append((trf, comp))
    return placements


def apply_collage_grid_to_editor(editor, clip_ids: list[str], layout_key: str) -> int:
    """Arrange selected/overlapping video clips into a multi-screen collage grid in 1 atomic Undo."""
    if not clip_ids:
        raise ValueError('No clips selected for collage layout.')
    placements = compute_collage_placements(
        layout_key, editor.project.width, editor.project.height, len(clip_ids)
    )
    updates: dict[str, dict] = {}
    for cid, (trf, comp) in zip(clip_ids, placements):
        updates[cid] = {'transform': trf, 'composite': comp}
    editor.update_clips_batch(updates)
    return len(updates)
