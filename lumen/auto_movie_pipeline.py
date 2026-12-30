"""P0-2 End-to-End Beauty & Atmosphere One-Click Auto-Edit Closed Loop.

Full offline-first pipeline:
1. Validate selected / imported project media (explicit actionable errors for empty,
   offline, missing video, or unavailable model/API states).
2. Analyze real decoded candidate windows per video:
   - YuNet face detection & framing completeness (eye/head safety, face ratio, count)
   - Sharpness (Laplacian variance) & exposure/lighting stability
   - Natural motion dynamics (breathing, hair/cloth movement vs harsh blur/shake)
   - Shot-scale classification (close_up, medium_portrait, full_body, wide_scene)
   - Turnaround / occlusion / multi-person awareness (never treated as ordinary solo close-ups)
   - Perceptual dHash duplicate-take suppression
3. Analyze optional soundtrack audio onset / musical beat grid.
4. Build an editable, previewable AutoMoviePlan tailored to 5 distinct aesthetic moods
   (sweet, atmosphere, emotional, fashion, cinema) — defaulting to zero voiceover
   and zero identity alteration.
5. Apply idempotently in ONE atomic Undo step (running twice never stacks/duplicates)
   and emit a traceable human-readable edit report.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
import math
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

import cv2
import numpy as np

from . import media_process as subprocess
from .auto_reframe import compute_fill_scale
from .clip_motion import ClipMotionKeyframe
from .color import Grade
from .face_detect import detect_faces_rgb_u8
from .media import ffmpeg_binary
from .model import Clip, Editor, Media, Project


AUTO_CLIP_PREFIX = 'autoedit_'

# (mood_key, label, min_cut_sec, max_cut_sec, order_strategy, grade_kwargs)
AUTO_MOVIE_MOODS: tuple[tuple[str, str, float, float, str, dict], ...] = (
    (
        'sweet',
        'Sweet & Fresh',
        1.6,
        2.5,
        'hero_first',
        {'linear_exposure': 0.14, 'contrast': 1.03, 'saturation': 1.06, 'temperature': 0.08},
    ),
    (
        'atmosphere',
        'Atmospheric & Airy',
        2.2,
        3.4,
        'ambient_to_hero',
        {'linear_exposure': 0.04, 'contrast': 1.05, 'saturation': 0.94, 'temperature': -0.05},
    ),
    (
        'emotional',
        'Emotional Montage',
        2.0,
        3.2,
        'emotional_arc',
        {'linear_exposure': -0.04, 'contrast': 1.08, 'saturation': 0.88, 'temperature': -0.08},
    ),
    (
        'fashion',
        'Fashion Editorial',
        1.0,
        1.8,
        'punchy_alternate',
        {'linear_exposure': 0.06, 'contrast': 1.14, 'saturation': 1.04, 'temperature': 0.0},
    ),
    (
        'cinema',
        'Cinematic Narrative',
        2.0,
        3.0,
        'establishing_arc',
        {'linear_exposure': 0.0, 'contrast': 1.10, 'saturation': 0.96, 'temperature': 0.04},
    ),
)

AUTO_MOVIE_MOODS_BY_KEY = {m[0]: m for m in AUTO_MOVIE_MOODS}

AUTO_MOVIE_ASPECTS: tuple[tuple[str, str, int, int], ...] = (
    ('keep', 'Keep Project Canvas', 0, 0),
    ('9:16', '9:16 Vertical (1080 × 1920)', 1080, 1920),
    ('16:9', '16:9 Widescreen (1920 × 1080)', 1920, 1080),
    ('1:1', '1:1 Square (1080 × 1080)', 1080, 1080),
)


@dataclass(frozen=True)
class ShotCandidate:
    media_id: str
    media_name: str
    source_in_sec: float
    source_out_sec: float
    sharpness: float
    light_stability: float
    motion_naturalness: float
    framing_score: float
    face_count: int
    face_area_ratio: float
    face_center_x: float
    face_center_y: float
    shot_scale: str                # 'close_up' | 'medium_portrait' | 'full_body' | 'wide_scene'
    turnaround_or_occluded: bool
    multi_person: bool
    dhash: int
    beauty_score: float
    tags: tuple[str, ...]


@dataclass
class PlannedShot:
    shot_id: str
    media_id: str
    media_name: str
    source_in_frame: int
    duration_frames: int
    shot_scale: str
    beauty_score: float
    face_center_x: float
    face_center_y: float
    tags: tuple[str, ...]
    rationale: str
    enabled: bool = True
    beat_synced: bool = False


@dataclass
class AutoMovieConfig:
    mood: str = 'sweet'
    target_aspect: str = 'keep'          # 'keep' | '9:16' | '16:9' | '1:1'
    target_duration_sec: float = 0.0     # 0.0 = adaptive from footage length
    music_media_id: str = ''
    sync_to_beats: bool = True
    apply_mood_grade: bool = True
    generate_voiceover: bool = False     # STRICT: never default to voiceover
    preserve_identity: bool = True       # STRICT: never alter original identity
    emotional_confirmed: bool = False    # Required explicit confirmation for emotional montage
    replace_previous_auto_edit: bool = True
    max_shots: int = 16


@dataclass
class AutoMoviePlan:
    config: AutoMovieConfig
    fps_num: int
    fps_den: int
    target_width: int
    target_height: int
    shots: list[PlannedShot] = field(default_factory=list)
    filtered_notes: list[str] = field(default_factory=list)
    beat_times_sec: list[float] = field(default_factory=list)
    estimated_bpm: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def enabled_shots(self) -> list[PlannedShot]:
        return [s for s in self.shots if s.enabled and s.duration_frames > 0]

    @property
    def total_frames(self) -> int:
        return sum(s.duration_frames for s in self.enabled_shots)

    @property
    def total_seconds(self) -> float:
        fps = float(Fraction(self.fps_num, max(1, self.fps_den)))
        return self.total_frames / max(1.0, fps)

    def to_markdown_report(self) -> str:
        mood_info = AUTO_MOVIE_MOODS_BY_KEY.get(self.config.mood, AUTO_MOVIE_MOODS[0])
        fps = float(Fraction(self.fps_num, max(1, self.fps_den)))
        lines = [
            f'# CutCat Auto-Edit Plan Report ({mood_info[1]})',
            '',
            f'- **Mood**: `{self.config.mood}` ({mood_info[1]})',
            f'- **Canvas**: `{self.target_width}x{self.target_height}` @ `{fps:.2f} fps`',
            f'- **Planned Duration**: `{self.total_seconds:.2f}s` ({len(self.enabled_shots)} active shots)',
            f'- **Voiceover**: `Off (beauty/atmosphere default)`' if not self.config.generate_voiceover else '- **Voiceover**: `User requested`',
            f'- **Beat Sync**: `{"On" if self.config.sync_to_beats else "Off"}`' + (f' (~{self.estimated_bpm:.0f} BPM, {len(self.beat_times_sec)} beats)' if self.beat_times_sec else ''),
            '',
            '## Shot Sequence',
            '',
        ]
        cursor = 0.0
        for idx, s in enumerate(self.enabled_shots, 1):
            dur_s = s.duration_frames / max(1.0, fps)
            in_s = s.source_in_frame / max(1.0, fps)
            tags_str = ', '.join(s.tags) if s.tags else 'clean'
            lines.append(
                f'{idx}. **{s.media_name}** (`{in_s:.2f}s` + `{dur_s:.2f}s` → timeline `{cursor:.2f}s–{cursor + dur_s:.2f}s`) '
                f'· scale=`{s.shot_scale}` · score=`{s.beauty_score:.2f}` · tags=`{tags_str}` — {s.rationale}'
            )
            cursor += dur_s
        if self.filtered_notes:
            lines += ['', '## Filtered / Skipped Candidates', '']
            for note in self.filtered_notes:
                lines.append(f'- {note}')
        if self.warnings:
            lines += ['', '## Notices', '']
            for w in self.warnings:
                lines.append(f'- {w}')
        return '\n'.join(lines) + '\n'


def _dhash_64(rgb: np.ndarray) -> int:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def _hamming_64(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def _decode_sample_frames(video_path: Path, timestamps_sec: Sequence[float], width: int = 320, height: int = 180) -> list[np.ndarray]:
    """Decode compact RGB frames at requested timestamps using OpenCV (fast, offline, zero temp files)."""
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames
    try:
        for t_sec in timestamps_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t_sec)) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None or bgr.size == 0:
                continue
            resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return frames


def analyze_video_candidates(
    media: Media,
    *,
    window_sec: float = 2.4,
    max_windows_per_media: int = 4,
) -> list[ShotCandidate]:
    """Analyze real decoded frames of a video clip for beauty/portrait quality, motion, framing & duplicates."""
    path = Path(media.path)
    if not path.is_file():
        return []
    dur = max(0.25, float(media.duration or 0.0))
    win = max(0.5, min(float(window_sec), dur))
    n_win = max(1, min(int(max_windows_per_media), max(1, int(math.ceil(dur / max(1.2, win))))))
    if n_win == 1:
        starts = [0.0]
    else:
        max_start = max(0.0, dur - win)
        starts = [max_start * (i / float(n_win - 1)) for i in range(n_win)]

    candidates: list[ShotCandidate] = []
    for st in starts:
        en = min(dur, st + win)
        span = max(0.2, en - st)
        sample_ts = [st + span * f for f in (0.15, 0.50, 0.85)]
        frames = _decode_sample_frames(path, sample_ts, width=320, height=180)
        if not frames:
            continue

        sharp_vals = []
        luma_means = []
        face_counts = []
        face_areas = []
        face_xs = []
        face_ys = []
        framing_scores = []

        for rgb in frames:
            h, w = rgb.shape[:2]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            sharp_vals.append(min(1.0, lap_var / 220.0))
            luma_means.append(float(gray.mean()) / 255.0)

            faces = detect_faces_rgb_u8(rgb)
            face_counts.append(len(faces))
            if faces:
                best = max(faces, key=lambda f: f.w * f.h * (0.5 + f.score))
                area = (best.w * best.h) / float(w * h)
                face_areas.append(area)
                cx = float(np.clip(best.cx / float(w), 0.0, 1.0))
                cy = float(np.clip((best.y + best.h * 0.42) / float(h), 0.0, 1.0))
                face_xs.append(cx)
                face_ys.append(cy)
                # Penalize clipped head/eyes touching frame edges
                edge_clear = (
                    (1.0 if best.y >= h * 0.04 else 0.55)
                    * (1.0 if (best.x >= w * 0.03 and (best.x + best.w) <= w * 0.97) else 0.72)
                )
                framing_scores.append(edge_clear)

        # Motion dynamics: sweet spot rewards gentle natural breathing / hair / cloth motion,
        # while penalizing dead static frames or severe motion-blur whip shakes.
        diffs = []
        for a, b in zip(frames, frames[1:]):
            ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
            diffs.append(float(np.mean(np.abs(gb - ga))) / 255.0)
        mean_diff = float(np.mean(diffs)) if diffs else 0.03
        if mean_diff < 0.004:
            motion_nat = 0.55
        elif mean_diff <= 0.14:
            # Ideal natural breathing / expression / hair movement zone
            motion_nat = 0.85 + 0.15 * (1.0 - abs(mean_diff - 0.045) / 0.10)
        else:
            # Excessive shake / blur
            motion_nat = max(0.20, 0.75 - (mean_diff - 0.14) * 2.5)
        motion_nat = float(np.clip(motion_nat, 0.15, 1.0))

        sharpness = float(np.mean(sharp_vals))
        luma_std = float(np.std(luma_means)) if len(luma_means) > 1 else 0.0
        exposure_mid = 1.0 - min(1.0, abs(float(np.mean(luma_means)) - 0.50) * 1.6)
        light_stability = float(np.clip((1.0 - min(1.0, luma_std * 4.5)) * 0.65 + exposure_mid * 0.35, 0.1, 1.0))

        max_faces = max(face_counts) if face_counts else 0
        min_faces = min(face_counts) if face_counts else 0
        multi_person = max_faces >= 2
        # Face appears in some samples and disappears in others -> turnaround or occlusion
        turnaround_or_occluded = (max_faces >= 1 and min_faces == 0) or (mean_diff > 0.18)

        avg_area = float(np.mean(face_areas)) if face_areas else 0.0
        if avg_area >= 0.11:
            shot_scale = 'close_up'
        elif avg_area >= 0.035:
            shot_scale = 'medium_portrait'
        elif max_faces >= 1:
            shot_scale = 'full_body'
        else:
            shot_scale = 'wide_scene'

        framing = float(np.mean(framing_scores)) if framing_scores else (0.72 if mean_diff <= 0.15 else 0.45)
        fcx = float(np.mean(face_xs)) if face_xs else 0.5
        fcy = float(np.mean(face_ys)) if face_ys else 0.45

        tags: list[str] = []
        if max_faces == 1 and not turnaround_or_occluded:
            tags.append('hero_portrait')
        if multi_person:
            tags.append('multi_person')
        if turnaround_or_occluded:
            tags.append('turnaround_or_occluded')
        if sharpness >= 0.45:
            tags.append('sharp')
        if motion_nat >= 0.85:
            tags.append('natural_motion')
        if light_stability >= 0.72:
            tags.append('stable_light')

        # Beauty-priority composite score: clear solo hero face + intact framing + gentle motion + stable light.
        face_bonus = 0.24 if (max_faces == 1 and not turnaround_or_occluded) else (0.06 if max_faces >= 1 else 0.0)
        penalty = (0.14 if turnaround_or_occluded else 0.0) + (0.08 if multi_person else 0.0)
        beauty_score = float(np.clip(
            sharpness * 0.30 + light_stability * 0.20 + motion_nat * 0.22 + framing * 0.20 + face_bonus - penalty,
            0.05, 1.0,
        ))

        mid_frame = frames[len(frames) // 2]
        candidates.append(ShotCandidate(
            media_id=media.id,
            media_name=media.name,
            source_in_sec=round(st, 3),
            source_out_sec=round(en, 3),
            sharpness=round(sharpness, 3),
            light_stability=round(light_stability, 3),
            motion_naturalness=round(motion_nat, 3),
            framing_score=round(framing, 3),
            face_count=max_faces,
            face_area_ratio=round(avg_area, 4),
            face_center_x=round(fcx, 4),
            face_center_y=round(fcy, 4),
            shot_scale=shot_scale,
            turnaround_or_occluded=turnaround_or_occluded,
            multi_person=multi_person,
            dhash=_dhash_64(mid_frame),
            beauty_score=round(beauty_score, 3),
            tags=tuple(tags),
        ))
    return candidates


def detect_soundtrack_beats_sec(audio_path: Path, *, max_seconds: float = 120.0) -> tuple[list[float], float]:
    """Fast offline spectral-energy onset & beat estimator on a soundtrack file."""
    if not audio_path.is_file():
        return [], 0.0
    sr = 16000
    cmd = [
        ffmpeg_binary(), '-v', 'error', '-nostdin',
        '-t', f'{max(1.0, float(max_seconds)):.2f}',
        '-i', str(audio_path), '-vn', '-ac', '1', '-ar', str(sr), '-f', 'f32le', 'pipe:1',
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=30)
    except Exception:
        return [], 0.0
    if res.returncode != 0 or len(res.stdout) < sr * 2:
        return [], 0.0
    pcm = np.frombuffer(res.stdout, dtype=np.float32)
    hop = 512
    n_frames = len(pcm) // hop
    if n_frames < 8:
        return [], 0.0
    frames = pcm[:n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    thresh = float(np.mean(flux) + 1.15 * np.std(flux))
    min_gap = max(1, int(round(0.32 * sr / hop)))  # <= ~187 BPM
    beats: list[float] = []
    last = -min_gap
    for idx in range(1, n_frames - 1):
        if flux[idx] >= thresh and flux[idx] >= flux[idx - 1] and flux[idx] >= flux[idx + 1]:
            if idx - last >= min_gap:
                beats.append(round((idx * hop) / float(sr), 3))
                last = idx
    if len(beats) >= 2:
        intervals = np.diff(beats)
        med = float(np.median(intervals))
        bpm = float(np.clip(60.0 / max(0.25, med), 60.0, 180.0))
    else:
        bpm = 0.0
    return beats, round(bpm, 1)


def _order_candidates_for_mood(candidates: list[ShotCandidate], mood: str) -> list[ShotCandidate]:
    """Produce visibly distinct narrative/rhythmic shot sequences for each aesthetic mood."""
    if not candidates:
        return []
    scale_rank = {'wide_scene': 0, 'full_body': 1, 'medium_portrait': 2, 'close_up': 3}

    if mood == 'sweet':
        # Hero smiling/bright close-ups first, then highest beauty score descending
        return sorted(
            candidates,
            key=lambda c: (
                1 if c.shot_scale in ('close_up', 'medium_portrait') and not c.turnaround_or_occluded else 0,
                c.beauty_score,
                c.light_stability,
            ),
            reverse=True,
        )
    if mood == 'atmosphere':
        # Lead with wide/ambient/hair-motion breathers, build gently into hero portraits
        return sorted(
            candidates,
            key=lambda c: (
                scale_rank.get(c.shot_scale, 1),
                -c.motion_naturalness,
                -c.beauty_score,
            ),
        )
    if mood == 'emotional':
        # Emotional arc: atmospheric wide intro -> rising medium -> hero peak -> soft lingering cutaway
        by_score = sorted(candidates, key=lambda c: c.beauty_score, reverse=True)
        if len(by_score) <= 2:
            return list(reversed(by_score))
        peak = by_score[0]
        rest = by_score[1:]
        intro = sorted(rest, key=lambda c: scale_rank.get(c.shot_scale, 1))
        half = max(1, len(intro) // 2)
        return intro[:half] + [peak] + list(reversed(intro[half:]))
    if mood == 'fashion':
        # Punchy alternation between full-body/wide motion & razor-sharp close-ups
        high_sharp = sorted(candidates, key=lambda c: (c.sharpness, c.beauty_score), reverse=True)
        close_group = [c for c in high_sharp if c.shot_scale in ('close_up', 'medium_portrait')]
        wide_group = [c for c in high_sharp if c not in close_group]
        out: list[ShotCandidate] = []
        i = j = 0
        while i < len(wide_group) or j < len(close_group):
            if i < len(wide_group):
                out.append(wide_group[i]); i += 1
            if j < len(close_group):
                out.append(close_group[j]); j += 1
        return out
    # 'cinema': classic establishing -> medium -> close-up arc preserving chronological clip flow within scale
    return sorted(
        candidates,
        key=lambda c: (scale_rank.get(c.shot_scale, 1), c.source_in_sec, -c.beauty_score),
    )


def build_auto_movie_plan(
    project: Project,
    config: AutoMovieConfig,
    *,
    selected_media_ids: Sequence[str] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> AutoMoviePlan:
    """Analyze project media offline and generate an editable, beauty-prioritized AutoMoviePlan."""
    mood_key = config.mood if config.mood in AUTO_MOVIE_MOODS_BY_KEY else 'sweet'
    _, mood_label, min_cut, max_cut, _, _ = AUTO_MOVIE_MOODS_BY_KEY[mood_key]
    warnings: list[str] = []
    if mood_key == 'emotional' and not config.emotional_confirmed:
        warnings.append('Emotional montage mode selected — review and confirm shot ordering before applying.')

    all_videos = [m for m in project.media if m.has_video]
    if selected_media_ids:
        sel = set(selected_media_ids)
        videos = [m for m in all_videos if m.id in sel]
    else:
        videos = list(all_videos)

    if not videos:
        raise ValueError('No video media available. Import or select at least one video clip first.')

    available_videos = [m for m in videos if Path(m.path).is_file()]
    missing_videos = [m for m in videos if not Path(m.path).is_file()]
    if missing_videos:
        warnings.append(f'Skipped {len(missing_videos)} offline/missing video file(s): ' + ', '.join(m.name for m in missing_videos[:3]))
    if not available_videos:
        raise ValueError('All selected video files are offline or missing on disk. Relink media first.')

    fps = project.fps
    aspect_spec = next((a for a in AUTO_MOVIE_ASPECTS if a[0] == config.target_aspect), AUTO_MOVIE_ASPECTS[0])
    target_w = aspect_spec[2] if aspect_spec[2] > 0 else project.width
    target_h = aspect_spec[3] if aspect_spec[3] > 0 else project.height

    raw_candidates: list[ShotCandidate] = []
    total_v = max(1, len(available_videos))
    for idx, m in enumerate(available_videos):
        if progress_cb:
            progress_cb(0.1 + 0.65 * (idx / float(total_v)), f'Analyzing {m.name}…')
        cands = analyze_video_candidates(m, window_sec=max_cut)
        raw_candidates.extend(cands)

    if not raw_candidates:
        raise ValueError('Could not decode candidate frames from the selected video clips.')

    # Duplicate-take suppression via 64-bit dHash Hamming distance (only when multiple clips exist)
    kept: list[ShotCandidate] = []
    filtered_notes: list[str] = []
    for cand in sorted(raw_candidates, key=lambda c: c.beauty_score, reverse=True):
        is_dup = any(
            k.media_id == cand.media_id and abs(k.source_in_sec - cand.source_in_sec) < 0.8
            for k in kept
        ) or any(
            k.media_id != cand.media_id and _hamming_64(k.dhash, cand.dhash) <= 5
            for k in kept
        )
        if is_dup and len(kept) >= 1:
            filtered_notes.append(f'{cand.media_name} @{cand.source_in_sec:.1f}s filtered (near-duplicate visual take)')
            continue
        kept.append(cand)

    ordered = _order_candidates_for_mood(kept, mood_key)[:max(1, int(config.max_shots))]

    # Optional music beat analysis
    beats: list[float] = []
    bpm = 0.0
    music_media = None
    if config.music_media_id:
        music_media = next((m for m in project.media if m.id == config.music_media_id and m.has_audio), None)
    if music_media is None:
        music_media = next((m for m in project.media if m.has_audio and not m.has_video and Path(m.path).is_file()), None)
    if config.sync_to_beats and music_media is not None and Path(music_media.path).is_file():
        if progress_cb:
            progress_cb(0.82, f'Detecting music beats in {music_media.name}…')
        beats, bpm = detect_soundtrack_beats_sec(Path(music_media.path))

    # Map candidates to PlannedShots with beat-snapped or mood-paced durations
    shots: list[PlannedShot] = []
    media_by_id = {m.id: m for m in project.media}
    timeline_cursor_sec = 0.0
    target_cap = float(config.target_duration_sec) if config.target_duration_sec > 0.5 else 0.0

    for idx, c in enumerate(ordered):
        m = media_by_id[c.media_id]
        m_frames = max(1, project.media_frames(m))
        in_frame = max(0, min(m_frames - 1, int(round(c.source_in_sec * float(fps)))))
        avail_sec = max(0.25, (m_frames - in_frame) / float(fps))
        desired_sec = min(avail_sec, min_cut + (max_cut - min_cut) * (0.35 + 0.65 * c.beauty_score))
        beat_synced = False

        if beats and config.sync_to_beats:
            target_end = timeline_cursor_sec + desired_sec
            near_beats = [b for b in beats if timeline_cursor_sec + max(0.45, min_cut * 0.7) <= b <= timeline_cursor_sec + min(avail_sec, max_cut * 1.15)]
            if near_beats:
                chosen_end = min(near_beats, key=lambda b: abs(b - target_end))
                desired_sec = max(0.4, min(avail_sec, chosen_end - timeline_cursor_sec))
                beat_synced = True

        if target_cap > 0.0 and timeline_cursor_sec + desired_sec > target_cap:
            rem = target_cap - timeline_cursor_sec
            if rem < 0.45 and shots:
                filtered_notes.append(f'{c.media_name} @{c.source_in_sec:.1f}s omitted (target duration {target_cap:.1f}s reached)')
                break
            desired_sec = max(0.4, min(avail_sec, rem))

        dur_frames = max(4, min(m_frames - in_frame, int(round(desired_sec * float(fps)))))
        if c.turnaround_or_occluded:
            rationale = f'{mood_label} cutaway (turnaround/motion transition preserved naturally)'
        elif c.multi_person:
            rationale = f'{mood_label} group moment (balanced multi-person framing)'
        elif c.shot_scale == 'close_up':
            rationale = f'{mood_label} hero portrait (sharp eyes/expression, score {c.beauty_score:.2f})'
        else:
            rationale = f'{mood_label} {c.shot_scale.replace("_", " ")} (natural motion & stable light)'

        shots.append(PlannedShot(
            shot_id=f'shot_{idx + 1}_{uuid4().hex[:6]}',
            media_id=c.media_id,
            media_name=c.media_name,
            source_in_frame=in_frame,
            duration_frames=dur_frames,
            shot_scale=c.shot_scale,
            beauty_score=c.beauty_score,
            face_center_x=c.face_center_x,
            face_center_y=c.face_center_y,
            tags=c.tags,
            rationale=rationale,
            enabled=True,
            beat_synced=beat_synced,
        ))
        timeline_cursor_sec += dur_frames / float(fps)

    if progress_cb:
        progress_cb(1.0, 'Auto-Edit plan ready.')

    eff_cfg = replace(config, mood=mood_key, music_media_id=(music_media.id if music_media is not None else ''))
    return AutoMoviePlan(
        config=eff_cfg,
        fps_num=project.fps_num,
        fps_den=project.fps_den,
        target_width=target_w,
        target_height=target_h,
        shots=shots,
        filtered_notes=filtered_notes,
        beat_times_sec=beats,
        estimated_bpm=bpm,
        warnings=warnings,
    )


def apply_auto_movie_plan(editor: Editor, plan: AutoMoviePlan) -> list[Clip]:
    """Commit an editable AutoMoviePlan onto the timeline in ONE atomic Undo step.

    Idempotent: running twice replaces previous ``autoedit_*`` clips instead of stacking duplicates!
    Generated timeline clips remain 100% standard, manually editable clips.
    """
    active_shots = plan.enabled_shots
    if not active_shots:
        raise ValueError('Enable at least one shot in the Auto-Edit plan before applying.')

    mood_grade_kwargs = AUTO_MOVIE_MOODS_BY_KEY.get(plan.config.mood, AUTO_MOVIE_MOODS[0])[5]
    mood_grade = Grade(**mood_grade_kwargs) if plan.config.apply_mood_grade else Grade()
    created: list[Clip] = []

    def _change():
        proj = editor.project
        media_map = {m.id: m for m in proj.media}
        v_track = proj.video_tracks[0]
        a_track = proj.audio_tracks[0]

        if plan.config.replace_previous_auto_edit:
            proj.clips = [c for c in proj.clips if not c.id.startswith(AUTO_CLIP_PREFIX)]
            # Keep clip groups / av_links consistent with remaining clip ids
            live_ids = {c.id for c in proj.clips}
            proj.av_links = [lnk for lnk in proj.av_links if lnk.video_clip_id in live_ids and lnk.audio_clip_id in live_ids]
            proj.clip_groups = [g for g in proj.clip_groups if all(cid in live_ids for cid in g.clip_ids)]

        if plan.target_width > 0 and plan.target_height > 0:
            proj.width = int(plan.target_width)
            proj.height = int(plan.target_height)

        # Place new sequence after any existing manual clips on v_track to avoid overlap
        manual_v_end = max((c.end for c in proj.clips if c.track == v_track), default=0)
        cursor = manual_v_end

        for idx, s in enumerate(active_shots):
            m = media_map.get(s.media_id)
            if m is None:
                continue
            m_frames = max(1, proj.media_frames(m))
            in_f = max(0, min(m_frames - 1, int(s.source_in_frame)))
            dur_f = max(1, min(m_frames - in_f, int(s.duration_frames)))

            # Gentle auto-framing toward hero face when target aspect differs from source
            motion_kfs: list[ClipMotionKeyframe] = []
            if m.width > 0 and m.height > 0 and proj.width > 0 and proj.height > 0:
                src_ar = m.width / float(m.height)
                dst_ar = proj.width / float(proj.height)
                if abs(src_ar - dst_ar) > 0.12:
                    try:
                        scale, mx, my = compute_fill_scale(m.width, m.height, proj.width, proj.height)
                        px = max(-mx, min(mx, -(s.face_center_x - 0.5) * proj.width * 0.6))
                        py = max(-my, min(my, -(s.face_center_y - 0.42) * proj.height * 0.4))
                        motion_kfs = [ClipMotionKeyframe(0, px, py, scale, 1.0, 'linear')]
                    except ValueError:
                        motion_kfs = []

            clip = Clip(
                id=f'{AUTO_CLIP_PREFIX}v{idx + 1}_{uuid4().hex[:8]}',
                media_id=m.id,
                track=v_track,
                start=cursor,
                source_in=in_f,
                duration=dur_f,
                grade=deepcopy(mood_grade),
                motion_keyframes=motion_kfs,
                color_label='violet',
            )
            proj.clips.append(clip)
            created.append(clip)
            cursor += dur_f

        # Attach soundtrack on A1 trimmed cleanly to the auto-edit span
        if plan.config.music_media_id and plan.config.music_media_id in media_map and cursor > manual_v_end:
            music_m = media_map[plan.config.music_media_id]
            if music_m.has_audio:
                music_frames = max(1, proj.media_frames(music_m))
                span_frames = cursor - manual_v_end
                # Ensure no overlap on a_track
                manual_a_end = max((c.end for c in proj.clips if c.track == a_track), default=0)
                a_start = max(manual_v_end, manual_a_end)
                a_dur = min(music_frames, max(1, cursor - a_start))
                if a_dur >= 4 and a_start < cursor:
                    aclip = Clip(
                        id=f'{AUTO_CLIP_PREFIX}a1_{uuid4().hex[:8]}',
                        media_id=music_m.id,
                        track=a_track,
                        start=a_start,
                        source_in=0,
                        duration=a_dur,
                        fade_in=min(12, a_dur // 4),
                        fade_out=min(18, a_dur // 3),
                        color_label='teal',
                    )
                    proj.clips.append(aclip)
                    created.append(aclip)

        proj.validate()
        return list(created)

    return editor._commit(_change)
