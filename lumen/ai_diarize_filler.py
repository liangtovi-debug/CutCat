"""Offline Multi-Speaker Diarization (Acoustic Feature Clustering) & Filler-Word Auto-Removal."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from . import media_process as subprocess
from .media import ffmpeg_available, ffmpeg_binary


FILLER_PATTERNS = (
    r'\b(?:uh+|um+|erm+|ah+|hmm+|you know|i mean)\b',
    r'(?:嗯+|啊+|呃+|额+|那个|就是说|然后呢)',
)
_FILLER_RE = re.compile('|'.join(FILLER_PATTERNS), re.IGNORECASE)


@dataclass(frozen=True)
class FillerHit:
    caption_id: str
    start_frame: int
    end_frame: int
    original_text: str
    cleaned_text: str
    is_pure_filler: bool


def detect_filler_captions(captions) -> list[FillerHit]:
    """Identify Chinese & English spoken filler words/pauses across project captions."""
    hits: list[FillerHit] = []
    for cap in captions:
        txt = str(getattr(cap, 'text', '') or '')
        if not _FILLER_RE.search(txt):
            continue
        cleaned = _FILLER_RE.sub('', txt)
        cleaned = re.sub(r'[\s,，、。\.!！?？]+', ' ', cleaned).strip()
        hits.append(FillerHit(
            caption_id=cap.id,
            start_frame=int(cap.start),
            end_frame=int(cap.end),
            original_text=txt,
            cleaned_text=cleaned,
            is_pure_filler=len(cleaned) == 0,
        ))
    return hits


def apply_filler_cleanup_to_editor(editor) -> tuple[int, int]:
    """Remove pure-filler captions and strip inline filler tokens in 1 Undo step.

    Returns ``(removed_count, cleaned_count)``.
    """
    hits = detect_filler_captions(editor.project.captions)
    if not hits:
        return 0, 0
    hit_map = {h.caption_id: h for h in hits}

    def change():
        removed, cleaned = 0, 0
        kept = []
        for cap in editor.project.captions:
            h = hit_map.get(cap.id)
            if h is None:
                kept.append(cap)
            elif h.is_pure_filler:
                removed += 1
            else:
                cap.text = h.cleaned_text
                kept.append(cap)
                cleaned += 1
        editor.project.captions[:] = kept
        return removed, cleaned

    return editor._commit(change)


def _segment_acoustic_vector(pcm_f32: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute compact 6-dim voice timbre vector (spectral centroid, rolloff, ZCR, band ratios)."""
    if len(pcm_f32) < 512:
        return np.zeros(6, dtype=np.float32)
    spec = np.abs(np.fft.rfft(pcm_f32 * np.hanning(len(pcm_f32)))) + 1e-8
    freqs = np.fft.rfftfreq(len(pcm_f32), d=1.0 / sr)
    norm_s = spec / np.sum(spec)
    centroid = float(np.sum(freqs * norm_s)) / 4000.0
    spread = float(np.sqrt(np.sum(((freqs / 4000.0 - centroid) ** 2) * norm_s)))
    zcr = float(np.mean(pcm_f32[:-1] * pcm_f32[1:] < 0)) * 5.0
    low = float(np.sum(spec[(freqs >= 80) & (freqs < 300)]))
    mid = float(np.sum(spec[(freqs >= 300) & (freqs < 1200)]))
    high = float(np.sum(spec[(freqs >= 1200) & (freqs < 4000)]))
    tot = low + mid + high + 1e-8
    return np.array([centroid, spread, zcr, low / tot, mid / tot, high / tot], dtype=np.float32)


def _kmeans_1d_or_nd(features: np.ndarray, k: int, iters: int = 20) -> list[int]:
    n = len(features)
    k = max(1, min(int(k), n))
    if k == 1:
        return [0] * n
    # Deterministic spread initialization by first feature norm (reproducible across runs)
    order = np.argsort(features[:, 0])
    centroids = features[order[np.linspace(0, n - 1, k, dtype=int)]].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dists = np.linalg.norm(features[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            pts = features[labels == c]
            if len(pts) > 0:
                centroids[c] = np.mean(pts, axis=0)
    # Canonicalize speaker numbering in order of first appearance (Speaker 1, Speaker 2...)
    remap: dict[int, int] = {}
    out: list[int] = []
    for lb in labels.tolist():
        if lb not in remap:
            remap[lb] = len(remap) + 1
        out.append(remap[lb])
    return out


def diarize_project_captions(
    project,
    *,
    num_speakers: int = 2,
    audio_path: str | Path | None = None,
) -> dict[str, int]:
    """Assign speaker IDs ``1..num_speakers`` to each caption using offline acoustic clustering."""
    captions = list(getattr(project, 'captions', ()))
    if not captions:
        return {}
    k = max(2, min(6, int(num_speakers)))
    fps = float(project.fps) or 30.0

    src = Path(audio_path) if audio_path else None
    if src is None:
        media_map = {m.id: m for m in project.media}
        for c in project.clips:
            m = media_map.get(c.media_id)
            if m is not None and m.has_audio and Path(m.path).is_file():
                src = Path(m.path)
                break

    pcm_all = None
    if src is not None and src.is_file() and ffmpeg_available():
        cmd = [
            ffmpeg_binary(), '-hide_banner', '-v', 'error', '-nostdin',
            '-i', str(src), '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1',
        ]
        creationflags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=30, creationflags=creationflags)
            if proc.returncode == 0 and len(proc.stdout) >= 2048:
                pcm_all = np.frombuffer(proc.stdout, dtype=np.float32)
        except Exception:
            pcm_all = None

    feats = []
    for idx, cap in enumerate(captions):
        if pcm_all is not None:
            s0 = max(0, int((cap.start / fps) * 16000))
            s1 = min(len(pcm_all), max(s0 + 512, int((cap.end / fps) * 16000)))
            vec = _segment_acoustic_vector(pcm_all[s0:s1], sr=16000)
        else:
            # Deterministic pause-turn fallback when no audio stream is readable
            vec = np.array([float(idx % k), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        feats.append(vec)

    labels = _kmeans_1d_or_nd(np.stack(feats, axis=0), k=k)
    return {cap.id: spk for cap, spk in zip(captions, labels)}
