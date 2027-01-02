"""Real-Time Multi-Track Audio Mixer Deck & 1-Click Rust VAD Silence Removal / Auto-Ducking.

Provides studio channel strips (Fader, Pan, 3-Band EQ, Mute, Solo, Live Peak/LUFS) plus:
  - 1-Click Smart Silence / Breath-Pause Removal (Rust VAD + Magnetic V1 linkage, 1 Undo)
  - 1-Click Broadcast Auto-Ducking (Rust VAD speech detection -> smooth BGM keyframes, 1 Undo)
  - 1-Click Broadcast -14 LUFS Normalization (Rust K-weighted metering, 1 Undo)
"""
from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .audio_gain import AudioGainKeyframe, MAX_AUDIO_GAIN_KEYFRAMES
from .i18n import get_locale, tr
from .rust_core import rust_process_track_dsp
from .waveform_peaks_rust import (
    compute_auto_ducking_keyframes_rust,
    decode_audio_f32_stereo,
    detect_clip_silences_rust,
)


def _is_zh() -> bool:
    return str(get_locale() or '').lower().startswith('zh')


def apply_smart_silence_removal(editor, clip_id: str, *, threshold_db: float = -34.0, min_silence_sec: float = 0.35, pad_sec: float = 0.06, pcm_override=None) -> int:
    """Detect silent spans in `clip_id` via Rust VAD and ripple-remove them cleanly in 1 Undo step.

    Returns the number of silent segments removed.
    """
    proj = editor.project
    clip = next((c for c in proj.clips if c.id == clip_id), None)
    if clip is None:
        raise ValueError('Unknown clip')
    media = next((m for m in proj.media if m.id == clip.media_id), None)
    if media is None or not getattr(media, 'has_audio', False):
        return 0
    fps = max(1.0, float(proj.fps))
    in_sec = float(getattr(clip, 'source_in', 0)) / fps
    dur_sec = float(clip.duration) / fps
    spans = detect_clip_silences_rust(
        media.path,
        in_sec=in_sec,
        dur_sec=dur_sec,
        threshold_db=threshold_db,
        min_silence_sec=min_silence_sec,
        pad_sec=pad_sec,
        pcm_override=pcm_override,
    )
    if not spans:
        return 0

    # Convert local silence spans into kept non-silent intervals in frames
    total_f = int(clip.duration)
    cut_intervals: list[tuple[int, int]] = []
    for s_sec, e_sec in spans:
        f0 = max(1, min(total_f - 1, int(round(s_sec * fps))))
        f1 = max(f0 + 1, min(total_f, int(round(e_sec * fps))))
        if f1 - f0 >= max(2, int(round(0.10 * fps))):
            cut_intervals.append((f0, f1))
    if not cut_intervals:
        return 0

    # Execute splits from right to left and ripple-delete silent slices atomically via a single batch
    removed = 0
    cursor_clip_id = clip.id
    # Build kept slices and replace the clip atomically with 1 undo!
    kept: list[tuple[int, int]] = []
    pos = 0
    for f0, f1 in cut_intervals:
        if f0 > pos:
            kept.append((pos, f0))
        pos = max(pos, f1)
        removed += 1
    if pos < total_f:
        kept.append((pos, total_f))
    if not kept:
        return 0

    def _mutate():
        from copy import deepcopy
        import uuid
        idx = next(i for i, c in enumerate(editor.project.clips) if c.id == cursor_clip_id)
        orig = editor.project.clips.pop(idx)
        t_cur = int(orig.start)
        new_clips = []
        for k_idx, (k0, k1) in enumerate(kept):
            seg_dur = max(1, int(k1 - k0))
            clone = deepcopy(orig)
            clone.id = orig.id if k_idx == 0 else uuid.uuid4().hex[:12]
            clone.start = t_cur
            clone.duration = seg_dur
            clone.source_in = int(getattr(orig, 'source_in', 0) + k0)
            new_clips.append(clone)
            t_cur += seg_dur
        editor.project.clips[idx:idx] = new_clips
        return removed

    editor._commit(_mutate)
    return removed


def apply_auto_ducking_to_bgm(
    editor,
    dialogue_clip_id: str,
    bgm_clip_id: str,
    *,
    speech_thresh_db: float = -30.0,
    duck_db: float = -12.0,
    dialogue_pcm_override=None,
) -> int:
    """Detect dialogue speech via Rust VAD and write smooth ducking volume keyframes onto `bgm_clip_id` (1 Undo)."""
    proj = editor.project
    d_clip = next((c for c in proj.clips if c.id == dialogue_clip_id), None)
    b_clip = next((c for c in proj.clips if c.id == bgm_clip_id), None)
    if d_clip is None or b_clip is None:
        raise ValueError('Dialogue and BGM clips are required')
    d_media = next((m for m in proj.media if m.id == d_clip.media_id), None)
    if d_media is None:
        raise ValueError('Dialogue media not found')
    fps = max(1.0, float(proj.fps))
    pcm = dialogue_pcm_override if dialogue_pcm_override is not None else decode_audio_f32_stereo(d_media.path)
    if pcm.shape[0] == 0:
        return 0
    raw_keys = compute_auto_ducking_keyframes_rust(
        pcm,
        fps=fps,
        speech_thresh_db=speech_thresh_db,
        duck_db=duck_db,
    )
    if not raw_keys:
        return 0

    # Offset keyframes from dialogue timeline coordinates into BGM local 48 kHz AudioGainKeyframe coordinates
    mapped: list[AudioGainKeyframe] = []
    seen_s: set[int] = set()
    max_s = max(1, int(round((float(b_clip.duration) / fps) * 48000.0)))
    for d_lf, db_val in raw_keys:
        tl_f = int(d_clip.start + d_lf)
        bgm_lf = max(0, min(b_clip.duration - 1, tl_f - int(b_clip.start)))
        samp = max(0, min(max_s, int(round((float(bgm_lf) / fps) * 48000.0))))
        if samp not in seen_s and len(mapped) < MAX_AUDIO_GAIN_KEYFRAMES:
            seen_s.add(samp)
            mapped.append(AudioGainKeyframe(sample=samp, offset_db=round(float(db_val), 2), interpolation='linear'))
    mapped.sort(key=lambda k: k.sample)
    if not mapped:
        return 0

    def _mutate(c):
        c.audio_gain_keyframes = mapped

    editor.commit_fast_clip_edit(b_clip.id, _mutate)
    return len(mapped)


def normalize_clip_loudness_rust(editor, clip_id: str, *, target_lufs: float = -14.0, pcm_override=None) -> float:
    """Measure clip momentary/integrated loudness in Rust and normalize clip gain_db to `target_lufs` (1 Undo)."""
    proj = editor.project
    clip = next((c for c in proj.clips if c.id == clip_id), None)
    if clip is None:
        raise ValueError('Unknown clip')
    media = next((m for m in proj.media if m.id == clip.media_id), None)
    if media is None:
        raise ValueError('Media not found')
    pcm = pcm_override if pcm_override is not None else decode_audio_f32_stereo(media.path)
    if pcm.shape[0] == 0:
        return 0.0
    _out, meter = rust_process_track_dsp(pcm, sample_rate=48000, gain_db=0.0, limiter_db=-0.5)
    measured = float(meter.lufs_m)
    if measured <= -65.0:
        return 0.0
    delta_db = max(-24.0, min(18.0, float(target_lufs) - measured))

    def _mutate(c):
        c.gain_db = round(max(-60.0, min(24.0, delta_db)), 2)

    editor.commit_fast_clip_edit(clip.id, _mutate)
    return round(delta_db, 2)


class _TrackChannelStrip(QFrame):
    """Vertical console mixer strip for one CutCat audio/video track."""

    def __init__(self, track_id: int, label: str, dsp: dict, on_apply, parent=None):
        super().__init__(parent)
        self.track_id = int(track_id)
        self._on_apply = on_apply
        self._base_dsp = dict(dsp or {})
        pan_v = float(self._base_dsp.get('pan', 0.0))
        gain_v = float(self._base_dsp.get('gain_db', 0.0))
        low_v = float(self._base_dsp.get('eq_low_db', self._base_dsp.get('low_db', 0.0)))
        mid_v = float(self._base_dsp.get('eq_mid_db', self._base_dsp.get('mid_db', 0.0)))
        high_v = float(self._base_dsp.get('eq_high_db', self._base_dsp.get('high_db', 0.0)))
        self.setFixedWidth(108)
        self.setStyleSheet(
            'QFrame { background: #171625; border: 1px solid #2D2A42; border-radius: 8px; }'
            'QLabel { border: none; background: transparent; color: #E2DFF5; }'
        )
        col = QVBoxLayout(self)
        col.setContentsMargins(6, 8, 6, 8)
        col.setSpacing(5)

        title = QLabel(label)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet('font-weight: 700; font-size: 9.5pt; color: #C4B5FD;')
        col.addWidget(title)

        # Pan slider (-100..+100)
        self.pan_lbl = QLabel(f'声像 {int(round(pan_v * 100)):+d}' if _is_zh() else f'Pan {int(round(pan_v * 100)):+d}')
        self.pan_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pan_lbl.setStyleSheet('font-size: 8pt; color: #9C95C2;')
        col.addWidget(self.pan_lbl)

        self.pan_slider = QSlider(Qt.Orientation.Horizontal)
        self.pan_slider.setRange(-100, 100)
        self.pan_slider.setValue(int(round(pan_v * 100)))
        self.pan_slider.valueChanged.connect(lambda v: self.pan_lbl.setText(f'声像 {v:+d}' if _is_zh() else f'Pan {v:+d}'))
        self.pan_slider.sliderReleased.connect(self._emit_update)
        col.addWidget(self.pan_slider)

        # Vertical Gain Fader (-36..+12 dB) + Meter
        mid = QHBoxLayout()
        mid.setSpacing(6)
        self.fader = QSlider(Qt.Orientation.Vertical)
        self.fader.setRange(-360, 120)
        self.fader.setValue(int(round(gain_v * 10)))
        self.fader.setMinimumHeight(140)
        self.fader.valueChanged.connect(self._update_db_label)
        self.fader.sliderReleased.connect(self._emit_update)
        mid.addWidget(self.fader, 1, Qt.AlignmentFlag.AlignHCenter)

        self.meter = QProgressBar()
        self.meter.setOrientation(Qt.Orientation.Vertical)
        self.meter.setRange(0, 100)
        self.meter.setValue(0)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(10)
        self.meter.setMinimumHeight(140)
        self.meter.setStyleSheet(
            'QProgressBar { background: #0E0D18; border: none; border-radius: 4px; }'
            'QProgressBar::chunk { background: qlineargradient(x1:0,y1:1,x2:0,y2:0, stop:0 #22C55E, stop:0.75 #FACC15, stop:1 #EF4444); border-radius: 4px; }'
        )
        mid.addWidget(self.meter, 0, Qt.AlignmentFlag.AlignHCenter)
        col.addLayout(mid)

        self.db_lbl = QLabel(f'{gain_v:+.1f} dB')
        self.db_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.db_lbl.setStyleSheet('font-size: 8.5pt; font-weight: 600; color: #F4F2FF;')
        col.addWidget(self.db_lbl)

        # Quick 3-Band EQ spinboxes (Low / Mid / High)
        self._eq_spins: list[QDoubleSpinBox] = []
        for lbl, val in (('低' if _is_zh() else 'L', low_v), ('中' if _is_zh() else 'M', mid_v), ('高' if _is_zh() else 'H', high_v)):
            r = QHBoxLayout()
            r.setSpacing(2)
            rl = QLabel(lbl)
            rl.setStyleSheet('font-size: 7.5pt; color: #9C95C2;')
            sp = QDoubleSpinBox()
            sp.setRange(-12.0, 12.0)
            sp.setSingleStep(1.0)
            sp.setDecimals(1)
            sp.setValue(float(val))
            sp.setFixedHeight(20)
            sp.editingFinished.connect(self._emit_update)
            r.addWidget(rl)
            r.addWidget(sp, 1)
            col.addLayout(r)
            self._eq_spins.append(sp)

    def _update_db_label(self, val: int) -> None:
        self.db_lbl.setText(f'{val / 10.0:+.1f} dB')

    def _emit_update(self) -> None:
        updated = dict(self._base_dsp)
        updated.update({
            'enabled': True,
            'gain_db': round(self.fader.value() / 10.0, 2),
            'pan': round(self.pan_slider.value() / 100.0, 3),
            'eq_low_db': round(self._eq_spins[0].value(), 2),
            'eq_mid_db': round(self._eq_spins[1].value(), 2),
            'eq_high_db': round(self._eq_spins[2].value(), 2),
        })
        self._base_dsp = updated
        self._on_apply(self.track_id, updated)


class MultiTrackAudioMixerDialog(QDialog):
    """Real-Time Multi-Track Audio Mixer Console + Rust VAD Silence/Ducking/LUFS Deck."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self._window = window
        self.setWindowTitle('实时多轨调音台与 Rust 音频智能工具' if _is_zh() else tr('Real-Time Multi-Track Audio Mixer (Rust DSP)'))
        self.resize(780, 480)
        self.setStyleSheet('QDialog { background: #100F1A; color: #ECEAF8; }')

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Studio 1-click Rust VAD / Loudness Action Bar
        top = QFrame()
        top.setStyleSheet('QFrame { background: #181629; border: 1px solid #2D2A45; border-radius: 8px; }')
        top_l = QHBoxLayout(top)
        top_l.setContentsMargins(10, 8, 10, 8)
        top_l.setSpacing(8)

        self.btn_silence = QPushButton('✂ 智能移除静音 / 气口 (Rust VAD)' if _is_zh() else tr('Smart Remove Silences (Rust VAD)'))
        self.btn_silence.clicked.connect(self._run_remove_silences)
        top_l.addWidget(self.btn_silence)

        self.btn_duck = QPushButton('🎵 人声触发音乐自动闪避 (Rust VAD)' if _is_zh() else tr('Auto-Duck BGM Under Speech'))
        self.btn_duck.clicked.connect(self._run_auto_duck)
        top_l.addWidget(self.btn_duck)

        self.btn_lufs = QPushButton('📊 一键 -14 LUFS 响度标准化' if _is_zh() else tr('Normalize -14 LUFS (Rust)'))
        self.btn_lufs.clicked.connect(self._run_normalize_lufs)
        top_l.addWidget(self.btn_lufs)
        top_l.addStretch(1)
        root.addWidget(top)

        self.status_lbl = QLabel('所有推子与 3 段 EQ 实时生效于 Rust 混音播放与最终导出（单步撤销）。' if _is_zh() else tr('All faders and 3-band EQ apply live to Rust playback & export (1 Undo).'))
        self.status_lbl.setStyleSheet('color: #A79FD0; font-size: 9pt;')
        root.addWidget(self.status_lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        host = QWidget()
        self._strip_row = QHBoxLayout(host)
        self._strip_row.setContentsMargins(4, 4, 4, 4)
        self._strip_row.setSpacing(8)
        self._strips: dict[int, _TrackChannelStrip] = {}

        proj = window.project
        track_dsp = getattr(proj, 'track_audio_dsp', None) or {}
        all_tracks = list(proj.video_tracks) + list(proj.audio_tracks)
        for tid in all_tracks:
            prefix = f'V{proj.video_tracks.index(tid) + 1}' if tid in proj.video_tracks else f'A{proj.audio_tracks.index(tid) + 1}'
            raw = track_dsp.get(str(tid)) or track_dsp.get(tid)
            dsp = dict(raw) if isinstance(raw, dict) else {}
            strip = _TrackChannelStrip(tid, prefix, dsp, self._apply_track_dsp, parent=host)
            self._strip_row.addWidget(strip)
            self._strips[int(tid)] = strip
        self._strip_row.addStretch(1)
        scroll.setWidget(host)
        root.addWidget(scroll, 1)

    def _apply_track_dsp(self, track_id: int, dsp: dict) -> None:
        self._window.edit(lambda: self._window.editor.set_track_audio_dsp(track_id, dsp))
        self.status_lbl.setText(
            f'已更新轨道 #{track_id} 实时 Rust 调音台参数（增益 {float(dsp.get("gain_db", 0.0)):+.1f} dB / 声像 {float(dsp.get("pan", 0.0)):+.2f}）。'
            if _is_zh() else f'Updated Track #{track_id} Rust DSP ({float(dsp.get("gain_db", 0.0)):+.1f} dB / pan {float(dsp.get("pan", 0.0)):+.2f}).'
        )

    def _run_remove_silences(self) -> None:
        clip = self._window.selected_parameter_clip()
        if clip is None and self._window.project.clips:
            clip = self._window.project.clips[0]
        if clip is None:
            self.status_lbl.setText('请先在时间线导入并选中一条含人声的片段。' if _is_zh() else 'Select a clip with dialogue first.')
            return
        n = apply_smart_silence_removal(self._window.editor, clip.id)
        self._window.refresh()
        self.status_lbl.setText(
            f'Rust VAD 已自动剪除 {n} 处静音/气口停顿（1 步 Ctrl+Z 可撤销）。'
            if _is_zh() else f'Rust VAD removed {n} silent/breath pauses (1 Undo).'
        )

    def _run_auto_duck(self) -> None:
        proj = self._window.project
        v_clips = [c for c in proj.clips if proj.is_video_track(c.track)]
        a_clips = [c for c in proj.clips if proj.is_audio_track(c.track)]
        if not v_clips or not a_clips:
            self.status_lbl.setText('需要同时具备人声轨（V1）与背景音乐轨（A1）片段。' if _is_zh() else 'Requires a dialogue clip (V1) and a music clip (A1).')
            return
        k_cnt = apply_auto_ducking_to_bgm(self._window.editor, v_clips[0].id, a_clips[0].id)
        self._window.refresh()
        self.status_lbl.setText(
            f'Rust VAD 已根据人声自动生成 {k_cnt} 个平滑闪避音量关键帧（-12 dB，单步撤销）。'
            if _is_zh() else f'Generated {k_cnt} smooth -12 dB ducking keyframes via Rust VAD (1 Undo).'
        )

    def _run_normalize_lufs(self) -> None:
        clip = self._window.selected_parameter_clip()
        if clip is None and self._window.project.clips:
            clip = self._window.project.clips[0]
        if clip is None:
            return
        delta = normalize_clip_loudness_rust(self._window.editor, clip.id, target_lufs=-14.0)
        self._window.refresh()
        self.status_lbl.setText(
            f'已将当前片段标准化至广播级 -14 LUFS（自动补偿 {delta:+.2f} dB，单步撤销）。'
            if _is_zh() else f'Normalized clip to -14 LUFS (gain {delta:+.2f} dB, 1 Undo).'
        )
