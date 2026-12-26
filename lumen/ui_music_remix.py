"""Smart Music Remix / Auto-Retime & True Sidechain Ducking Dialog."""
from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtWidgets import (
    QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox,
    QPushButton, QTabWidget, QVBoxLayout, QWidget,
)

from .audio_sidechain import SidechainDuckSettings, render_sidechain_ducked_bgm
from .i18n import tr, tr_error
from .media import probe
from .music_remix import remix_music_to_duration


class MusicRemixAndSidechainDialog(QDialog):
    """2-tab Pro Audio Automation dialog: Smart Music Auto-Retime + True Sidechain Voice Ducking."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self.setWindowTitle(tr('Smart Music Remix & Sidechain Ducking'))
        self.resize(520, 320)

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # ── Tab 1: Smart Music Remix (Beat-Aware Auto-Retime) ────────────────
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        l1.addWidget(QLabel(tr('Automatically shorten or extend the selected music clip to match your exact timeline duration using beat-aligned crossfades (100% offline).')))
        f1 = QFormLayout()
        tl_sec = max(1.0, float(window.project.duration_frames) / max(1.0, float(window.project.fps)))
        self.target_sec = QDoubleSpinBox()
        self.target_sec.setRange(1.0, 1800.0)
        self.target_sec.setDecimals(2)
        self.target_sec.setSuffix(' s')
        self.target_sec.setValue(round(tl_sec, 2))
        f1.addRow(tr('Target music duration'), self.target_sec)
        l1.addLayout(f1)

        btn_remix = QPushButton(tr('Remix Selected Music Clip to Target Length'))
        btn_remix.clicked.connect(self._run_remix)
        l1.addWidget(btn_remix)
        l1.addStretch(1)
        tabs.addTab(t1, tr('Smart Music Remix'))

        # ── Tab 2: True Sidechain Voice Ducking ──────────────────────────────
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        l2.addWidget(QLabel(tr('Select 2 audio/video clips on different tracks (first = Voice key, second = Music BGM) to dynamically duck music syllable-by-syllable via FFmpeg sidechaincompress.')))
        f2 = QFormLayout()
        self.ratio_spin = QDoubleSpinBox()
        self.ratio_spin.setRange(2.0, 20.0)
        self.ratio_spin.setValue(6.0)
        self.ratio_spin.setSuffix(':1')
        self.release_spin = QDoubleSpinBox()
        self.release_spin.setRange(50.0, 2000.0)
        self.release_spin.setValue(320.0)
        self.release_spin.setSuffix(' ms')
        f2.addRow(tr('Ducking ratio'), self.ratio_spin)
        f2.addRow(tr('Release smoothness'), self.release_spin)
        l2.addLayout(f2)

        btn_sc = QPushButton(tr('Render Sidechain-Ducked BGM Track'))
        btn_sc.clicked.connect(self._run_sidechain)
        l2.addWidget(btn_sc)
        l2.addStretch(1)
        tabs.addTab(t2, tr('Sidechain Ducking'))

        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton(tr('Close'))
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        root.addLayout(row)

    def _run_remix(self):
        clip = self._window.selected_clip()
        if clip is None:
            QMessageBox.information(self, self.windowTitle(), tr('Select an audio or music clip on the timeline first.'))
            return
        media = next((m for m in self._window.project.media if m.id == clip.media_id), None)
        if media is None or not media.has_audio:
            QMessageBox.information(self, self.windowTitle(), tr('The selected clip has no audio stream.'))
            return
        target_s = float(self.target_sec.value())
        out_dir = Path(tempfile.gettempdir()) / 'cutcat_remix'
        out_wav = out_dir / f'{Path(media.path).stem}_remix_{int(round(target_s))}s.wav'
        try:
            summary = remix_music_to_duration(media.path, out_wav, target_s)
            m_new = probe(summary.output_path)
            def _commit():
                added = self._window.editor.add_media(m_new)
                track = self._window.project.audio_tracks[0]
                return self._window.editor.add_clip(added.id, track, 0)
            self._window.edit(_commit)
            self._window.statusBar().showMessage(
                tr('Remixed music to {sec:.1f}s (~{bpm:.0f} BPM, {splices} seamless splices).',
                   sec=summary.actual_seconds, bpm=summary.estimated_bpm, splices=summary.splice_count),
                6000,
            )
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))

    def _run_sidechain(self):
        ids = tuple(self._window.selected_clip_ids)
        if len(ids) != 2:
            QMessageBox.information(self, self.windowTitle(), tr('Shift-select exactly 2 audible clips: Voice clip and Music clip.'))
            return
        c1 = next((c for c in self._window.project.clips if c.id == ids[0]), None)
        c2 = next((c for c in self._window.project.clips if c.id == ids[1]), None)
        if c1 is None or c2 is None:
            return
        mm = {m.id: m for m in self._window.project.media}
        m1, m2 = mm.get(c1.media_id), mm.get(c2.media_id)
        if not (m1 and m2 and m1.has_audio and m2.has_audio):
            QMessageBox.information(self, self.windowTitle(), tr('Both selected clips must contain audio streams.'))
            return
        # Heuristic: audio-track clip is BGM, video-track clip is Voice (or second selected is BGM)
        if self._window.project.is_audio_track(c1.track) and self._window.project.is_video_track(c2.track):
            bgm_m, vox_m, start_f = m1, m2, c1.start
        else:
            vox_m, bgm_m, start_f = m1, m2, c2.start
        out_dir = Path(tempfile.gettempdir()) / 'cutcat_sidechain'
        out_wav = out_dir / f'{Path(bgm_m.path).stem}_ducked.wav'
        cfg = SidechainDuckSettings(ratio=float(self.ratio_spin.value()), release_ms=float(self.release_spin.value()))
        try:
            rendered = render_sidechain_ducked_bgm(bgm_m.path, vox_m.path, out_wav, cfg)
            m_new = probe(rendered)
            def _commit():
                added = self._window.editor.add_media(m_new)
                tid = self._window.editor.add_audio_track() if len(self._window.project.audio_tracks) < 2 else self._window.project.audio_tracks[-1]
                return self._window.editor.add_clip(added.id, tid, start_f)
            self._window.edit(_commit)
            self._window.statusBar().showMessage(tr('Rendered sidechain-ducked BGM onto audio track (single Undo).'), 5000)
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, self.windowTitle(), tr_error(exc))


def open_music_remix_dialog(window):
    dlg = MusicRemixAndSidechainDialog(window)
    dlg.exec()
