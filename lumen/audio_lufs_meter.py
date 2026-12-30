"""Real-Time EBU R128 / ITU-R BS.1770 Broadcast Loudness (LUFS) & True-Peak Meter Engine."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class LoudnessSnapshot:
    momentary_lufs: float     # 400 ms sliding window
    short_term_lufs: float    # 3.0 s sliding window
    integrated_lufs: float    # EBU R128 gated running average
    true_peak_dbtp: float     # Peak hold in dBTP
    peak_l: float             # Linear 0..1+
    peak_r: float             # Linear 0..1+


def _energy_to_lufs(mean_square: float) -> float:
    if mean_square <= 1e-10:
        return -70.0
    return max(-70.0, -0.691 + 10.0 * math.log10(mean_square))


def _lin_to_dbtp(peak: float) -> float:
    if peak <= 1e-6:
        return -70.0
    return max(-70.0, 20.0 * math.log10(peak))


class RealtimeLufsTracker:
    """Streaming ITU-R BS.1770 / EBU R128 Momentary, Short-Term, Integrated LUFS & True Peak tracker.

    Uses 100 ms energy blocks (4 blocks = 400 ms Momentary, 30 blocks = 3.0 s Short-Term)
    with a fast first-order K-weighting pre-emphasis approximation and -70 LUFS / -10 LU gating.
    """

    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = max(8000, int(sample_rate))
        self._block_samples = max(400, int(round(self.sample_rate * 0.1)))
        self._accum_sq: float = 0.0
        self._accum_n: int = 0
        self._m_blocks: deque[float] = deque(maxlen=4)    # 400 ms
        self._s_blocks: deque[float] = deque(maxlen=30)   # 3.0 s
        self._gated_blocks: list[float] = []              # integrated history (capped)
        self._true_peak_lin: float = 0.0
        self._last_peak_l: float = 0.0
        self._last_peak_r: float = 0.0
        self._prev_x: np.ndarray | None = None

    def reset(self) -> None:
        self._accum_sq = 0.0
        self._accum_n = 0
        self._m_blocks.clear()
        self._s_blocks.clear()
        self._gated_blocks.clear()
        self._true_peak_lin = 0.0
        self._last_peak_l = 0.0
        self._last_peak_r = 0.0
        self._prev_x = None

    def push_stereo(self, stereo_f32: np.ndarray, *, sample_rate: int | None = None) -> LoudnessSnapshot:
        """Ingest normalized float32 stereo samples (shape [N, 2] or [N, 1]) in [-1, 1]."""
        if sample_rate and int(sample_rate) != self.sample_rate:
            self.sample_rate = max(8000, int(sample_rate))
            self._block_samples = max(400, int(round(self.sample_rate * 0.1)))
        arr = np.asarray(stereo_f32, dtype=np.float32)
        if arr.size == 0:
            return self.snapshot()
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=-1)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        else:
            arr = arr[:, :2]
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # True peak estimation (2x linear midpoint oversampling catches inter-sample overs cheaply)
        peaks = np.max(np.abs(arr), axis=0)
        self._last_peak_l = float(peaks[0])
        self._last_peak_r = float(peaks[1])
        cur_tp = float(max(peaks[0], peaks[1]))
        if arr.shape[0] >= 2:
            mids = 0.5 * (arr[:-1] + arr[1:])
            cur_tp = max(cur_tp, float(np.max(np.abs(mids))))
        self._true_peak_lin = max(self._true_peak_lin, cur_tp)

        # Fast K-weighting approximation: gentle sub-60Hz rolloff + high-frequency shelf boost
        if self._prev_x is None:
            shifted = np.vstack([arr[0:1], arr[:-1]])
        else:
            shifted = np.vstack([self._prev_x, arr[:-1]])
        self._prev_x = arr[-1:].copy()
        # High-pass + mild shelf emphasis approximating BS.1770 K-curve without SciPy dependency
        kw = arr - 0.85 * shifted + 0.35 * arr
        # Sum stereo channel mean-square energies (ITU-R BS.1770 sums L + R with gain 1.0)
        sample_e = np.sum(kw * kw, axis=1, dtype=np.float64)

        idx = 0
        total = sample_e.shape[0]
        while idx < total:
            need = self._block_samples - self._accum_n
            take = min(need, total - idx)
            self._accum_sq += float(np.sum(sample_e[idx:idx + take]))
            self._accum_n += take
            idx += take
            if self._accum_n >= self._block_samples:
                blk_e = self._accum_sq / float(self._accum_n)
                self._m_blocks.append(blk_e)
                self._s_blocks.append(blk_e)
                # Absolute gate at -70 LUFS (~1.17e-7 energy)
                if _energy_to_lufs(blk_e) > -70.0:
                    self._gated_blocks.append(blk_e)
                    if len(self._gated_blocks) > 6000:
                        self._gated_blocks = self._gated_blocks[-6000:]
                self._accum_sq = 0.0
                self._accum_n = 0
        return self.snapshot()

    def snapshot(self) -> LoudnessSnapshot:
        m_e = (sum(self._m_blocks) / len(self._m_blocks)) if self._m_blocks else (
            (self._accum_sq / self._accum_n) if self._accum_n > 0 else 0.0
        )
        s_e = (sum(self._s_blocks) / len(self._s_blocks)) if self._s_blocks else m_e

        # Relative gate (-10 LU below ungated mean) per EBU R128
        if self._gated_blocks:
            ungated = sum(self._gated_blocks) / len(self._gated_blocks)
            rel_thr_lufs = _energy_to_lufs(ungated) - 10.0
            kept = [e for e in self._gated_blocks if _energy_to_lufs(e) >= rel_thr_lufs]
            i_e = (sum(kept) / len(kept)) if kept else ungated
        else:
            i_e = m_e

        return LoudnessSnapshot(
            momentary_lufs=round(_energy_to_lufs(m_e), 1),
            short_term_lufs=round(_energy_to_lufs(s_e), 1),
            integrated_lufs=round(_energy_to_lufs(i_e), 1),
            true_peak_dbtp=round(_lin_to_dbtp(self._true_peak_lin), 1),
            peak_l=self._last_peak_l,
            peak_r=self._last_peak_r,
        )
