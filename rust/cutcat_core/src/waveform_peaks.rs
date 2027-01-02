//! Ultra-fast multi-LOD stereo audio waveform peak pyramid extractor in Rust.
//!
//! Computes exact `(min_val, max_val, rms)` triples per bin in a single cache-friendly
//! pass over interleaved stereo float32 PCM, eliminating Python waveform bottlenecks
//! on long-form 1-2 hour timelines.

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct PeakBinC {
    pub min_val: f32,
    pub max_val: f32,
    pub rms: f32,
}

/// Compute waveform peak bins from interleaved stereo (or mono when `channels == 1`) float32 PCM.
/// Writes up to `out_bins.len()` bins and returns the number of bins populated.
pub fn compute_waveform_peaks(
    pcm: &[f32],
    channels: usize,
    samples_per_bin: usize,
    out_bins: &mut [PeakBinC],
) -> usize {
    let ch = channels.max(1);
    let spb = samples_per_bin.max(1);
    let total_frames = pcm.len() / ch;
    if total_frames == 0 || out_bins.is_empty() {
        return 0;
    }
    let n_bins = ((total_frames + spb - 1) / spb).min(out_bins.len());
    for b in 0..n_bins {
        let f0 = b * spb;
        let f1 = (f0 + spb).min(total_frames);
        let mut mn = 1.0f32;
        let mut mx = -1.0f32;
        let mut sq = 0.0f64;
        let mut cnt = 0usize;
        for f in f0..f1 {
            let base = f * ch;
            let s = if ch >= 2 {
                0.5 * (pcm[base] + pcm[base + 1])
            } else {
                pcm[base]
            };
            if s < mn {
                mn = s;
            }
            if s > mx {
                mx = s;
            }
            sq += (s as f64) * (s as f64);
            cnt += 1;
        }
        if cnt == 0 {
            out_bins[b] = PeakBinC::default();
        } else {
            out_bins[b] = PeakBinC {
                min_val: mn.clamp(-1.0, 1.0),
                max_val: mx.clamp(-1.0, 1.0),
                rms: ((sq / (cnt as f64)).sqrt() as f32).clamp(0.0, 1.0),
            };
        }
    }
    n_bins
}

/// Downsample an existing peak array by factor 2 (for instant LOD pyramid generation).
pub fn downsample_peaks_2x(src: &[PeakBinC], dst: &mut [PeakBinC]) -> usize {
    let n = ((src.len() + 1) / 2).min(dst.len());
    for i in 0..n {
        let a = src[i * 2];
        if i * 2 + 1 < src.len() {
            let b = src[i * 2 + 1];
            dst[i] = PeakBinC {
                min_val: a.min_val.min(b.min_val),
                max_val: a.max_val.max(b.max_val),
                rms: ((0.5 * (a.rms * a.rms + b.rms * b.rms)).sqrt()).clamp(0.0, 1.0),
            };
        } else {
            dst[i] = a;
        }
    }
    n
}
