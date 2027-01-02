//! Fast Rust Voice Activity / Silence-Gap Detector & Broadcast Auto-Ducking Curve Generator.
//!
//! Powers 1-click Smart Silence / Breath-Pause Removal (with consonant-safe padding)
//! and automatic music ducking envelopes underneath dialogue tracks.

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct SilenceSpanC {
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Detect silent / breath-pause intervals in interleaved stereo (or mono) float32 PCM.
///
/// - `threshold_db`: energy threshold in dBFS (typical: -36.0 to -28.0 dB)
/// - `min_silence_sec`: minimum duration of silence to flag (typical: 0.35s)
/// - `pad_sec`: safety margin kept around speech boundaries so consonants aren't clipped (typical: 0.06s)
/// Returns number of spans written into `out_spans`.
pub fn detect_silence_ranges(
    pcm: &[f32],
    channels: usize,
    sample_rate: u32,
    threshold_db: f32,
    min_silence_sec: f64,
    pad_sec: f64,
    out_spans: &mut [SilenceSpanC],
) -> usize {
    let ch = channels.max(1);
    let sr = sample_rate.max(8000) as f64;
    let total_frames = pcm.len() / ch;
    if total_frames == 0 || out_spans.is_empty() {
        return 0;
    }

    // 10 ms analysis hop
    let hop = ((sr * 0.010).round() as usize).max(32);
    let n_windows = (total_frames + hop - 1) / hop;
    let enter_thresh = 10.0f32.powf(threshold_db.clamp(-80.0, -3.0) * 0.05);
    let exit_thresh = enter_thresh * 1.35; // hysteresis (+2.6 dB) avoids chatter

    let min_dur = min_silence_sec.max(0.08);
    let pad = pad_sec.clamp(0.0, min_dur * 0.4);

    let mut written = 0usize;
    let mut in_silence = false;
    let mut sil_start_w = 0usize;

    for w in 0..n_windows {
        let f0 = w * hop;
        let f1 = (f0 + hop).min(total_frames);
        let mut sq = 0.0f64;
        for f in f0..f1 {
            let base = f * ch;
            let s = if ch >= 2 {
                0.5 * (pcm[base] + pcm[base + 1])
            } else {
                pcm[base]
            };
            sq += (s as f64) * (s as f64);
        }
        let rms = ((sq / ((f1 - f0).max(1) as f64)).sqrt()) as f32;

        if !in_silence {
            if rms < enter_thresh {
                in_silence = true;
                sil_start_w = w;
            }
        } else if rms > exit_thresh {
            let raw_s = (sil_start_w * hop) as f64 / sr;
            let raw_e = (w * hop) as f64 / sr;
            if raw_e - raw_s >= min_dur {
                let adj_s = raw_s + pad;
                let adj_e = raw_e - pad;
                if adj_e > adj_s + 0.02 && written < out_spans.len() {
                    out_spans[written] = SilenceSpanC {
                        start_sec: adj_s,
                        end_sec: adj_e,
                    };
                    written += 1;
                }
            }
            in_silence = false;
        }
    }

    if in_silence {
        let raw_s = (sil_start_w * hop) as f64 / sr;
        let raw_e = (total_frames as f64) / sr;
        if raw_e - raw_s >= min_dur {
            let adj_s = raw_s + pad;
            let adj_e = raw_e;
            if adj_e > adj_s + 0.02 && written < out_spans.len() {
                out_spans[written] = SilenceSpanC {
                    start_sec: adj_s,
                    end_sec: adj_e,
                };
                written += 1;
            }
        }
    }

    written
}

/// Generate a smooth per-step dB ducking curve (in dB, 0.0 = full BGM, `duck_db` = ducked under speech)
/// sampled at `step_hz` (e.g. 20 Hz -> 50 ms resolution) from a dialogue track's PCM.
/// Writes up to `out_db.len()` points and returns the count written.
pub fn compute_auto_ducking_curve_db(
    dialogue_pcm: &[f32],
    channels: usize,
    sample_rate: u32,
    speech_thresh_db: f32,
    duck_db: f32,
    attack_sec: f32,
    release_sec: f32,
    step_hz: f32,
    out_db: &mut [f32],
) -> usize {
    let ch = channels.max(1);
    let sr = sample_rate.max(8000) as f64;
    let total_frames = dialogue_pcm.len() / ch;
    if total_frames == 0 || out_db.is_empty() {
        return 0;
    }

    let hz = step_hz.clamp(2.0, 100.0) as f64;
    let hop = ((sr / hz).round() as usize).max(64);
    let n_steps = ((total_frames + hop - 1) / hop).min(out_db.len());
    let thresh_lin = 10.0f32.powf(speech_thresh_db.clamp(-60.0, -6.0) * 0.05);
    let target_duck = duck_db.clamp(-36.0, 0.0);

    let dt = (1.0 / hz) as f32;
    let att_c = (-dt / attack_sec.max(0.02)).exp();
    let rel_c = (-dt / release_sec.max(0.08)).exp();

    // First pass: speech activity + 2-step lookahead so BGM ducks slightly BEFORE word onset
    let mut active = vec![false; n_steps];
    for s in 0..n_steps {
        let f0 = s * hop;
        let f1 = (f0 + hop).min(total_frames);
        let mut sq = 0.0f64;
        for f in f0..f1 {
            let base = f * ch;
            let v = if ch >= 2 {
                0.5 * (dialogue_pcm[base] + dialogue_pcm[base + 1])
            } else {
                dialogue_pcm[base]
            };
            sq += (v as f64) * (v as f64);
        }
        let rms = ((sq / ((f1 - f0).max(1) as f64)).sqrt()) as f32;
        if rms >= thresh_lin {
            let lo = s.saturating_sub(2);
            let hi = (s + 3).min(n_steps);
            for k in lo..hi {
                active[k] = true;
            }
        }
    }

    // Second pass: smooth attack/release envelope in dB
    let mut cur_db = 0.0f32;
    for s in 0..n_steps {
        let goal = if active[s] { target_duck } else { 0.0 };
        let c = if goal < cur_db { att_c } else { rel_c };
        cur_db = c * cur_db + (1.0 - c) * goal;
        out_db[s] = cur_db;
    }
    n_steps
}
