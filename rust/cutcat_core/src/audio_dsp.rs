//! Native Rust Pitch-Preserving Time-Stretcher (WSOLA) & 3-Param Formant Voice Changer.
//!
//! Clean-room high-speed 48 kHz stereo audio DSP:
//! 1. Variable or constant time-ratio WSOLA (Waveform Similarity Overlap-Add) with normalized
//!    cross-correlation splice search -> preserves pitch cleanly across 0.25x..4.0x AND
//!    continuous logarithmic curve-speed maps without metallic phase-vocoder smearing on speech!
//! 2. Pitch shifting (`pitch_semitones`) via pitch-preserving WSOLA stretch by `2^(st/12)` followed
//!    by Catmull-Rom 4-point cubic Hermite resampling back to target length.
//! 3. Formant & timbre shaping (`formant_semitones`, `crispness`, `robot_mod`):
//!    - Dynamic vocal-tract spectral tilt / dual-band formant presence biquad shift
//!    - Harmonic exciter (`crispness`) for airy upper-mid/high clarity
//!    - Optional sci-fi ring-modulator (`robot_mod`) + soft lookahead peak limiter.

use std::f32::consts::PI;

#[inline]
fn hermite4(frac: f32, ym1: f32, y0: f32, y1: f32, y2: f32) -> f32 {
    let c0 = y0;
    let c1 = 0.5 * (y1 - ym1);
    let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

#[inline]
fn sample_stereo_cubic(interleaved: &[f32], frames: usize, pos: f64) -> (f32, f32) {
    if frames == 0 {
        return (0.0, 0.0);
    }
    let p = pos.clamp(0.0, (frames - 1) as f64);
    let i0 = p.floor() as isize;
    let frac = (p - i0 as f64) as f32;
    let get = |idx: isize| -> (f32, f32) {
        let c = idx.clamp(0, (frames - 1) as isize) as usize;
        (interleaved[c * 2], interleaved[c * 2 + 1])
    };
    let (l_m1, r_m1) = get(i0 - 1);
    let (l_0, r_0) = get(i0);
    let (l_1, r_1) = get(i0 + 1);
    let (l_2, r_2) = get(i0 + 2);
    (
        hermite4(frac, l_m1, l_0, l_1, l_2),
        hermite4(frac, r_m1, r_0, r_1, r_2),
    )
}

/// Variable time-map WSOLA time-stretcher producing `out_frames` stereo samples.
/// `source_frame_map` has length `out_frames` (or 0 for linear uniform stretch across `in_frames`),
/// mapping each output sample index `k` to its target center frame in `input_stereo`.
pub fn wsola_stretch_stereo(
    input_stereo: &[f32],
    in_frames: usize,
    out_frames: usize,
    sample_rate: u32,
    source_frame_map: Option<&[f64]>,
    fast_mode: bool,
) -> Vec<f32> {
    if out_frames == 0 {
        return Vec::new();
    }
    if in_frames == 0 {
        return vec![0.0; out_frames * 2];
    }
    if in_frames == out_frames && source_frame_map.is_none() {
        return input_stereo[..in_frames * 2].to_vec();
    }

    // 30 ms Hann window (1440 samples @ 48 kHz), 15 ms synthesis hop (50% COLA overlap)
    let sr = sample_rate.max(8000) as usize;
    let win_len = ((sr * 30) / 1000).max(256) & !1;
    let hop_syn = win_len / 2;
    let search_radius = if fast_mode {
        ((sr * 6) / 1000).max(48)
    } else {
        ((sr * 12) / 1000).max(96)
    };
    let search_step = if fast_mode { 4 } else { 2 };

    let mut hann = vec![0.0_f32; win_len];
    for (i, w) in hann.iter_mut().enumerate() {
        let phase = (PI * i as f32) / (win_len as f32);
        let s = phase.sin();
        *w = s * s; // sin^2 Hann guarantees exact 1.0 COLA sum at 50% hop!
    }

    let mut out = vec![0.0_f32; (out_frames + win_len) * 2];
    let mut norm = vec![0.0_f32; out_frames + win_len];

    let map_at = |out_pos: usize| -> isize {
        let clamped_out = out_pos.min(out_frames.saturating_sub(1));
        if let Some(m) = source_frame_map {
            if !m.is_empty() {
                let idx = clamped_out.min(m.len() - 1);
                return (m[idx].round() as isize).clamp(0, in_frames.saturating_sub(1) as isize);
            }
        }
        let ratio = (in_frames.saturating_sub(1)) as f64 / (out_frames.max(1)) as f64;
        ((clamped_out as f64 * ratio).round() as isize).clamp(0, in_frames.saturating_sub(1) as isize)
    };

    let mut syn_pos = 0_usize;
    let mut expected_in: Option<isize> = None;

    while syn_pos < out_frames {
        let target_in = map_at(syn_pos);
        let chosen_in = if let Some(exp_in) = expected_in {
            // Search around `target_in` for highest waveform correlation with natural continuation `exp_in`
            let lo = (target_in - search_radius as isize).max(0);
            let hi = (target_in + search_radius as isize)
                .min((in_frames as isize - win_len as isize).max(0));
            if hi <= lo || exp_in < 0 || (exp_in as usize + hop_syn) >= in_frames {
                target_in.clamp(0, (in_frames as isize - 1).max(0))
            } else {
                let corr_len = (hop_syn / 2).min(256).max(32);
                let ref_base = exp_in as usize;
                let mut best_pos = target_in.clamp(lo, hi);
                let mut best_score = f32::NEG_INFINITY;
                let mut cand = lo;
                while cand <= hi {
                    let c_base = cand as usize;
                    let mut dot = 0.0_f32;
                    let mut e_cand = 1e-6_f32;
                    let mut k = 0;
                    while k < corr_len && (ref_base + k) < in_frames && (c_base + k) < in_frames {
                        let r_mono = input_stereo[(ref_base + k) * 2] + input_stereo[(ref_base + k) * 2 + 1];
                        let c_mono = input_stereo[(c_base + k) * 2] + input_stereo[(c_base + k) * 2 + 1];
                        dot += r_mono * c_mono;
                        e_cand += c_mono * c_mono;
                        k += 2;
                    }
                    // Gentle distance penalty keeps transient timing tight
                    let dist_pen = ((cand - target_in).abs() as f32) / (search_radius as f32) * 0.04;
                    let score = (dot / e_cand.sqrt()) - dist_pen;
                    if score > best_score {
                        best_score = score;
                        best_pos = cand;
                    }
                    cand += search_step;
                }
                best_pos
            }
        } else {
            target_in.clamp(0, (in_frames as isize - 1).max(0))
        };

        // Overlap-add window
        for i in 0..win_len {
            let dst = syn_pos + i;
            if dst >= out_frames + hop_syn {
                break;
            }
            let src = (chosen_in + i as isize).clamp(0, in_frames as isize - 1) as usize;
            let w = hann[i];
            out[dst * 2] += input_stereo[src * 2] * w;
            out[dst * 2 + 1] += input_stereo[src * 2 + 1] * w;
            norm[dst] += w;
        }

        expected_in = Some(chosen_in + hop_syn as isize);
        syn_pos += hop_syn;
    }

    let mut final_out = vec![0.0_f32; out_frames * 2];
    for i in 0..out_frames {
        let n = norm[i];
        if n > 1e-4 {
            let inv = 1.0 / n;
            final_out[i * 2] = out[i * 2] * inv;
            final_out[i * 2 + 1] = out[i * 2 + 1] * inv;
        } else {
            let s = map_at(i) as usize;
            final_out[i * 2] = input_stereo[s * 2];
            final_out[i * 2 + 1] = input_stereo[s * 2 + 1];
        }
    }
    final_out
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1_l: f32,
    z2_l: f32,
    z1_r: f32,
    z2_r: f32,
}

impl Biquad {
    fn peaking(sr: f32, freq: f32, q: f32, gain_db: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).clamp(0.002, 0.48);
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let cos_w0 = w0.cos();
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    fn high_shelf(sr: f32, freq: f32, gain_db: f32) -> Self {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr).clamp(0.005, 0.48);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() * 0.5 * 2.0_f32.sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let yl = self.b0 * l + self.z1_l;
        self.z1_l = self.b1 * l - self.a1 * yl + self.z2_l;
        self.z2_l = self.b2 * l - self.a2 * yl;

        let yr = self.b0 * r + self.z1_r;
        self.z1_r = self.b1 * r - self.a1 * yr + self.z2_r;
        self.z2_r = self.b2 * r - self.a2 * yr;
        (yl, yr)
    }
}

/// Complete high-speed Rust audio stretch + 3-parameter voice changer pipeline.
/// - Preserves pitch when time-stretching (constant ratio OR curve-speed `source_frame_map`).
/// - Shifts pitch by `pitch_semitones` (-12..+12) cleanly.
/// - Shifts vocal formant envelope (`formant_semitones` -6..+6) + harmonic exciter (`crispness` 0..1)
///   + optional robot ring modulation (`robot_mod` 0..1) + soft peak ceiling (`limiter_db`).
pub fn process_stretch_and_voice(
    input_stereo: &[f32],
    in_frames: usize,
    out_frames: usize,
    sample_rate: u32,
    source_frame_map: Option<&[f64]>,
    pitch_semitones: f32,
    formant_semitones: f32,
    crispness: f32,
    robot_mod: f32,
    limiter_db: f32,
    fast_mode: bool,
) -> Vec<f32> {
    if out_frames == 0 {
        return Vec::new();
    }
    let pitch_ratio = 2.0_f64.powf((pitch_semitones.clamp(-24.0, 24.0) as f64) / 12.0);
    let need_pitch = (pitch_ratio - 1.0).abs() > 1e-3;

    // If shifting pitch by `pitch_ratio`, we WSOLA-stretch to `round(out_frames * pitch_ratio)`
    // and then cubic-resample to `out_frames`, changing pitch by `pitch_ratio` while landing on exact `out_frames`!
    let wsola_target_frames = if need_pitch {
        ((out_frames as f64 * pitch_ratio).round() as usize).max(1)
    } else {
        out_frames
    };

    let stretched = if need_pitch && source_frame_map.is_some() {
        let map = source_frame_map.unwrap();
        let mut rescaled_map = Vec::with_capacity(wsola_target_frames);
        let denom = (wsola_target_frames.saturating_sub(1)).max(1) as f64;
        let m_max = (map.len().saturating_sub(1)) as f64;
        for i in 0..wsola_target_frames {
            let pos = (i as f64 / denom) * m_max;
            let i0 = (pos.floor() as usize).min(map.len() - 1);
            let i1 = (i0 + 1).min(map.len() - 1);
            let f = pos - i0 as f64;
            rescaled_map.push(map[i0] * (1.0 - f) + map[i1] * f);
        }
        wsola_stretch_stereo(
            input_stereo,
            in_frames,
            wsola_target_frames,
            sample_rate,
            Some(&rescaled_map),
            fast_mode,
        )
    } else {
        wsola_stretch_stereo(
            input_stereo,
            in_frames,
            wsola_target_frames,
            sample_rate,
            source_frame_map,
            fast_mode,
        )
    };

    let mut pcm = if need_pitch {
        let mut resampled = vec![0.0_f32; out_frames * 2];
        let step = (wsola_target_frames.saturating_sub(1)) as f64 / (out_frames.saturating_sub(1).max(1)) as f64;
        for i in 0..out_frames {
            let (l, r) = sample_stereo_cubic(&stretched, wsola_target_frames, i as f64 * step);
            resampled[i * 2] = l;
            resampled[i * 2 + 1] = r;
        }
        resampled
    } else {
        stretched
    };

    // Compensate formant displacement caused by resampling + apply explicit user `formant_semitones`
    // Effective relative formant shift needed = formant_semitones - pitch_semitones * 0.45
    let sr_f = sample_rate.max(8000) as f32;
    let net_formant = formant_semitones.clamp(-12.0, 12.0) - pitch_semitones.clamp(-12.0, 12.0) * 0.35;
    let need_formant = net_formant.abs() > 0.08;
    let crisp = crispness.clamp(0.0, 1.0);
    let robot = robot_mod.clamp(0.0, 1.0);
    let ceiling = 10.0_f32.powf(limiter_db.clamp(-12.0, 0.0) / 20.0);

    if !need_formant && crisp < 1e-3 && robot < 1e-3 {
        // Still apply clean ceiling clamp to prevent WSOLA overlap peaks > 0 dBFS
        for s in &mut pcm {
            if s.abs() > ceiling {
                *s = ceiling * (*s / ceiling).tanh();
            }
        }
        return pcm;
    }

    // Dual-formant vocal tract biquad bank (chest resonance ~380 Hz vs vocal presence ~2450 Hz)
    let mut low_body = Biquad::peaking(sr_f, 360.0, 0.85, -net_formant * 1.15);
    let mut high_formant = Biquad::peaking(sr_f, 2550.0, 1.10, net_formant * 1.35);
    let mut air_shelf = Biquad::high_shelf(sr_f, 4800.0, crisp * 5.5);

    for i in 0..out_frames {
        let mut l = pcm[i * 2];
        let mut r = pcm[i * 2 + 1];

        if need_formant {
            let (l1, r1) = low_body.process(l, r);
            let (l2, r2) = high_formant.process(l1, r1);
            l = l2;
            r = r2;
        }
        if crisp >= 1e-3 {
            // Subtle soft-saturation harmonic generation + air shelf
            let drive = 1.0 + crisp * 0.45;
            let hl = (l * drive).tanh() - l;
            let hr = (r * drive).tanh() - r;
            let (sl, sr_s) = air_shelf.process(l + hl * 0.35, r + hr * 0.35);
            l = sl;
            r = sr_s;
        }
        if robot >= 1e-3 {
            let carrier = (2.0 * PI * 115.0 * (i as f32 / sr_f)).sin();
            let car2 = (2.0 * PI * 230.0 * (i as f32 / sr_f)).sin() * 0.35;
            let m = carrier + car2;
            l = l * (1.0 - robot) + (l * m) * robot;
            r = r * (1.0 - robot) + (r * m) * robot;
        }

        // Smooth soft-knee peak limiter
        if l.abs() > ceiling * 0.92 {
            l = ceiling * (l / ceiling).tanh();
        }
        if r.abs() > ceiling * 0.92 {
            r = ceiling * (r / ceiling).tanh();
        }
        pcm[i * 2] = l;
        pcm[i * 2 + 1] = r;
    }
    pcm
}
