//! Real-time 48 kHz stereo multi-track audio mixer, 3-band biquad EQ,
//! noise gate, soft-knee compressor, equal-power pan, brickwall limiter,
//! and real-time Peak / RMS / K-weighted Momentary LUFS metering.
//!
//! Strictly bounded, zero-allocation per-block audio DSP for CutCat Studio.

use std::f32::consts::PI;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct AudioMeterOut {
    pub peak_l: f32,
    pub peak_r: f32,
    pub rms_l: f32,
    pub rms_r: f32,
    pub lufs_m: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TrackDspParamsC {
    pub gain_db: f32,
    pub pan: f32,          // -1.0 (L) .. +1.0 (R)
    pub low_db: f32,       // 120 Hz low shelf (-18..+18)
    pub mid_db: f32,       // 1200 Hz peaking EQ (-18..+18)
    pub high_db: f32,      // 6500 Hz high shelf (-18..+18)
    pub gate_thresh_db: f32, // <= -79 disables gate
    pub comp_thresh_db: f32, // >= -0.1 disables comp
    pub comp_ratio: f32,     // 1.0 .. 12.0
    pub limiter_db: f32,     // e.g. -0.5 dBFS
}

impl Default for TrackDspParamsC {
    fn default() -> Self {
        Self {
            gain_db: 0.0,
            pan: 0.0,
            low_db: 0.0,
            mid_db: 0.0,
            high_db: 0.0,
            gate_thresh_db: -96.0,
            comp_thresh_db: 0.0,
            comp_ratio: 1.0,
            limiter_db: -0.5,
        }
    }
}

#[derive(Copy, Clone)]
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
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    fn low_shelf(sr: f32, freq: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::identity();
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr.max(8000.0)).clamp(0.001, 0.45);
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w * 0.70710678;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0.max(1e-6);
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    fn peaking(sr: f32, freq: f32, q: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::identity();
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr.max(8000.0)).clamp(0.001, 0.45);
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w / (2.0 * q.max(0.2));
        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w;
        let a2 = 1.0 - alpha / a;
        let inv_a0 = 1.0 / a0.max(1e-6);
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    fn high_shelf(sr: f32, freq: f32, gain_db: f32) -> Self {
        if gain_db.abs() < 0.05 {
            return Self::identity();
        }
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (freq / sr.max(8000.0)).clamp(0.001, 0.45);
        let cos_w = w0.cos();
        let sin_w = w0.sin();
        let alpha = sin_w * 0.70710678;
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha;
        let inv_a0 = 1.0 / a0.max(1e-6);
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
        }
    }

    #[inline(always)]
    fn process_stereo(&mut self, l: f32, r: f32) -> (f32, f32) {
        let yl = self.b0 * l + self.z1_l;
        self.z1_l = self.b1 * l - self.a1 * yl + self.z2_l;
        self.z2_l = self.b2 * l - self.a2 * yl;

        let yr = self.b0 * r + self.z1_r;
        self.z1_r = self.b1 * r - self.a1 * yr + self.z2_r;
        self.z2_r = self.b2 * r - self.a2 * yr;
        (yl, yr)
    }
}

#[inline(always)]
fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db * 0.05)
}

#[inline(always)]
fn lin_to_db(v: f32) -> f32 {
    20.0 * v.max(1e-7).log10()
}

/// Process a stereo interleaved float32 buffer in-place through 3-band EQ, gate,
/// soft-knee compressor, equal-power pan, gain, and brickwall soft limiter.
/// Returns real-time Peak / RMS / K-weighted Momentary LUFS meter readings.
pub fn process_track_dsp_inplace(
    stereo: &mut [f32],
    sample_rate: u32,
    params: &TrackDspParamsC,
) -> AudioMeterOut {
    let n_frames = stereo.len() / 2;
    if n_frames == 0 {
        return AudioMeterOut {
            lufs_m: -70.0,
            ..Default::default()
        };
    }

    let sr = sample_rate.max(8000) as f32;
    let mut low = Biquad::low_shelf(sr, 120.0, params.low_db.clamp(-18.0, 18.0));
    let mut mid = Biquad::peaking(sr, 1200.0, 1.0, params.mid_db.clamp(-18.0, 18.0));
    let mut high = Biquad::high_shelf(sr, 6500.0, params.high_db.clamp(-18.0, 18.0));

    let use_eq = params.low_db.abs() >= 0.05
        || params.mid_db.abs() >= 0.05
        || params.high_db.abs() >= 0.05;
    let use_gate = params.gate_thresh_db > -79.0;
    let use_comp = params.comp_ratio > 1.02 && params.comp_thresh_db < -0.1;

    let gain = db_to_lin(params.gain_db.clamp(-60.0, 24.0));
    let pan = params.pan.clamp(-1.0, 1.0);
    let angle = (pan + 1.0) * (PI * 0.25);
    let pan_l = angle.cos() * std::f32::consts::SQRT_2;
    let pan_r = angle.sin() * std::f32::consts::SQRT_2;

    let lim_ceil = db_to_lin(params.limiter_db.clamp(-12.0, -0.05));
    let attack_c = (-1.0 / (0.008 * sr)).exp();
    let release_c = (-1.0 / (0.090 * sr)).exp();
    let gate_att = (-1.0 / (0.004 * sr)).exp();
    let gate_rel = (-1.0 / (0.065 * sr)).exp();

    let mut env = 0.0f32;
    let mut gate_gain = 1.0f32;
    let mut peak_l = 0.0f32;
    let mut peak_r = 0.0f32;
    let mut sum_sq_l = 0.0f64;
    let mut sum_sq_r = 0.0f64;

    // Simple ITU-R BS.1770 high-shelf approximation (+4 dB @ 1.5kHz) for momentary LUFS
    let mut k_weight = Biquad::high_shelf(sr, 1500.0, 4.0);
    let mut k_sum_sq = 0.0f64;

    for i in 0..n_frames {
        let mut l = stereo[2 * i];
        let mut r = stereo[2 * i + 1];

        if use_eq {
            let (l1, r1) = low.process_stereo(l, r);
            let (l2, r2) = mid.process_stereo(l1, r1);
            let (l3, r3) = high.process_stereo(l2, r2);
            l = l3;
            r = r3;
        }

        let level = l.abs().max(r.abs());
        if level > env {
            env = attack_c * env + (1.0 - attack_c) * level;
        } else {
            env = release_c * env + (1.0 - release_c) * level;
        }

        if use_gate {
            let env_db = lin_to_db(env);
            let target = if env_db < params.gate_thresh_db {
                0.04
            } else {
                1.0
            };
            let coeff = if target > gate_gain { gate_att } else { gate_rel };
            gate_gain = coeff * gate_gain + (1.0 - coeff) * target;
            l *= gate_gain;
            r *= gate_gain;
        }

        if use_comp {
            let env_db = lin_to_db(env);
            let knee = 4.0f32;
            let over = env_db - params.comp_thresh_db;
            let ratio = params.comp_ratio.clamp(1.0, 12.0);
            let reduction_db = if over <= -knee * 0.5 {
                0.0
            } else if over < knee * 0.5 {
                let x = over + knee * 0.5;
                (1.0 - 1.0 / ratio) * (x * x) / (2.0 * knee)
            } else {
                over * (1.0 - 1.0 / ratio)
            };
            if reduction_db > 0.001 {
                let g = db_to_lin(-reduction_db);
                l *= g;
                r *= g;
            }
        }

        l *= gain * pan_l;
        r *= gain * pan_r;

        // Soft brickwall limiter
        if l.abs() > lim_ceil {
            l = l.signum() * (lim_ceil * (l.abs() / lim_ceil).tanh().max(0.95));
        }
        if r.abs() > lim_ceil {
            r = r.signum() * (lim_ceil * (r.abs() / lim_ceil).tanh().max(0.95));
        }
        l = l.clamp(-0.999, 0.999);
        r = r.clamp(-0.999, 0.999);

        stereo[2 * i] = l;
        stereo[2 * i + 1] = r;

        peak_l = peak_l.max(l.abs());
        peak_r = peak_r.max(r.abs());
        sum_sq_l += (l as f64) * (l as f64);
        sum_sq_r += (r as f64) * (r as f64);

        let (kl, kr) = k_weight.process_stereo(l, r);
        k_sum_sq += (kl as f64) * (kl as f64) + (kr as f64) * (kr as f64);
    }

    let inv_n = 1.0 / (n_frames as f64);
    let rms_l = (sum_sq_l * inv_n).sqrt() as f32;
    let rms_r = (sum_sq_r * inv_n).sqrt() as f32;
    let mean_k = (k_sum_sq * inv_n).max(1e-12);
    let lufs_m = (-0.691 + 10.0 * mean_k.log10()).clamp(-70.0, 0.0) as f32;

    AudioMeterOut {
        peak_l,
        peak_r,
        rms_l,
        rms_r,
        lufs_m,
    }
}

/// Mix a stereo source slice into an accumulator stereo buffer with per-sample linear
/// gain ramp (`gain_start -> gain_end`) and equal-power stereo pan.
pub fn mix_add_stereo_ramp(
    src_stereo: &[f32],
    dst_stereo: &mut [f32],
    gain_start: f32,
    gain_end: f32,
    pan: f32,
) {
    let n = (src_stereo.len() / 2).min(dst_stereo.len() / 2);
    if n == 0 {
        return;
    }
    let p = pan.clamp(-1.0, 1.0);
    let angle = (p + 1.0) * (PI * 0.25);
    let pan_l = angle.cos() * std::f32::consts::SQRT_2;
    let pan_r = angle.sin() * std::f32::consts::SQRT_2;
    let inv_n = if n > 1 { 1.0 / ((n - 1) as f32) } else { 0.0 };
    let dg = gain_end - gain_start;
    for i in 0..n {
        let g = gain_start + dg * (i as f32) * inv_n;
        dst_stereo[2 * i] += src_stereo[2 * i] * g * pan_l;
        dst_stereo[2 * i + 1] += src_stereo[2 * i + 1] * g * pan_r;
    }
}

/// Apply piecewise-linear dB volume envelope keyframes (`times_sec`, `gains_db`)
/// to an interleaved stereo float32 buffer starting at `block_start_sec`.
pub fn apply_volume_envelope_inplace(
    stereo: &mut [f32],
    sample_rate: u32,
    block_start_sec: f64,
    key_times: &[f64],
    key_dbs: &[f32],
) {
    let n = stereo.len() / 2;
    if n == 0 || key_times.is_empty() || key_times.len() != key_dbs.len() {
        return;
    }
    let inv_sr = 1.0 / (sample_rate.max(8000) as f64);
    let mut k_idx = 0usize;
    let last_k = key_times.len() - 1;
    for i in 0..n {
        let t = block_start_sec + (i as f64) * inv_sr;
        while k_idx < last_k && key_times[k_idx + 1] <= t {
            k_idx += 1;
        }
        let db = if t <= key_times[0] {
            key_dbs[0]
        } else if k_idx >= last_k {
            key_dbs[last_k]
        } else {
            let t0 = key_times[k_idx];
            let t1 = key_times[k_idx + 1];
            let frac = ((t - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0) as f32;
            key_dbs[k_idx] + (key_dbs[k_idx + 1] - key_dbs[k_idx]) * frac
        };
        let g = if db <= -59.5 { 0.0 } else { db_to_lin(db.clamp(-60.0, 24.0)) };
        stereo[2 * i] *= g;
        stereo[2 * i + 1] *= g;
    }
}
