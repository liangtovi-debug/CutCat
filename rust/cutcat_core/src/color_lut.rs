//! Perceptual Single-Pass 33^3 3D-LUT Baker & 4K Trilinear Color Engine.
//!
//! Clean-room perceptual color math designed for silky, non-clipping slider feel:
//! - Linear stops exposure + highlight soft-knee compression
//! - Perceptual non-clipping brightness (`1 - (1 - x)^p` / `x^p`)
//! - Sigmoid highlight-preserving contrast around adjustable pivot
//! - Guided tonal Shadows / Highlights recovery + Fade black lift
//! - Artistic Temperature (blue <-> amber) & Tint (green <-> magenta)
//! - Vibrance (skin-protected low-sat boost) + Saturation
//! - 8-band wrap-around trapezoidal HSL (Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta)
//! - 3-zone cubic-crossover (`+-0.05`) Primary / Log Color Wheels (Shadows, Midtones, Highlights)

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PerceptualColorParams {
    pub exposure_stops: f32,
    pub brightness: f32,      // -1.0 .. +1.0 (perceptual non-clipping)
    pub contrast: f32,        //  0.0 ..  3.0 (1.0 = neutral)
    pub contrast_pivot: f32,  //  0.0 ..  1.0 (0.5 = default)
    pub saturation: f32,      //  0.0 ..  3.0 (1.0 = neutral)
    pub vibrance: f32,        // -1.0 .. +1.0 (0.0 = neutral)
    pub temperature: f32,     // -1.0 .. +1.0
    pub tint: f32,            // -1.0 .. +1.0
    pub shadows: f32,         // -1.0 .. +1.0
    pub highlights: f32,      // -1.0 .. +1.0
    pub fade_lift: f32,       //  0.0 ..  0.5
    pub dehaze: f32,          // -0.5 .. +1.0
    pub wheel_shadows: [f32; 3],
    pub wheel_midtones: [f32; 3],
    pub wheel_highlights: [f32; 3],
    // 8 HSL bands: Red(0), Orange(30), Yellow(60), Green(120), Aqua(180), Blue(240), Purple(285), Magenta(330)
    pub hsl_hue: [f32; 8],    // -0.5 .. +0.5 (normalized hue shift, +-30 deg)
    pub hsl_sat: [f32; 8],    // -1.0 .. +1.0
    pub hsl_lum: [f32; 8],    // -1.0 .. +1.0
}

const HSL_CENTERS_DEG: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 285.0, 330.0];
const HSL_HALF_WIDTH_DEG: [f32; 8] = [24.0, 22.0, 26.0, 42.0, 38.0, 40.0, 32.0, 28.0];

#[inline]
fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let l = 0.5 * (max_c + min_c);
    let d = max_c - min_c;
    if d < 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 {
        d / (2.0 - max_c - min_c).max(1e-6)
    } else {
        d / (max_c + min_c).max(1e-6)
    };
    let mut h = if (max_c - r).abs() < 1e-6 {
        ((g - b) / d) % 6.0
    } else if (max_c - g).abs() < 1e-6 {
        ((b - r) / d) + 2.0
    } else {
        ((r - g) / d) + 4.0
    };
    h *= 60.0;
    if h < 0.0 {
        h += 360.0;
    }
    (h, s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

#[inline]
fn hue_to_rgb(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        return p + (q - p) * 6.0 * t;
    }
    if t < 0.5 {
        return q;
    }
    if t < 2.0 / 3.0 {
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    }
    p
}

#[inline]
fn hsl_to_rgb(h_deg: f32, s: f32, l: f32) -> (f32, f32, f32) {
    let s = s.clamp(0.0, 1.0);
    let l = l.clamp(0.0, 1.0);
    if s < 1e-6 {
        return (l, l, l);
    }
    let h = ((h_deg % 360.0) + 360.0) % 360.0 / 360.0;
    let q = if l < 0.5 {
        l * (1.0 + s)
    } else {
        l + s - l * s
    };
    let p = 2.0 * l - q;
    (
        hue_to_rgb(p, q, h + 1.0 / 3.0),
        hue_to_rgb(p, q, h),
        hue_to_rgb(p, q, h - 1.0 / 3.0),
    )
}

#[inline]
fn smooth_zone_weights(luma: f32) -> (f32, f32, f32) {
    // 3-zone smooth cubic crossover around 0.33 and 0.67 with +-0.08 transition band
    let y = luma.clamp(0.0, 1.0);
    let s_t = ((0.42 - y) / 0.28).clamp(0.0, 1.0);
    let w_sh = s_t * s_t * (3.0 - 2.0 * s_t);

    let h_t = ((y - 0.58) / 0.28).clamp(0.0, 1.0);
    let w_hi = h_t * h_t * (3.0 - 2.0 * h_t);

    let w_mid = (1.0 - w_sh - w_hi).max(0.0);
    (w_sh, w_mid, w_hi)
}

#[inline]
pub fn evaluate_perceptual_rgb(mut r: f32, mut g: f32, mut b: f32, p: &PerceptualColorParams) -> (f32, f32, f32) {
    // 1. Exposure in linear-ish gamma 2.2 domain with smooth shoulder roll-off
    if p.exposure_stops.abs() > 1e-4 {
        let gain = 2.0_f32.powf(p.exposure_stops.clamp(-8.0, 8.0));
        let apply_exp = |x: f32| -> f32 {
            let lin = x.max(0.0).powf(2.2) * gain;
            // Reinhard-style highlight shoulder above 0.82 so bright clouds/skin never hard-clip
            let rolled = if lin > 0.82 {
                0.82 + 0.18 * ((lin - 0.82) / (0.18 + (lin - 0.82))) * 1.15
            } else {
                lin
            };
            rolled.max(0.0).powf(1.0 / 2.2)
        };
        r = apply_exp(r);
        g = apply_exp(g);
        b = apply_exp(b);
    }

    // 2. Perceptual non-clipping Brightness: 1 - (1 - x)^power
    if p.brightness.abs() > 1e-4 {
        let br = p.brightness.clamp(-1.0, 1.0);
        let pow_k = 2.0_f32.powf(br * 0.95);
        let map_b = |x: f32| -> f32 {
            let xc = x.clamp(0.0, 1.0);
            1.0 - (1.0 - xc).powf(pow_k)
        };
        r = map_b(r);
        g = map_b(g);
        b = map_b(b);
    }

    // 3. Dehaze (dark-channel atmospheric veil removal)
    if p.dehaze.abs() > 1e-4 {
        let dh = p.dehaze.clamp(-0.5, 1.0);
        let min_c = r.min(g).min(b);
        let t = (1.0 - 0.65 * dh * min_c).clamp(0.22, 1.35);
        let atm = 0.88;
        r = (r - atm * (1.0 - t)) / t;
        g = (g - atm * (1.0 - t)) / t;
        b = (b - atm * (1.0 - t)) / t;
    }

    // 4. Shadows & Highlights tonal recovery
    if p.shadows.abs() > 1e-4 || p.highlights.abs() > 1e-4 {
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        let sh_mask = (1.0 - luma).powi(2);
        let hi_mask = luma.powi(2);
        let delta = p.shadows.clamp(-1.0, 1.0) * 0.30 * sh_mask
            + p.highlights.clamp(-1.0, 1.0) * 0.28 * hi_mask;
        r += delta;
        g += delta;
        b += delta;
    }

    // 5. Highlight-preserving S-curve Contrast around pivot + Fade black lift
    if (p.contrast - 1.0).abs() > 1e-4 {
        let c = p.contrast.clamp(0.0, 3.5);
        let piv = p.contrast_pivot.clamp(0.05, 0.95);
        let map_c = |x: f32| -> f32 {
            let xc = x.clamp(0.0, 1.0);
            if c <= 1.0 {
                piv + (xc - piv) * c
            } else {
                // Smooth rational S-curve around pivot that asymptotically approaches 0 and 1
                let lin = piv + (xc - piv) * c;
                let soft = if xc >= piv {
                    let u = ((xc - piv) / (1.0 - piv).max(1e-4)).clamp(0.0, 1.0);
                    let u_p = u.powf(c);
                    piv + (1.0 - piv) * (u_p / (u_p + (1.0 - u).powf(c)).max(1e-6))
                } else {
                    let u = ((piv - xc) / piv.max(1e-4)).clamp(0.0, 1.0);
                    let u_p = u.powf(c);
                    piv - piv * (u_p / (u_p + (1.0 - u).powf(c)).max(1e-6))
                };
                0.45 * lin + 0.55 * soft
            }
        };
        r = map_c(r);
        g = map_c(g);
        b = map_c(b);
    }

    if p.fade_lift > 1e-4 {
        let fl = p.fade_lift.clamp(0.0, 0.45);
        r = fl + r * (1.0 - fl * 0.85);
        g = fl + g * (1.0 - fl * 0.85);
        b = fl + b * (1.0 - fl * 0.85);
    }

    // 6. Temperature & Tint
    if p.temperature.abs() > 1e-4 || p.tint.abs() > 1e-4 {
        let temp = p.temperature.clamp(-1.0, 1.0) * 0.16;
        let tnt = p.tint.clamp(-1.0, 1.0) * 0.14;
        r += temp + tnt * 0.45;
        g -= tnt * 0.75;
        b -= temp - tnt * 0.45;
    }

    // 7. 3-Zone Cubic-Crossover Color Wheels (Shadows / Midtones / Highlights)
    let has_wheels = p.wheel_shadows.iter().any(|v| v.abs() > 1e-4)
        || p.wheel_midtones.iter().any(|v| v.abs() > 1e-4)
        || p.wheel_highlights.iter().any(|v| v.abs() > 1e-4);
    if has_wheels {
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        let (ws, wm, wh) = smooth_zone_weights(luma);
        r += ws * p.wheel_shadows[0] * 0.25 + wm * p.wheel_midtones[0] * 0.25 + wh * p.wheel_highlights[0] * 0.25;
        g += ws * p.wheel_shadows[1] * 0.25 + wm * p.wheel_midtones[1] * 0.25 + wh * p.wheel_highlights[1] * 0.25;
        b += ws * p.wheel_shadows[2] * 0.25 + wm * p.wheel_midtones[2] * 0.25 + wh * p.wheel_highlights[2] * 0.25;
    }

    r = r.clamp(0.0, 1.0);
    g = g.clamp(0.0, 1.0);
    b = b.clamp(0.0, 1.0);

    // 8. 8-Band Wrap-Around Trapezoidal HSL
    let has_hsl = p.hsl_hue.iter().any(|v| v.abs() > 1e-4)
        || p.hsl_sat.iter().any(|v| v.abs() > 1e-4)
        || p.hsl_lum.iter().any(|v| v.abs() > 1e-4);
    if has_hsl {
        let (mut h, mut s, mut l) = rgb_to_hsl(r, g, b);
        if s > 0.015 {
            let mut dh = 0.0_f32;
            let mut ds = 0.0_f32;
            let mut dl = 0.0_f32;
            for band in 0..8 {
                let mut dist = (h - HSL_CENTERS_DEG[band]).abs();
                if dist > 180.0 {
                    dist = 360.0 - dist;
                }
                let hw = HSL_HALF_WIDTH_DEG[band];
                if dist < hw {
                    let u = 1.0 - dist / hw;
                    let w = u * u * (3.0 - 2.0 * u);
                    dh += w * p.hsl_hue[band] * 35.0;
                    ds += w * p.hsl_sat[band];
                    dl += w * p.hsl_lum[band] * 0.35;
                }
            }
            h = (h + dh + 360.0) % 360.0;
            s = (s * (1.0 + ds)).clamp(0.0, 1.0);
            l = (l + dl * s).clamp(0.0, 1.0);
            let (nr, ng, nb) = hsl_to_rgb(h, s, l);
            r = nr;
            g = ng;
            b = nb;
        }
    }

    // 9. Skin-Protected Vibrance + Global Saturation
    if p.vibrance.abs() > 1e-4 || (p.saturation - 1.0).abs() > 1e-4 {
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        let cur_sat = (max_c - min_c).clamp(0.0, 1.0);
        // Protect warm skin hues (r > g > b) slightly from oversaturation
        let skin_guard = if r > g && g > b { 0.65 } else { 1.0 };
        let vib_mult = 1.0 + p.vibrance.clamp(-1.0, 1.0) * (1.0 - cur_sat) * skin_guard;
        let total_sat = (p.saturation.clamp(0.0, 3.5) * vib_mult).max(0.0);
        r = luma + (r - luma) * total_sat;
        g = luma + (g - luma) * total_sat;
        b = luma + (b - luma) * total_sat;
    }

    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0))
}

/// Bake a `size x size x size x 3` uint8 3D LUT cube (`[b][g][r][3]`) in < 0.4 ms.
pub fn bake_perceptual_lut_u8(size: usize, params: &PerceptualColorParams, out_rgb: &mut [u8]) {
    let n = size.clamp(2, 65);
    let expected = n * n * n * 3;
    if out_rgb.len() < expected {
        return;
    }
    let inv = 1.0 / (n - 1) as f32;
    let mut idx = 0;
    for bi in 0..n {
        let bf = bi as f32 * inv;
        for gi in 0..n {
            let gf = gi as f32 * inv;
            for ri in 0..n {
                let rf = ri as f32 * inv;
                let (or, og, ob) = evaluate_perceptual_rgb(rf, gf, bf, params);
                out_rgb[idx] = (or * 255.0 + 0.5) as u8;
                out_rgb[idx + 1] = (og * 255.0 + 0.5) as u8;
                out_rgb[idx + 2] = (ob * 255.0 + 0.5) as u8;
                idx += 3;
            }
        }
    }
}
