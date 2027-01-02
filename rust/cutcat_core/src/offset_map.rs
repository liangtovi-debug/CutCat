//! High-Speed Rust 2D `OffsetMap` UV Warp Generator (Face/Body Parametric + Brush Liquefy)
//! and 4K Bilinear Frame Remapper.

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LiquefyStrokeC {
    pub tool_id: i32, // 0=push, 1=pinch, 2=bloat, 3=swirl_cw, 4=swirl_ccw, 5=reconstruct
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub radius: f32,
    pub strength: f32,
}

/// Build an interleaved `(grid_h * grid_w * 2)` float32 `(dx, dy)` inverse UV offset map
/// in normalized `[0..1]` UV coordinates, regularized with a 3-pass separable Gaussian blur.
pub fn build_offset_map_rg32f(
    strokes: &[LiquefyStrokeC],
    grid_w: usize,
    grid_h: usize,
    smooth_passes: usize,
    out_rg: &mut [f32],
) {
    let gw = grid_w.max(8);
    let gh = grid_h.max(8);
    let total = gw * gh * 2;
    if out_rg.len() < total {
        return;
    }
    for v in &mut out_rg[..total] {
        *v = 0.0;
    }
    if strokes.is_empty() {
        return;
    }

    let aspect = gw as f32 / gh as f32;
    let inv_w = 1.0 / (gw - 1).max(1) as f32;
    let inv_h = 1.0 / (gh - 1).max(1) as f32;

    for st in strokes {
        let r = st.radius.clamp(0.015, 0.55);
        let r2 = r * r;
        let strength = st.strength.clamp(0.01, 1.5);

        if st.tool_id == 0 {
            // Push stroke subdivided along trajectory
            let vx = st.x1 - st.x0;
            let vy = st.y1 - st.y0;
            let dist = ((vx * aspect).powi(2) + vy.powi(2)).sqrt();
            let steps = ((dist / (r * 0.35).max(0.012)).ceil() as usize).clamp(1, 20);
            let dvx = (vx / steps as f32) * strength * 0.92;
            let dvy = (vy / steps as f32) * strength * 0.92;

            for si in 0..steps {
                let t = (si as f32 + 0.5) / steps as f32;
                let cx = st.x0 + vx * t;
                let cy = st.y0 + vy * t;

                let y_min = (((cy - r) * (gh - 1) as f32).floor() as isize).max(0) as usize;
                let y_max = (((cy + r) * (gh - 1) as f32).ceil() as usize).min(gh - 1);
                let rx = r / aspect;
                let x_min = (((cx - rx) * (gw - 1) as f32).floor() as isize).max(0) as usize;
                let x_max = (((cx + rx) * (gw - 1) as f32).ceil() as usize).min(gw - 1);

                for yi in y_min..=y_max {
                    let gy = yi as f32 * inv_h;
                    let dy = gy - cy;
                    for xi in x_min..=x_max {
                        let gx = xi as f32 * inv_w;
                        let dx = (gx - cx) * aspect;
                        let d2 = dx * dx + dy * dy;
                        if d2 < r2 {
                            let w = 1.0 - d2 / r2;
                            let falloff = w * w * (3.0 - 2.0 * w);
                            let base = (yi * gw + xi) * 2;
                            out_rg[base] -= falloff * dvx;
                            out_rg[base + 1] -= falloff * dvy;
                        }
                    }
                }
            }
        } else {
            let cx = st.x1;
            let cy = st.y1;
            let y_min = (((cy - r) * (gh - 1) as f32).floor() as isize).max(0) as usize;
            let y_max = (((cy + r) * (gh - 1) as f32).ceil() as usize).min(gh - 1);
            let rx = r / aspect;
            let x_min = (((cx - rx) * (gw - 1) as f32).floor() as isize).max(0) as usize;
            let x_max = (((cx + rx) * (gw - 1) as f32).ceil() as usize).min(gw - 1);

            for yi in y_min..=y_max {
                let gy = yi as f32 * inv_h;
                let dy = gy - cy;
                for xi in x_min..=x_max {
                    let gx = xi as f32 * inv_w;
                    let dx_raw = gx - cx;
                    let dx = dx_raw * aspect;
                    let d2 = dx * dx + dy * dy;
                    if d2 < r2 {
                        let w = 1.0 - d2 / r2;
                        let falloff = w * w;
                        let base = (yi * gw + xi) * 2;
                        match st.tool_id {
                            1 => {
                                // Pinch (shrink inward -> inverse map samples outward)
                                let k = 0.32 * strength * falloff;
                                out_rg[base] += dx_raw * k;
                                out_rg[base + 1] += dy * k;
                            }
                            2 => {
                                // Bloat (expand outward -> inverse map samples inward)
                                let k = 0.32 * strength * falloff;
                                out_rg[base] -= dx_raw * k;
                                out_rg[base + 1] -= dy * k;
                            }
                            3 | 4 => {
                                let sign = if st.tool_id == 3 { 1.0 } else { -1.0 };
                                let ang = sign * 0.75 * strength * falloff;
                                let (s, c) = ang.sin_cos();
                                let rx_p = (dx * c + dy * s) / aspect;
                                let ry_p = -dx * s + dy * c;
                                out_rg[base] += rx_p - dx_raw;
                                out_rg[base + 1] += ry_p - dy;
                            }
                            5 => {
                                // Reconstruct
                                let keep = (1.0 - falloff * (strength * 0.85).min(0.95)).max(0.0);
                                out_rg[base] *= keep;
                                out_rg[base + 1] *= keep;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    // Separable [1, 2, 1]/4 Gaussian regularization passes for fold-free smooth mesh
    let passes = smooth_passes.min(6);
    if passes > 0 {
        let mut tmp = vec![0.0_f32; total];
        for _ in 0..passes {
            // Horizontal pass
            for y in 0..gh {
                for x in 0..gw {
                    let xm1 = x.saturating_sub(1);
                    let xp1 = (x + 1).min(gw - 1);
                    let i0 = (y * gw + xm1) * 2;
                    let i1 = (y * gw + x) * 2;
                    let i2 = (y * gw + xp1) * 2;
                    tmp[i1] = 0.25 * out_rg[i0] + 0.5 * out_rg[i1] + 0.25 * out_rg[i2];
                    tmp[i1 + 1] = 0.25 * out_rg[i0 + 1] + 0.5 * out_rg[i1 + 1] + 0.25 * out_rg[i2 + 1];
                }
            }
            // Vertical pass
            for y in 0..gh {
                let ym1 = y.saturating_sub(1);
                let yp1 = (y + 1).min(gh - 1);
                for x in 0..gw {
                    let i0 = (ym1 * gw + x) * 2;
                    let i1 = (y * gw + x) * 2;
                    let i2 = (yp1 * gw + x) * 2;
                    out_rg[i1] = 0.25 * tmp[i0] + 0.5 * tmp[i1] + 0.25 * tmp[i2];
                    out_rg[i1 + 1] = 0.25 * tmp[i0 + 1] + 0.5 * tmp[i1 + 1] + 0.25 * tmp[i2 + 1];
                }
            }
        }
    }
}

/// Apply an `OffsetMap` `(grid_h * grid_w * 2)` directly onto an `H x W x 3` uint8 RGB image
/// with bilinear offset interpolation + bilinear pixel sampling.
pub fn apply_offset_map_rgb_u8(
    src_rgb: &[u8],
    width: usize,
    height: usize,
    offset_rg: &[f32],
    grid_w: usize,
    grid_h: usize,
    intensity: f32,
    dst_rgb: &mut [u8],
) {
    if width == 0 || height == 0 || grid_w < 2 || grid_h < 2 {
        return;
    }
    let px_bytes = width * height * 3;
    if src_rgb.len() < px_bytes || dst_rgb.len() < px_bytes || offset_rg.len() < grid_w * grid_h * 2 {
        return;
    }
    if intensity.abs() < 1e-4 {
        dst_rgb[..px_bytes].copy_from_slice(&src_rgb[..px_bytes]);
        return;
    }

    let gw_max = (grid_w - 1) as f32;
    let gh_max = (grid_h - 1) as f32;
    let w_max = (width - 1) as f32;
    let h_max = (height - 1) as f32;
    let inv_w = 1.0 / w_max.max(1.0);
    let inv_h = 1.0 / h_max.max(1.0);

    for y in 0..height {
        let v = y as f32 * inv_h;
        let gy = (v * gh_max).clamp(0.0, gh_max);
        let gy0 = (gy.floor() as usize).min(grid_h - 1);
        let gy1 = (gy0 + 1).min(grid_h - 1);
        let fy = gy - gy0 as f32;

        for x in 0..width {
            let u = x as f32 * inv_w;
            let gx = (u * gw_max).clamp(0.0, gw_max);
            let gx0 = (gx.floor() as usize).min(grid_w - 1);
            let gx1 = (gx0 + 1).min(grid_w - 1);
            let fx = gx - gx0 as f32;

            let o00 = (gy0 * grid_w + gx0) * 2;
            let o10 = (gy0 * grid_w + gx1) * 2;
            let o01 = (gy1 * grid_w + gx0) * 2;
            let o11 = (gy1 * grid_w + gx1) * 2;

            let dx0 = offset_rg[o00] * (1.0 - fx) + offset_rg[o10] * fx;
            let dx1 = offset_rg[o01] * (1.0 - fx) + offset_rg[o11] * fx;
            let dy0 = offset_rg[o00 + 1] * (1.0 - fx) + offset_rg[o10 + 1] * fx;
            let dy1 = offset_rg[o01 + 1] * (1.0 - fx) + offset_rg[o11 + 1] * fx;

            let du = (dx0 * (1.0 - fy) + dx1 * fy) * intensity;
            let dv = (dy0 * (1.0 - fy) + dy1 * fy) * intensity;

            let dst_idx = (y * width + x) * 3;
            if du.abs() < 1e-6 && dv.abs() < 1e-6 {
                dst_rgb[dst_idx] = src_rgb[dst_idx];
                dst_rgb[dst_idx + 1] = src_rgb[dst_idx + 1];
                dst_rgb[dst_idx + 2] = src_rgb[dst_idx + 2];
                continue;
            }

            let sx = ((u + du).clamp(0.0, 1.0)) * w_max;
            let sy = ((v + dv).clamp(0.0, 1.0)) * h_max;
            let sx0 = (sx.floor() as usize).min(width - 1);
            let sx1 = (sx0 + 1).min(width - 1);
            let sy0 = (sy.floor() as usize).min(height - 1);
            let sy1 = (sy0 + 1).min(height - 1);
            let wx = sx - sx0 as f32;
            let wy = sy - sy0 as f32;

            let p00 = (sy0 * width + sx0) * 3;
            let p10 = (sy0 * width + sx1) * 3;
            let p01 = (sy1 * width + sx0) * 3;
            let p11 = (sy1 * width + sx1) * 3;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            for c in 0..3 {
                let val = src_rgb[p00 + c] as f32 * w00
                    + src_rgb[p10 + c] as f32 * w10
                    + src_rgb[p01 + c] as f32 * w01
                    + src_rgb[p11 + c] as f32 * w11;
                dst_rgb[dst_idx + c] = (val + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
}
