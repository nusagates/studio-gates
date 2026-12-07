use std::sync::OnceLock;

use image::{Rgba, RgbaImage, RgbImage, imageops::FilterType};

use crate::types::EmojiKind;

const STICKER_SIZE: u32 = 256;

static CACHE_SMILE: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_COOL: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_LAUGH: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_HEART_EYES: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_HEART: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_CAT: OnceLock<RgbaImage> = OnceLock::new();
static CACHE_STAR: OnceLock<RgbaImage> = OnceLock::new();

pub fn get_emoji_sticker(kind: EmojiKind) -> &'static RgbaImage {
    match kind {
        EmojiKind::Smile => CACHE_SMILE.get_or_init(|| render_emoji(kind)),
        EmojiKind::Cool => CACHE_COOL.get_or_init(|| render_emoji(kind)),
        EmojiKind::Laugh => CACHE_LAUGH.get_or_init(|| render_emoji(kind)),
        EmojiKind::HeartEyes => CACHE_HEART_EYES.get_or_init(|| render_emoji(kind)),
        EmojiKind::Heart => CACHE_HEART.get_or_init(|| render_emoji(kind)),
        EmojiKind::Cat => CACHE_CAT.get_or_init(|| render_emoji(kind)),
        EmojiKind::Star => CACHE_STAR.get_or_init(|| render_emoji(kind)),
    }
}

pub fn overlay_emoji(
    frame: &mut RgbImage,
    kind: EmojiKind,
    x1: u32,
    y1: u32,
    roi_w: u32,
    roi_h: u32,
) {
    overlay_rgba_sticker(frame, get_emoji_sticker(kind), x1, y1, roi_w, roi_h);
}

pub fn overlay_rgba_sticker(
    frame: &mut RgbImage,
    sticker: &RgbaImage,
    x1: u32,
    y1: u32,
    roi_w: u32,
    roi_h: u32,
) {
    let sw = sticker.width().max(1);
    let sh = sticker.height().max(1);
    let target_side = roi_w.max(roi_h).max(4) as f32;
    let scale = target_side / (sw.max(sh) as f32);
    let scaled_w = ((sw as f32 * scale).round() as u32).max(2);
    let scaled_h = ((sh as f32 * scale).round() as u32).max(2);
    let scaled = image::imageops::resize(sticker, scaled_w, scaled_h, FilterType::Triangle);

    let cx = x1 as i32 + (roi_w as i32) / 2;
    let cy = y1 as i32 + (roi_h as i32) / 2;
    let start_x = cx - (scaled_w as i32) / 2;
    let start_y = cy - (scaled_h as i32) / 2;

    let fw = frame.width() as i32;
    let fh = frame.height() as i32;

    for sy in 0..scaled_h {
        let dy = start_y + sy as i32;
        if dy < 0 || dy >= fh {
            continue;
        }
        for sx in 0..scaled_w {
            let dx = start_x + sx as i32;
            if dx < 0 || dx >= fw {
                continue;
            }
            let src = scaled.get_pixel(sx, sy).0;
            let a = src[3] as f32 / 255.0;
            if a <= 0.004 {
                continue;
            }
            let dst = frame.get_pixel_mut(dx as u32, dy as u32);
            if a >= 0.996 {
                dst.0 = [src[0], src[1], src[2]];
            } else {
                let inv = 1.0 - a;
                dst.0 = [
                    (dst.0[0] as f32 * inv + src[0] as f32 * a) as u8,
                    (dst.0[1] as f32 * inv + src[1] as f32 * a) as u8,
                    (dst.0[2] as f32 * inv + src[2] as f32 * a) as u8,
                ];
            }
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn blend_rgba(dst: [u8; 4], src: [f32; 4]) -> [u8; 4] {
    let sa = src[3].clamp(0.0, 1.0);
    if sa <= 0.0 {
        return dst;
    }
    let da = dst[3] as f32 / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        return [0, 0, 0, 0];
    }
    let r = (src[0] * sa + (dst[0] as f32) * da * (1.0 - sa)) / out_a;
    let g = (src[1] * sa + (dst[1] as f32) * da * (1.0 - sa)) / out_a;
    let b = (src[2] * sa + (dst[2] as f32) * da * (1.0 - sa)) / out_a;
    [
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
        (out_a * 255.0).clamp(0.0, 255.0) as u8,
    ]
}

fn sd_circle(px: f32, py: f32, cx: f32, cy: f32, r: f32) -> f32 {
    ((px - cx).hypot(py - cy)) - r
}

fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - hx + r;
    let qy = (py - cy).abs() - hy + r;
    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

fn sd_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let pax = px - ax;
    let pay = py - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let h = ((pax * bax + pay * bay) / (bax * bax + bay * bay)).clamp(0.0, 1.0);
    (pax - bax * h).hypot(pay - bay * h)
}

fn sd_triangle(px: f32, py: f32, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let e0 = (p1.0 - p0.0, p1.1 - p0.1);
    let e1 = (p2.0 - p1.0, p2.1 - p1.1);
    let e2 = (p0.0 - p2.0, p0.1 - p2.1);

    let v0 = (px - p0.0, py - p0.1);
    let v1 = (px - p1.0, py - p1.1);
    let v2 = (px - p2.0, py - p2.1);

    let pq0 = {
        let t = ((v0.0 * e0.0 + v0.1 * e0.1) / (e0.0 * e0.0 + e0.1 * e0.1)).clamp(0.0, 1.0);
        (v0.0 - e0.0 * t, v0.1 - e0.1 * t)
    };
    let pq1 = {
        let t = ((v1.0 * e1.0 + v1.1 * e1.1) / (e1.0 * e1.0 + e1.1 * e1.1)).clamp(0.0, 1.0);
        (v1.0 - e1.0 * t, v1.1 - e1.1 * t)
    };
    let pq2 = {
        let t = ((v2.0 * e2.0 + v2.1 * e2.1) / (e2.0 * e2.0 + e2.1 * e2.1)).clamp(0.0, 1.0);
        (v2.0 - e2.0 * t, v2.1 - e2.1 * t)
    };

    let s = (e0.0 * e2.1 - e0.1 * e2.0).signum();
    let d0 = (pq0.0 * pq0.0 + pq0.1 * pq0.1, s * (v0.0 * e0.1 - v0.1 * e0.0));
    let d1 = (pq1.0 * pq1.0 + pq1.1 * pq1.1, s * (v1.0 * e1.1 - v1.1 * e1.0));
    let d2 = (pq2.0 * pq2.0 + pq2.1 * pq2.1, s * (v2.0 * e2.1 - v2.1 * e2.0));

    let min_dist_sq = d0.0.min(d1.0).min(d2.0);
    let min_cross = d0.1.min(d1.1).min(d2.1);
    -min_dist_sq.sqrt() * min_cross.signum()
}

fn sd_heart(px: f32, py: f32, cx: f32, cy: f32, size: f32) -> f32 {
    let x = ((px - cx) / size).abs();
    let y = (cy - py) / size + 0.35;
    if x + y > 1.0 {
        ((x - 0.25).hypot(y - 0.75) - std::f32::consts::SQRT_2 / 4.0) * size
    } else {
        let d1 = (x).hypot(y - 1.0);
        let t = (0.5 * (x + y)).max(0.0);
        let d2 = (x - t).hypot(y - t);
        let d = d1.min(d2);
        d * (x - y).signum() * size
    }
}

fn sd_star5(px: f32, py: f32, cx: f32, cy: f32, r: f32, rf: f32) -> f32 {
    let mut x = px - cx;
    let mut y = -(py - cy);
    let k1x = 0.809_017f32;
    let k1y = -0.587_785_2f32;
    let k2x = -k1x;
    let k2y = k1y;
    x = x.abs();
    let dot1 = (k1x * x + k1y * y).max(0.0);
    x -= 2.0 * dot1 * k1x;
    y -= 2.0 * dot1 * k1y;
    let dot2 = (k2x * x + k2y * y).max(0.0);
    x -= 2.0 * dot2 * k2x;
    y -= 2.0 * dot2 * k2y;
    x = x.abs();
    y -= r;
    let bax = rf * (-k1y);
    let bay = rf * k1x - 1.0;
    let h = ((x * bax + y * bay) / (bax * bax + bay * bay)).clamp(0.0, r);
    (x - bax * h).hypot(y - bay * h) * (y * bax - x * bay).signum()
}

fn render_emoji(kind: EmojiKind) -> RgbaImage {
    let mut img = RgbaImage::new(STICKER_SIZE, STICKER_SIZE);
    let aa = 0.012f32;

    for py_i in 0..STICKER_SIZE {
        for px_i in 0..STICKER_SIZE {
            // Normalized coordinates in [-1.0, 1.0]
            let x = (px_i as f32 + 0.5) / (STICKER_SIZE as f32) * 2.0 - 1.0;
            let y = (py_i as f32 + 0.5) / (STICKER_SIZE as f32) * 2.0 - 1.0;

            let mut px = [0u8; 4];

            match kind {
                EmojiKind::Heart => {
                    let d = sd_heart(x, y, 0.0, 0.05, 1.38);
                    let a = 1.0 - smoothstep(-aa, aa, d);
                    if a > 0.0 {
                        let highlight = (1.0 - (x + 0.25).hypot(y + 0.30) * 0.65).clamp(0.0, 1.0);
                        let r = 225.0 + 30.0 * highlight;
                        let g = 28.0 + 48.0 * highlight;
                        let b = 55.0 + 45.0 * highlight;
                        px = blend_rgba(px, [r, g, b, a]);
                        // Soft glossy shine on upper-left lobe
                        let shine = sd_circle(x, y, -0.32, -0.32, 0.14);
                        let shine_a = (1.0 - smoothstep(-0.08, 0.08, shine)) * a * 0.38;
                        px = blend_rgba(px, [255.0, 230.0, 235.0, shine_a]);
                    }
                }
                EmojiKind::Star => {
                    let d = sd_star5(x, y, 0.0, 0.04, 0.88, 0.44);
                    let a = 1.0 - smoothstep(-aa, aa, d);
                    if a > 0.0 {
                        let grad = (1.0 - (x * 0.25 + y * 0.45)).clamp(0.0, 1.0);
                        let r = 255.0;
                        let g = 188.0 + 52.0 * grad;
                        let b = 20.0 + 40.0 * grad;
                        px = blend_rgba(px, [r, g, b, a]);
                        // Warm border
                        let border = 1.0 - smoothstep(0.0, aa * 2.5, (d + 0.025).abs());
                        px = blend_rgba(px, [225.0, 140.0, 10.0, border * 0.7 * a]);
                    }
                }
                EmojiKind::Cat => {
                    // Ears + head
                    let d_head = sd_circle(x, y, 0.0, 0.08, 0.78);
                    let d_ear_l = sd_triangle(x, y, (-0.72, -0.10), (-0.70, -0.82), (-0.18, -0.58));
                    let d_ear_r = sd_triangle(x, y, (0.72, -0.10), (0.70, -0.82), (0.18, -0.58));
                    let d_shape = d_head.min(d_ear_l).min(d_ear_r);
                    let a = 1.0 - smoothstep(-aa, aa, d_shape);
                    if a > 0.0 {
                        let shade = (1.0 - ((x + 0.2).hypot(y + 0.2) * 0.45)).clamp(0.0, 1.0);
                        px = blend_rgba(px, [255.0, 195.0 + 35.0 * shade, 75.0 + 35.0 * shade, a]);
                        // Inner pink ears
                        let d_in_l = sd_triangle(x, y, (-0.60, -0.22), (-0.61, -0.68), (-0.28, -0.52));
                        let d_in_r = sd_triangle(x, y, (0.60, -0.22), (0.61, -0.68), (0.28, -0.52));
                        let in_a = 1.0 - smoothstep(-aa, aa, d_in_l.min(d_in_r));
                        px = blend_rgba(px, [245.0, 130.0, 155.0, in_a]);
                        // Eyes
                        let d_eyes = sd_circle(x, y, -0.28, -0.02, 0.10).min(sd_circle(x, y, 0.28, -0.02, 0.10));
                        px = blend_rgba(px, [50.0, 35.0, 30.0, 1.0 - smoothstep(-aa, aa, d_eyes)]);
                        // Eye shine
                        let d_shine = sd_circle(x, y, -0.31, -0.05, 0.032).min(sd_circle(x, y, 0.25, -0.05, 0.032));
                        px = blend_rgba(px, [255.0, 255.0, 255.0, 1.0 - smoothstep(-aa, aa, d_shine)]);
                        // Pink nose
                        let d_nose = sd_triangle(x, y, (-0.08, 0.14), (0.08, 0.14), (0.0, 0.23));
                        px = blend_rgba(px, [235.0, 100.0, 125.0, 1.0 - smoothstep(-aa, aa, d_nose)]);
                        // Whiskers
                        let w1 = sd_segment(x, y, -0.45, 0.14, -0.85, 0.06) - 0.022;
                        let w2 = sd_segment(x, y, -0.45, 0.26, -0.85, 0.28) - 0.022;
                        let w3 = sd_segment(x, y, 0.45, 0.14, 0.85, 0.06) - 0.022;
                        let w4 = sd_segment(x, y, 0.45, 0.26, 0.85, 0.28) - 0.022;
                        let dw = w1.min(w2).min(w3).min(w4);
                        px = blend_rgba(px, [110.0, 70.0, 35.0, 1.0 - smoothstep(-aa, aa, dw)]);
                        // Smile
                        let m1 = sd_segment(x, y, 0.0, 0.23, -0.14, 0.34) - 0.025;
                        let m2 = sd_segment(x, y, 0.0, 0.23, 0.14, 0.34) - 0.025;
                        px = blend_rgba(px, [70.0, 40.0, 25.0, 1.0 - smoothstep(-aa, aa, m1.min(m2))]);
                    }
                }
                _ => {
                    // Yellow face base for Smile, Cool, Laugh, HeartEyes
                    let d_face = sd_circle(x, y, 0.0, 0.0, 0.88);
                    let a_face = 1.0 - smoothstep(-aa, aa, d_face);
                    if a_face > 0.0 {
                        let highlight = (1.0 - (x + 0.25).hypot(y + 0.32) * 0.65).clamp(0.0, 1.0);
                        let r = 255.0;
                        let g = 192.0 + 42.0 * highlight;
                        let b = 30.0 + 48.0 * highlight;
                        px = blend_rgba(px, [r, g, b, a_face]);

                        // Soft warm rim
                        let rim = smoothstep(0.68, 0.88, x.hypot(y)) * a_face;
                        px = blend_rgba(px, [235.0, 145.0, 15.0, rim * 0.45]);

                        match kind {
                            EmojiKind::Smile => {
                                // Rosy cheeks
                                let c_l = (1.0 - (x + 0.46).hypot(y - 0.14) / 0.20).clamp(0.0, 1.0);
                                let c_r = (1.0 - (x - 0.46).hypot(y - 0.14) / 0.20).clamp(0.0, 1.0);
                                px = blend_rgba(px, [255.0, 105.0, 105.0, (c_l + c_r) * 0.42]);

                                // Happy arched eyes
                                let e_l = ((x + 0.30).hypot(y + 0.08) - 0.14).abs() - 0.032;
                                let e_r = ((x - 0.30).hypot(y + 0.08) - 0.14).abs() - 0.032;
                                let eye_mask = if y < -0.08 { 1.0 } else { 0.0 };
                                let eye_a = (1.0 - smoothstep(-aa, aa, e_l.min(e_r))) * eye_mask;
                                px = blend_rgba(px, [65.0, 42.0, 20.0, eye_a]);

                                // Smile arc
                                let m = ((x).hypot(y - 0.06) - 0.40).abs() - 0.036;
                                let m_mask = if y > 0.18 { 1.0 } else { 0.0 };
                                let m_a = (1.0 - smoothstep(-aa, aa, m)) * m_mask;
                                px = blend_rgba(px, [65.0, 42.0, 20.0, m_a]);
                            }
                            EmojiKind::Cool => {
                                // Sunglasses bridge + lenses
                                let lens_l = sd_rounded_box(x, y, -0.34, -0.10, 0.28, 0.17, 0.08);
                                let lens_r = sd_rounded_box(x, y, 0.34, -0.10, 0.28, 0.17, 0.08);
                                let bridge = sd_rounded_box(x, y, 0.0, -0.18, 0.68, 0.04, 0.02);
                                let d_glass = lens_l.min(lens_r).min(bridge);
                                let g_a = 1.0 - smoothstep(-aa, aa, d_glass);
                                px = blend_rgba(px, [24.0, 26.0, 32.0, g_a]);

                                // Glossy diagonal reflection on lenses
                                let glint_l = sd_segment(x, y, -0.48, -0.20, -0.26, -0.02) - 0.022;
                                let glint_r = sd_segment(x, y, 0.20, -0.20, 0.42, -0.02) - 0.022;
                                let gl_a = (1.0 - smoothstep(-aa, aa, glint_l.min(glint_r))) * g_a;
                                px = blend_rgba(px, [255.0, 255.0, 255.0, gl_a * 0.45]);

                                // Confident smile
                                let m = ((x - 0.03).hypot(y - 0.08) - 0.36).abs() - 0.035;
                                let m_mask = if y > 0.24 && x > -0.30 { 1.0 } else { 0.0 };
                                let m_a = (1.0 - smoothstep(-aa, aa, m)) * m_mask;
                                px = blend_rgba(px, [65.0, 42.0, 20.0, m_a]);
                            }
                            EmojiKind::Laugh => {
                                // Squint chevron eyes (> <)
                                let l1 = sd_segment(x, y, -0.45, -0.24, -0.20, -0.14) - 0.032;
                                let l2 = sd_segment(x, y, -0.45, -0.04, -0.20, -0.14) - 0.032;
                                let r1 = sd_segment(x, y, 0.45, -0.24, 0.20, -0.14) - 0.032;
                                let r2 = sd_segment(x, y, 0.45, -0.04, 0.20, -0.14) - 0.032;
                                let e_a = 1.0 - smoothstep(-aa, aa, l1.min(l2).min(r1).min(r2));
                                px = blend_rgba(px, [65.0, 42.0, 20.0, e_a]);

                                // Big open laughing mouth
                                let d_mouth = sd_circle(x, y, 0.0, 0.14, 0.44);
                                let mouth_mask = if y > 0.14 { 1.0 } else { 0.0 };
                                let m_a = (1.0 - smoothstep(-aa, aa, d_mouth)) * mouth_mask;
                                px = blend_rgba(px, [90.0, 35.0, 35.0, m_a]);
                                // Teeth strip
                                if y > 0.14 && y < 0.24 && m_a > 0.0 {
                                    px = blend_rgba(px, [255.0, 255.0, 255.0, m_a]);
                                }
                                // Tongue
                                let d_tongue = sd_circle(x, y, 0.0, 0.50, 0.22);
                                let t_a = (1.0 - smoothstep(-aa, aa, d_tongue)) * m_a;
                                px = blend_rgba(px, [235.0, 95.0, 110.0, t_a]);

                                // Tears of joy
                                let tear_l = sd_circle(x, y, -0.68, 0.12, 0.14);
                                let tear_r = sd_circle(x, y, 0.68, 0.12, 0.14);
                                let tear_a = 1.0 - smoothstep(-aa, aa, tear_l.min(tear_r));
                                px = blend_rgba(px, [75.0, 175.0, 255.0, tear_a]);
                            }
                            EmojiKind::HeartEyes => {
                                // Two red heart eyes
                                let h_l = sd_heart(x, y, -0.32, -0.12, 0.28);
                                let h_r = sd_heart(x, y, 0.32, -0.12, 0.28);
                                let h_a = 1.0 - smoothstep(-aa, aa, h_l.min(h_r));
                                px = blend_rgba(px, [230.0, 45.0, 70.0, h_a]);

                                // Happy open smile
                                let d_mouth = sd_circle(x, y, 0.0, 0.20, 0.36);
                                let mouth_mask = if y > 0.20 { 1.0 } else { 0.0 };
                                let m_a = (1.0 - smoothstep(-aa, aa, d_mouth)) * mouth_mask;
                                px = blend_rgba(px, [95.0, 40.0, 40.0, m_a]);
                            }
                            EmojiKind::Cat | EmojiKind::Star | EmojiKind::Heart => {}
                        }
                    }
                }
            }

            img.put_pixel(px_i, py_i, Rgba(px));
        }
    }

    img
}
