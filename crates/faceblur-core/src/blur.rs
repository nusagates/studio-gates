use image::{RgbImage, imageops::FilterType};

use crate::emoji::{overlay_emoji, overlay_rgba_sticker};
use crate::types::{BBox, BlurSettings, BlurStyle, MaskShape};

/// Crops a square thumbnail around a face bounding box with slight margin.
pub fn crop_face_thumbnail(img: &RgbImage, bbox: &BBox, out_size: u32) -> RgbImage {
    let img_w = img.width() as f32;
    let img_h = img.height() as f32;
    if img_w < 1.0 || img_h < 1.0 {
        return RgbImage::new(out_size, out_size);
    }

    let (cx, cy) = bbox.center();
    let side = bbox.width().max(bbox.height()) * 1.35;
    let half = side * 0.5;

    let x1 = (cx - half).floor().clamp(0.0, img_w - 1.0) as u32;
    let y1 = (cy - half).floor().clamp(0.0, img_h - 1.0) as u32;
    let x2 = (cx + half).ceil().clamp(1.0, img_w) as u32;
    let y2 = (cy + half).ceil().clamp(1.0, img_h) as u32;

    let cw = x2.saturating_sub(x1).max(1);
    let ch = y2.saturating_sub(y1).max(1);

    let cropped = image::imageops::crop_imm(img, x1, y1, cw, ch).to_image();
    image::imageops::resize(&cropped, out_size, out_size, FilterType::Triangle)
}

/// Applies the configured blur effect to all target face bounding boxes in `frame`.
pub fn apply_blur_to_frame(frame: &mut RgbImage, boxes: &[BBox], settings: &BlurSettings) {
    let frame_w = frame.width();
    let frame_h = frame.height();
    if frame_w == 0 || frame_h == 0 || boxes.is_empty() {
        return;
    }

    for bbox in boxes {
        let bw = bbox.width();
        let bh = bbox.height();
        if bw < 2.0 || bh < 2.0 {
            continue;
        }

        let pad_x = bw * settings.padding;
        let pad_y = bh * settings.padding;

        let x1 = (bbox.x1 - pad_x).floor().clamp(0.0, (frame_w - 1) as f32) as u32;
        let y1 = (bbox.y1 - pad_y).floor().clamp(0.0, (frame_h - 1) as f32) as u32;
        let x2 = (bbox.x2 + pad_x).ceil().clamp(1.0, frame_w as f32) as u32;
        let y2 = (bbox.y2 + pad_y).ceil().clamp(1.0, frame_h as f32) as u32;

        let roi_w = x2.saturating_sub(x1);
        let roi_h = y2.saturating_sub(y1);
        if roi_w < 2 || roi_h < 2 {
            continue;
        }

        match settings.style {
            BlurStyle::Emoji(kind) => {
                overlay_emoji(frame, kind, x1, y1, roi_w, roi_h);
                continue;
            }
            BlurStyle::CustomImage => {
                if let Some(sticker) = &settings.custom_sticker {
                    overlay_rgba_sticker(frame, sticker, x1, y1, roi_w, roi_h);
                }
                continue;
            }
            _ => {}
        }

        let roi = image::imageops::crop_imm(frame, x1, y1, roi_w, roi_h).to_image();

        let blurred_roi = match settings.style {
            BlurStyle::Emoji(_) | BlurStyle::CustomImage => unreachable!(),
            BlurStyle::Gaussian => {
                // Downscale -> blur -> upscale for fast high-radius Gaussian blur
                let sigma = settings.strength.clamp(2.0, 80.0);
                if sigma > 12.0 && roi_w > 64 && roi_h > 64 {
                    let scale = 0.5f32;
                    let sw = ((roi_w as f32 * scale).round() as u32).max(2);
                    let sh = ((roi_h as f32 * scale).round() as u32).max(2);
                    let small = image::imageops::resize(&roi, sw, sh, FilterType::Triangle);
                    let small_blur = image::imageops::blur(&small, sigma * scale);
                    image::imageops::resize(&small_blur, roi_w, roi_h, FilterType::Triangle)
                } else {
                    image::imageops::blur(&roi, sigma)
                }
            }
            BlurStyle::Pixelate => {
                let block = settings.strength.clamp(4.0, 64.0);
                let pw = ((roi_w as f32 / block).round() as u32).max(2);
                let ph = ((roi_h as f32 / block).round() as u32).max(2);
                let down = image::imageops::resize(&roi, pw, ph, FilterType::Triangle);
                image::imageops::resize(&down, roi_w, roi_h, FilterType::Nearest)
            }
        };

        let rx = roi_w as f32 * 0.5;
        let ry = roi_h as f32 * 0.5;

        for ly in 0..roi_h {
            for lx in 0..roi_w {
                let alpha = match settings.mask_shape {
                    MaskShape::Box => 1.0f32,
                    MaskShape::FeatheredOval => {
                        let nx = (lx as f32 + 0.5 - rx) / rx;
                        let ny = (ly as f32 + 0.5 - ry) / ry;
                        let dist = (nx * nx + ny * ny).sqrt();
                        if dist <= 0.72 {
                            1.0
                        } else if dist >= 1.0 {
                            0.0
                        } else {
                            let t = (dist - 0.72) / 0.28;
                            // Smoothstep falloff
                            1.0 - (t * t * (3.0 - 2.0 * t))
                        }
                    }
                };

                if alpha <= 0.0 {
                    continue;
                }

                let dst_px = frame.get_pixel_mut(x1 + lx, y1 + ly);
                let src_px = blurred_roi.get_pixel(lx, ly);

                if alpha >= 0.999 {
                    *dst_px = *src_px;
                } else {
                    let inv = 1.0 - alpha;
                    dst_px.0 = [
                        (dst_px.0[0] as f32 * inv + src_px.0[0] as f32 * alpha) as u8,
                        (dst_px.0[1] as f32 * inv + src_px.0[1] as f32 * alpha) as u8,
                        (dst_px.0[2] as f32 * inv + src_px.0[2] as f32 * alpha) as u8,
                    ];
                }
            }
        }
    }
}
