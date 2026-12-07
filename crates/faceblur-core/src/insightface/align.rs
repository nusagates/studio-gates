use image::{Rgb, RgbImage};

/// Standard ArcFace 112x112 reference 5-point landmarks.
const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963], // left eye
    [73.5318, 51.5014], // right eye
    [56.0252, 71.7366], // nose tip
    [41.5493, 92.3655], // left mouth corner
    [70.7299, 92.2041], // right mouth corner
];

/// Solves a 4x4 linear system `M * x = rhs` using Gaussian elimination with partial pivoting.
fn solve_4x4(mut m: [[f64; 4]; 4], mut rhs: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_val = m[col][col].abs();
        for (row, r_vals) in m.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_val {
                max_val = r_vals[col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if pivot_row != col {
            m.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }

        let pivot = m[col][col];
        for row in (col + 1)..4 {
            let factor = m[row][col] / pivot;
            for k in col..4 {
                m[row][k] -= factor * m[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = [0.0f64; 4];
    for i in (0..4).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..4 {
            sum -= m[i][j] * x[j];
        }
        x[i] = sum / m[i][i];
    }
    Some(x)
}

/// Estimates a 2D similarity transform mapping `src` landmarks to `ARCFACE_DST` (112x112):
///   u = a * x - b * y + tx
///   v = b * x + a * y + ty
/// Returns `[a, b, tx, ty]`.
fn estimate_similarity_transform(src: &[[f32; 2]; 5]) -> Option<[f64; 4]> {
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];

    for i in 0..5 {
        let x = src[i][0] as f64;
        let y = src[i][1] as f64;
        let u = ARCFACE_DST[i][0] as f64;
        let v = ARCFACE_DST[i][1] as f64;

        // Row 1: [x, -y, 1, 0] -> u
        let r1 = [x, -y, 1.0, 0.0];
        // Row 2: [y,  x, 0, 1] -> v
        let r2 = [y, x, 0.0, 1.0];

        for j in 0..4 {
            atb[j] += r1[j] * u + r2[j] * v;
            for k in 0..4 {
                ata[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
            }
        }
    }

    solve_4x4(ata, atb)
}

/// Aligns and crops a face into a 112x112 RGB image using 5-point similarity transform
/// and bilinear interpolation (equivalent to InsightFace `face_align.norm_crop`).
pub fn norm_crop_112(img: &RgbImage, landmarks: &[[f32; 2]; 5]) -> RgbImage {
    let mut out = RgbImage::new(112, 112);
    let Some([a, b, tx, ty]) = estimate_similarity_transform(landmarks) else {
        return out;
    };

    let det = a * a + b * b;
    if det < 1e-12 {
        return out;
    }

    let w = img.width() as i32;
    let h = img.height() as i32;
    if w == 0 || h == 0 {
        return out;
    }

    // Inverse similarity transform:
    // x = ( a * (u - tx) + b * (v - ty)) / det
    // y = (-b * (u - tx) + a * (v - ty)) / det
    for v in 0..112 {
        for u in 0..112 {
            let du = u as f64 - tx;
            let dv = v as f64 - ty;
            let sx = (a * du + b * dv) / det;
            let sy = (-b * du + a * dv) / det;

            if sx >= 0.0 && sy >= 0.0 && sx < (w - 1) as f64 && sy < (h - 1) as f64 {
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let x1 = x0 + 1;
                let y1 = y0 + 1;
                let fx = sx - x0 as f64;
                let fy = sy - y0 as f64;

                let p00 = img.get_pixel(x0, y0).0;
                let p10 = img.get_pixel(x1, y0).0;
                let p01 = img.get_pixel(x0, y1).0;
                let p11 = img.get_pixel(x1, y1).0;

                let mut rgb = [0u8; 3];
                for c in 0..3 {
                    let top = p00[c] as f64 * (1.0 - fx) + p10[c] as f64 * fx;
                    let bot = p01[c] as f64 * (1.0 - fx) + p11[c] as f64 * fx;
                    let val = top * (1.0 - fy) + bot * fy;
                    rgb[c] = val.clamp(0.0, 255.0).round() as u8;
                }
                out.put_pixel(u, v, Rgb(rgb));
            }
        }
    }

    out
}
