use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use image::{RgbImage, imageops::FilterType};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::types::{BBox, DetectedFace};

const DET_INPUT_SIZE: u32 = 640;
const STRIDES: [u32; 3] = [8, 16, 32];
const NUM_ANCHORS: usize = 2;

pub struct ScrfdDetector {
    session: Session,
}

impl ScrfdDetector {
    pub fn load(env: &Environment, model_path: &Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load SCRFD model from {}: {e}", model_path.display()))?;
        Ok(Self { session })
    }

    pub fn detect(&mut self, img: &RgbImage, score_thresh: f32, nms_thresh: f32) -> Result<Vec<DetectedFace>> {
        let orig_w = img.width();
        let orig_h = img.height();
        if orig_w == 0 || orig_h == 0 {
            return Ok(Vec::new());
        }

        let im_ratio = orig_h as f32 / orig_w as f32;
        let (new_w, new_h) = if im_ratio > 1.0 {
            let nh = DET_INPUT_SIZE;
            let nw = ((DET_INPUT_SIZE as f32 / im_ratio).round() as u32).max(1);
            (nw, nh)
        } else {
            let nw = DET_INPUT_SIZE;
            let nh = ((DET_INPUT_SIZE as f32 * im_ratio).round() as u32).max(1);
            (nw, nh)
        };
        let det_scale = new_h as f32 / orig_h as f32;

        let resized = image::imageops::resize(img, new_w, new_h, FilterType::Triangle);

        // Prepare NCHW BGR tensor of shape [1, 3, 640, 640] normalized by (px - 127.5) / 128.0
        let plane_size = (DET_INPUT_SIZE * DET_INPUT_SIZE) as usize;
        let mut input_data = vec![0.0f32; 3 * plane_size];

        for y in 0..new_h {
            for x in 0..new_w {
                let px = resized.get_pixel(x, y).0;
                let idx = (y * DET_INPUT_SIZE + x) as usize;
                // BGR order
                input_data[idx] = (px[2] as f32 - 127.5) / 128.0;
                input_data[plane_size + idx] = (px[1] as f32 - 127.5) / 128.0;
                input_data[2 * plane_size + idx] = (px[0] as f32 - 127.5) / 128.0;
            }
        }

        let input_tensor = Tensor::from_array((
            [1usize, 3, DET_INPUT_SIZE as usize, DET_INPUT_SIZE as usize],
            input_data,
        ))?;

        let outputs = self.session.run(ort::inputs![input_tensor])?;

        // Group outputs by stride (determined from anchor count N = (640/stride)^2 * 2)
        let mut scores_by_stride: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut bboxes_by_stride: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut kps_by_stride: HashMap<u32, Vec<f32>> = HashMap::new();

        for i in 0..outputs.len() {
            let (shape, data) = outputs[i].try_extract_tensor::<f32>()?;
            let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            let last_dim = *dims.last().unwrap_or(&1);
            let total_elems = data.len();

            // Determine anchor count for each stride
            for &stride in &STRIDES {
                let grid = (DET_INPUT_SIZE / stride) as usize;
                let expected_anchors = grid * grid * NUM_ANCHORS;
                if last_dim == 1 && total_elems == expected_anchors {
                    scores_by_stride.insert(stride, data.to_vec());
                    break;
                } else if last_dim == 4 && total_elems == expected_anchors * 4 {
                    bboxes_by_stride.insert(stride, data.to_vec());
                    break;
                } else if last_dim == 10 && total_elems == expected_anchors * 10 {
                    kps_by_stride.insert(stride, data.to_vec());
                    break;
                }
            }
        }

        let mut proposals = Vec::new();

        for &stride in &STRIDES {
            let Some(scores) = scores_by_stride.get(&stride) else {
                continue;
            };
            let Some(bboxes) = bboxes_by_stride.get(&stride) else {
                continue;
            };
            let kps = kps_by_stride.get(&stride);

            let grid_w = DET_INPUT_SIZE / stride;
            let grid_h = DET_INPUT_SIZE / stride;
            let stride_f = stride as f32;

            let mut idx = 0usize;
            for gy in 0..grid_h {
                for gx in 0..grid_w {
                    let cx = (gx as f32) * stride_f;
                    let cy = (gy as f32) * stride_f;
                    for _ in 0..NUM_ANCHORS {
                        let score = scores[idx];
                        if score >= score_thresh {
                            let b_off = idx * 4;
                            let x1 = (cx - bboxes[b_off] * stride_f) / det_scale;
                            let y1 = (cy - bboxes[b_off + 1] * stride_f) / det_scale;
                            let x2 = (cx + bboxes[b_off + 2] * stride_f) / det_scale;
                            let y2 = (cy + bboxes[b_off + 3] * stride_f) / det_scale;

                            let mut landmarks = [[0.0f32; 2]; 5];
                            if let Some(kps_data) = kps {
                                let k_off = idx * 10;
                                for p in 0..5 {
                                    landmarks[p][0] =
                                        (cx + kps_data[k_off + p * 2] * stride_f) / det_scale;
                                    landmarks[p][1] =
                                        (cy + kps_data[k_off + p * 2 + 1] * stride_f) / det_scale;
                                }
                            }

                            proposals.push(DetectedFace {
                                bbox: BBox {
                                    x1: x1.clamp(0.0, orig_w as f32),
                                    y1: y1.clamp(0.0, orig_h as f32),
                                    x2: x2.clamp(0.0, orig_w as f32),
                                    y2: y2.clamp(0.0, orig_h as f32),
                                },
                                score,
                                landmarks,
                            });
                        }
                        idx += 1;
                    }
                }
            }
        }

        Ok(nms(proposals, nms_thresh))
    }
}

fn nms(mut faces: Vec<DetectedFace>, iou_thresh: f32) -> Vec<DetectedFace> {
    faces.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept = Vec::new();
    let mut suppressed = vec![false; faces.len()];

    for i in 0..faces.len() {
        if suppressed[i] {
            continue;
        }
        kept.push(faces[i].clone());
        for j in (i + 1)..faces.len() {
            if !suppressed[j] && faces[i].bbox.iou(&faces[j].bbox) > iou_thresh {
                suppressed[j] = true;
            }
        }
    }

    kept
}
