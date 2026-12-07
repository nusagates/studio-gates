pub mod align;
pub mod detector;
pub mod recognizer;

use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use image::RgbImage;
use ort::environment::Environment;

use crate::types::DetectedFace;
use align::norm_crop_112;
use detector::ScrfdDetector;
use recognizer::ArcFaceRecognizer;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("faceblur")
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}

pub struct InsightFaceEngine {
    detector: ScrfdDetector,
    recognizer: ArcFaceRecognizer,
}

impl InsightFaceEngine {
    pub fn load(det_model: &Path, rec_model: &Path) -> Result<Self> {
        let env = get_ort_env()?;
        let detector = ScrfdDetector::load(env, det_model)?;
        let recognizer = ArcFaceRecognizer::load(env, rec_model)?;
        Ok(Self {
            detector,
            recognizer,
        })
    }

    pub fn detect(&mut self, img: &RgbImage, score_thresh: f32) -> Result<Vec<DetectedFace>> {
        self.detector.detect(img, score_thresh, 0.4)
    }

    pub fn extract_embedding(&mut self, img: &RgbImage, face: &DetectedFace) -> Result<Vec<f32>> {
        let aligned = norm_crop_112(img, &face.landmarks);
        self.recognizer.embed(&aligned)
    }

    pub fn detect_and_embed(
        &mut self,
        img: &RgbImage,
        score_thresh: f32,
    ) -> Result<Vec<(DetectedFace, Vec<f32>)>> {
        let faces = self.detect(img, score_thresh)?;
        let mut results = Vec::with_capacity(faces.len());
        for face in faces {
            let emb = self.extract_embedding(img, &face)?;
            results.push((face, emb));
        }
        Ok(results)
    }
}
