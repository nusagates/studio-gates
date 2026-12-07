use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

use crate::clustering::l2_normalize;

pub struct ArcFaceRecognizer {
    session: Session,
}

impl ArcFaceRecognizer {
    pub fn load(env: &Environment, model_path: &Path) -> Result<Self> {
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load ArcFace model from {}: {e}", model_path.display()))?;
        Ok(Self { session })
    }

    /// Computes a 512-dimensional L2-normalized embedding from an aligned 112x112 RGB face image.
    pub fn embed(&mut self, aligned_112: &RgbImage) -> Result<Vec<f32>> {
        let size = 112usize;
        let plane = size * size;
        let mut input_data = vec![0.0f32; 3 * plane];

        for y in 0..size {
            for x in 0..size {
                let px = aligned_112.get_pixel(x as u32, y as u32).0;
                let idx = y * size + x;
                // BGR order, normalized (px - 127.5) / 127.5
                input_data[idx] = (px[2] as f32 - 127.5) / 127.5;
                input_data[plane + idx] = (px[1] as f32 - 127.5) / 127.5;
                input_data[2 * plane + idx] = (px[0] as f32 - 127.5) / 127.5;
            }
        }

        let input_tensor = Tensor::from_array(([1usize, 3, size, size], input_data))?;
        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let mut emb = data.to_vec();
        l2_normalize(&mut emb);
        Ok(emb)
    }
}
