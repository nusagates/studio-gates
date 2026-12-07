use std::fs::{self, File};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use faceblur_core::{BlurSettings, BlurStyle, EmojiKind, PersonCluster, TargetRegion};
use image::{DynamicImage, ImageFormat, RgbImage};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedPerson {
    pub id: usize,
    pub name: String,
    pub blur_enabled: bool,
    #[serde(default)]
    pub style_override: Option<BlurStyle>,
    #[serde(default)]
    pub region_override: Option<TargetRegion>,
    pub centroid: Vec<f32>,
    pub thumbnail_png: Vec<u8>,
    pub best_score: f32,
    pub appearance_count: usize,
    pub sample_timestamps: Vec<f64>,
}

impl SavedPerson {
    pub fn from_cluster(c: &PersonCluster) -> Result<Self> {
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgb8(c.thumbnail.clone())
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .context("Failed to encode face thumbnail as PNG")?;

        Ok(Self {
            id: c.id,
            name: c.name.clone(),
            blur_enabled: c.blur_enabled,
            style_override: c.style_override,
            region_override: c.region_override,
            centroid: c.centroid.clone(),
            thumbnail_png: png_bytes,
            best_score: c.best_score,
            appearance_count: c.appearance_count,
            sample_timestamps: c.sample_timestamps.clone(),
        })
    }

    pub fn into_cluster(self) -> Result<PersonCluster> {
        let img = image::load_from_memory_with_format(&self.thumbnail_png, ImageFormat::Png)
            .context("Failed to decode face thumbnail PNG")?;
        Ok(PersonCluster {
            id: self.id,
            name: self.name,
            blur_enabled: self.blur_enabled,
            style_override: self.style_override,
            region_override: self.region_override,
            centroid: self.centroid,
            thumbnail: img.to_rgb8(),
            best_score: self.best_score,
            appearance_count: self.appearance_count,
            sample_timestamps: self.sample_timestamps,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceBlurProject {
    pub version: u32,
    pub video_path: PathBuf,
    pub sample_fps: f64,
    pub blur_settings: BlurSettings,
    pub selected_emoji: EmojiKind,
    pub custom_sticker_path: Option<PathBuf>,
    pub show_unblurred_boxes: bool,
    #[serde(default)]
    pub invert_blur_mode: bool,
    pub people: Vec<SavedPerson>,
}

pub fn save_project(path: &Path, project: &FaceBlurProject) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("Failed to create project file: {}", path.display()))?;
    serde_json::to_writer_pretty(file, project).context("Failed to serialize project JSON")?;
    Ok(())
}

pub fn load_project(path: &Path) -> Result<FaceBlurProject> {
    let data = fs::read_to_string(path)
        .with_context(|| format!("Failed to read project file: {}", path.display()))?;
    let project: FaceBlurProject =
        serde_json::from_str(&data).context("Invalid project file format")?;
    Ok(project)
}

#[allow(dead_code)]
fn _dummy_rgb(_: RgbImage) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_saved_person_roundtrip() {
        let thumb = RgbImage::from_pixel(16, 16, image::Rgb([100, 150, 200]));
        let cluster = PersonCluster {
            id: 0,
            name: "Alice".into(),
            blur_enabled: true,
            style_override: Some(BlurStyle::Emoji(EmojiKind::Heart)),
            region_override: Some(TargetRegion::EyesOnly),
            centroid: vec![0.5, 0.5],
            thumbnail: thumb,
            best_score: 0.94,
            appearance_count: 12,
            sample_timestamps: vec![1.0, 2.5],
        };

        let saved = SavedPerson::from_cluster(&cluster).unwrap();
        let restored = saved.into_cluster().unwrap();
        assert_eq!(restored.name, "Alice");
        assert!(restored.blur_enabled);
        assert_eq!(restored.appearance_count, 12);
        assert_eq!(restored.thumbnail.get_pixel(0, 0).0, [100, 150, 200]);
    }
}
