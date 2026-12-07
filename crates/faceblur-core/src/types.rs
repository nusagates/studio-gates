use std::sync::Arc;

use image::{RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    pub fn translate(&self, dx: f32, dy: f32) -> BBox {
        BBox {
            x1: self.x1 + dx,
            y1: self.y1 + dy,
            x2: self.x2 + dx,
            y2: self.y2 + dy,
        }
    }

    pub fn iou(&self, other: &BBox) -> f32 {
        let xx1 = self.x1.max(other.x1);
        let yy1 = self.y1.max(other.y1);
        let xx2 = self.x2.min(other.x2);
        let yy2 = self.y2.min(other.y2);

        let w = (xx2 - xx1).max(0.0);
        let h = (yy2 - yy1).max(0.0);
        let inter = w * h;
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectedFace {
    pub bbox: BBox,
    pub score: f32,
    /// 5 facial landmarks: left eye, right eye, nose, left mouth, right mouth.
    pub landmarks: [[f32; 2]; 5],
}

impl DetectedFace {
    /// Returns the bounding box for the requested facial region (`FullFace`, `MouthOnly`, or `EyesOnly`).
    pub fn target_bbox(&self, region: TargetRegion) -> BBox {
        match region {
            TargetRegion::FullFace => self.bbox,
            TargetRegion::MouthOnly => {
                let l = self.landmarks[3];
                let r = self.landmarks[4];
                let mx = (l[0] + r[0]) * 0.5;
                let my = (l[1] + r[1]) * 0.5;
                let span = (r[0] - l[0]).hypot(r[1] - l[1]);
                let w = (span * 1.50).max(self.bbox.width() * 0.42);
                let h = (span * 0.95).max(self.bbox.height() * 0.23);
                BBox {
                    x1: mx - w * 0.5,
                    y1: my - h * 0.5,
                    x2: mx + w * 0.5,
                    y2: my + h * 0.5,
                }
            }
            TargetRegion::EyesOnly => {
                let l = self.landmarks[0];
                let r = self.landmarks[1];
                let ex = (l[0] + r[0]) * 0.5;
                let ey = (l[1] + r[1]) * 0.5;
                let span = (r[0] - l[0]).hypot(r[1] - l[1]);
                let w = (span * 1.90).max(self.bbox.width() * 0.68);
                let h = (span * 0.72).max(self.bbox.height() * 0.22);
                BBox {
                    x1: ex - w * 0.5,
                    y1: ey - h * 0.5,
                    x2: ex + w * 0.5,
                    y2: ey + h * 0.5,
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FaceObservation {
    pub frame_index: usize,
    pub timestamp_sec: f64,
    pub bbox: BBox,
    pub score: f32,
    pub embedding: Vec<f32>,
    pub thumbnail: RgbImage,
}

#[derive(Debug, Clone)]
pub struct PersonCluster {
    pub id: usize,
    pub name: String,
    pub blur_enabled: bool,
    pub style_override: Option<BlurStyle>,
    pub region_override: Option<TargetRegion>,
    pub centroid: Vec<f32>,
    pub thumbnail: RgbImage,
    pub best_score: f32,
    pub appearance_count: usize,
    pub sample_timestamps: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmojiKind {
    Smile,
    Cool,
    Laugh,
    HeartEyes,
    Heart,
    Cat,
    Star,
}

impl EmojiKind {
    pub const ALL: [EmojiKind; 7] = [
        EmojiKind::Smile,
        EmojiKind::Cool,
        EmojiKind::Laugh,
        EmojiKind::HeartEyes,
        EmojiKind::Heart,
        EmojiKind::Cat,
        EmojiKind::Star,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            EmojiKind::Smile => "😊 Smile",
            EmojiKind::Cool => "😎 Cool",
            EmojiKind::Laugh => "😂 Laugh",
            EmojiKind::HeartEyes => "😍 Love",
            EmojiKind::Heart => "❤️ Heart",
            EmojiKind::Cat => "🐱 Cat",
            EmojiKind::Star => "⭐ Star",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetRegion {
    FullFace,
    MouthOnly,
    EyesOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlurStyle {
    Gaussian,
    Pixelate,
    Emoji(EmojiKind),
    CustomImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskShape {
    FeatheredOval,
    Box,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlurSettings {
    pub style: BlurStyle,
    pub mask_shape: MaskShape,
    #[serde(default = "default_target_region")]
    pub target_region: TargetRegion,
    /// Blur strength: sigma for Gaussian (5..60), block size for Pixelate (6..48).
    pub strength: f32,
    /// Extra padding around detected face box as a fraction of box size (e.g. 0.15 = 15%).
    pub padding: f32,
    /// Cosine similarity threshold to match a detected face against selected people.
    pub similarity_threshold: f32,
    /// Optional custom RGBA sticker image when `style == BlurStyle::CustomImage`.
    #[serde(skip)]
    pub custom_sticker: Option<Arc<RgbaImage>>,
}

fn default_target_region() -> TargetRegion {
    TargetRegion::FullFace
}

impl Default for BlurSettings {
    fn default() -> Self {
        Self {
            style: BlurStyle::Gaussian,
            mask_shape: MaskShape::FeatheredOval,
            target_region: TargetRegion::FullFace,
            strength: 24.0,
            padding: 0.18,
            similarity_threshold: 0.42,
            custom_sticker: None,
        }
    }
}
