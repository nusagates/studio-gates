pub mod blur;
pub mod clustering;
pub mod emoji;
pub mod insightface;
pub mod types;

pub use blur::{apply_blur_to_frame, crop_face_thumbnail};
pub use clustering::{
    MergeSuggestion, apply_merge_suggestions, cluster_faces, cosine_similarity, l2_normalize,
    merge_people, suggest_merges,
};
pub use emoji::{get_emoji_sticker, overlay_rgba_sticker};
pub use insightface::InsightFaceEngine;
pub use types::{
    BBox, BlurSettings, BlurStyle, DetectedFace, EmojiKind, FaceObservation, MaskShape,
    PersonCluster, TargetRegion,
};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_cosine_similarity_and_clustering() {
        let mut e1 = vec![1.0, 0.0, 0.0];
        l2_normalize(&mut e1);
        let mut e2 = vec![0.98, 0.19, 0.0];
        l2_normalize(&mut e2);
        let mut e3 = vec![0.0, 1.0, 0.0];
        l2_normalize(&mut e3);

        assert!(cosine_similarity(&e1, &e2) > 0.95);
        assert!(cosine_similarity(&e1, &e3).abs() < 1e-5);

        let dummy_thumb = RgbImage::new(16, 16);
        let obs = vec![
            FaceObservation {
                frame_index: 0,
                timestamp_sec: 0.0,
                bbox: BBox { x1: 10.0, y1: 10.0, x2: 110.0, y2: 110.0 },
                score: 0.95,
                embedding: e1,
                thumbnail: dummy_thumb.clone(),
            },
            FaceObservation {
                frame_index: 1,
                timestamp_sec: 0.5,
                bbox: BBox { x1: 12.0, y1: 12.0, x2: 112.0, y2: 112.0 },
                score: 0.90,
                embedding: e2,
                thumbnail: dummy_thumb.clone(),
            },
            FaceObservation {
                frame_index: 2,
                timestamp_sec: 1.0,
                bbox: BBox { x1: 20.0, y1: 20.0, x2: 120.0, y2: 120.0 },
                score: 0.92,
                embedding: e3,
                thumbnail: dummy_thumb,
            },
        ];

        let clusters = cluster_faces(&obs, 0.5);
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].appearance_count, 2);
        assert_eq!(clusters[1].appearance_count, 1);
    }

    #[test]
    fn test_blur_modifies_target_region_only() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([10, 20, 30]));
        // Draw a sharp bright square in the center
        for y in 40..60 {
            for x in 40..60 {
                img.put_pixel(x, y, Rgb([250, 250, 250]));
            }
        }
        let target = BBox {
            x1: 35.0,
            y1: 35.0,
            x2: 65.0,
            y2: 65.0,
        };
        let settings = BlurSettings {
            style: BlurStyle::Pixelate,
            mask_shape: MaskShape::FeatheredOval,
            strength: 8.0,
            padding: 0.1,
            similarity_threshold: 0.4,
            target_region: TargetRegion::FullFace,
            custom_sticker: None,
        };
        apply_blur_to_frame(&mut img, &[target], &settings);
        // Corner far from target must remain untouched
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn test_emoji_overlay_all_variants() {
        for kind in EmojiKind::ALL {
            let mut img = RgbImage::from_pixel(120, 120, Rgb([15, 25, 35]));
            let target = BBox {
                x1: 30.0,
                y1: 30.0,
                x2: 90.0,
                y2: 90.0,
            };
            let settings = BlurSettings {
                style: BlurStyle::Emoji(kind),
                mask_shape: MaskShape::FeatheredOval,
                strength: 20.0,
                padding: 0.15,
                similarity_threshold: 0.4,
                target_region: TargetRegion::FullFace,
                custom_sticker: None,
            };
            apply_blur_to_frame(&mut img, &[target], &settings);
            // Center pixel must be modified by the emoji sticker
            assert_ne!(img.get_pixel(60, 60).0, [15, 25, 35]);
            // Corner far from target must remain untouched
            assert_eq!(img.get_pixel(0, 0).0, [15, 25, 35]);
        }
    }

    #[test]
    fn test_custom_sticker_overlay() {
        let mut img = RgbImage::from_pixel(100, 100, Rgb([10, 20, 30]));
        let sticker = image::RgbaImage::from_pixel(32, 32, image::Rgba([200, 100, 50, 255]));
        let target = BBox {
            x1: 30.0,
            y1: 30.0,
            x2: 70.0,
            y2: 70.0,
        };
        let settings = BlurSettings {
            style: BlurStyle::CustomImage,
            mask_shape: MaskShape::Box,
            strength: 10.0,
            padding: 0.0,
            similarity_threshold: 0.4,
            target_region: TargetRegion::FullFace,
            custom_sticker: Some(std::sync::Arc::new(sticker)),
        };
        apply_blur_to_frame(&mut img, &[target], &settings);
        assert_eq!(img.get_pixel(50, 50).0, [200, 100, 50]);
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn test_mouth_only_target_bbox() {
        let face = DetectedFace {
            bbox: BBox { x1: 100.0, y1: 100.0, x2: 200.0, y2: 220.0 },
            score: 0.99,
            landmarks: [
                [130.0, 140.0], // left eye
                [170.0, 140.0], // right eye
                [150.0, 165.0], // nose
                [132.0, 190.0], // left mouth
                [168.0, 190.0], // right mouth
            ],
        };
        let mouth = face.target_bbox(TargetRegion::MouthOnly);
        assert!(mouth.y1 > 165.0);
        assert!(mouth.y2 < 220.0);
        assert!(mouth.width() < face.bbox.width());
        assert!(mouth.height() < face.bbox.height() * 0.4);
    }

    #[test]
    fn test_merge_people_combines_counts_and_centroid() {
        let thumb = RgbImage::new(8, 8);
        let c1 = PersonCluster {
            id: 0,
            name: "P1".into(),
            blur_enabled: true,
            style_override: Some(BlurStyle::Pixelate),
            region_override: Some(TargetRegion::MouthOnly),
            centroid: vec![1.0, 0.0],
            thumbnail: thumb.clone(),
            best_score: 0.9,
            appearance_count: 10,
            sample_timestamps: vec![0.5, 2.0],
        };
        let c2 = PersonCluster {
            id: 1,
            name: "P2".into(),
            blur_enabled: false,
            style_override: None,
            region_override: None,
            centroid: vec![0.0, 1.0],
            thumbnail: thumb.clone(),
            best_score: 0.8,
            appearance_count: 5,
            sample_timestamps: vec![1.0],
        };
        let c3 = PersonCluster {
            id: 2,
            name: "P3".into(),
            blur_enabled: false,
            style_override: None,
            region_override: None,
            centroid: vec![-1.0, 0.0],
            thumbnail: thumb,
            best_score: 0.7,
            appearance_count: 3,
            sample_timestamps: vec![3.0],
        };

        let merged = merge_people(vec![c1, c2, c3], &[0, 1]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].name, "P1");
        assert_eq!(merged[0].appearance_count, 15);
        assert!(merged[0].blur_enabled);
        assert_eq!(merged[0].style_override, Some(BlurStyle::Pixelate));
        assert_eq!(merged[0].region_override, Some(TargetRegion::MouthOnly));
        assert_eq!(merged[0].sample_timestamps.len(), 3);
    }

    #[test]
    fn test_suggest_merges_and_apply_all() {
        let thumb = RgbImage::new(8, 8);
        let mut c1_emb = vec![1.0, 0.0, 0.0];
        l2_normalize(&mut c1_emb);
        let mut c2_emb = vec![0.35, 0.93, 0.0]; // ~0.35 cosine sim with c1
        l2_normalize(&mut c2_emb);
        let mut c3_emb = vec![0.0, 0.0, 1.0]; // 0.0 sim with c1
        l2_normalize(&mut c3_emb);

        let clusters = vec![
            PersonCluster {
                id: 0,
                name: "Person 1".into(),
                blur_enabled: true,
                style_override: None,
                region_override: None,
                centroid: c1_emb,
                thumbnail: thumb.clone(),
                best_score: 0.95,
                appearance_count: 20,
                sample_timestamps: vec![0.5],
            },
            PersonCluster {
                id: 1,
                name: "Person 2".into(),
                blur_enabled: false,
                style_override: None,
                region_override: None,
                centroid: c2_emb,
                thumbnail: thumb.clone(),
                best_score: 0.70,
                appearance_count: 3,
                sample_timestamps: vec![1.0],
            },
            PersonCluster {
                id: 2,
                name: "Person 3".into(),
                blur_enabled: false,
                style_override: None,
                region_override: None,
                centroid: c3_emb,
                thumbnail: thumb,
                best_score: 0.90,
                appearance_count: 15,
                sample_timestamps: vec![2.0],
            },
        ];

        let suggestions = suggest_merges(&clusters, 0.28);
        assert_eq!(suggestions.len(), 1);
        assert_eq!(suggestions[0].target_id, 0);
        assert_eq!(suggestions[0].candidate_ids, vec![1]);

        let merged = apply_merge_suggestions(clusters, &suggestions);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].appearance_count, 23);
    }
}
