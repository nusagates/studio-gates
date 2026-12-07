use crate::types::{FaceObservation, PersonCluster};

pub fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Groups face observations into unique person clusters using greedy centroid clustering
/// seeded by highest-quality (sharpest/largest) face detections first.
pub fn cluster_faces(observations: &[FaceObservation], similarity_thresh: f32) -> Vec<PersonCluster> {
    if observations.is_empty() {
        return Vec::new();
    }

    // Sort indices by quality descending so clear frontal faces seed cluster centroids.
    let mut indices: Vec<usize> = (0..observations.len()).collect();
    indices.sort_by(|&a, &b| {
        let qa = observations[a].score * observations[a].bbox.area().sqrt();
        let qb = observations[b].score * observations[b].bbox.area().sqrt();
        qb.partial_cmp(&qa).unwrap_or(std::cmp::Ordering::Equal)
    });

    struct AccumCluster {
        centroid_sum: Vec<f32>,
        centroid_norm: Vec<f32>,
        best_obs_idx: usize,
        best_quality: f32,
        count: usize,
        timestamps: Vec<f64>,
    }

    let mut clusters: Vec<AccumCluster> = Vec::new();

    for &idx in &indices {
        let obs = &observations[idx];
        let quality = obs.score * obs.bbox.area().sqrt();

        let mut best_cluster = None;
        let mut best_sim = similarity_thresh;

        for (c_idx, cluster) in clusters.iter().enumerate() {
            let sim = cosine_similarity(&obs.embedding, &cluster.centroid_norm);
            if sim >= best_sim {
                best_sim = sim;
                best_cluster = Some(c_idx);
            }
        }

        if let Some(c_idx) = best_cluster {
            let c = &mut clusters[c_idx];
            for (sum_val, &emb_val) in c.centroid_sum.iter_mut().zip(obs.embedding.iter()) {
                *sum_val += emb_val;
            }
            c.centroid_norm.clone_from(&c.centroid_sum);
            l2_normalize(&mut c.centroid_norm);
            c.count += 1;
            c.timestamps.push(obs.timestamp_sec);

            if quality > c.best_quality {
                c.best_quality = quality;
                c.best_obs_idx = idx;
            }
        } else {
            let mut norm = obs.embedding.clone();
            l2_normalize(&mut norm);
            clusters.push(AccumCluster {
                centroid_sum: norm.clone(),
                centroid_norm: norm,
                best_obs_idx: idx,
                best_quality: quality,
                count: 1,
                timestamps: vec![obs.timestamp_sec],
            });
        }
    }

    // Sort by appearance count descending, then best quality descending
    clusters.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| {
                b.best_quality
                    .partial_cmp(&a.best_quality)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    clusters
        .into_iter()
        .enumerate()
        .map(|(i, mut c)| {
            c.timestamps
                .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            c.timestamps.dedup_by(|a, b| (*a - *b).abs() < 0.25);
            let best_obs = &observations[c.best_obs_idx];
            PersonCluster {
                id: i,
                name: format!("Person {}", i + 1),
                blur_enabled: false,
                style_override: None,
                region_override: None,
                centroid: c.centroid_norm,
                thumbnail: best_obs.thumbnail.clone(),
                best_score: best_obs.score,
                appearance_count: c.count,
                sample_timestamps: c.timestamps,
            }
        })
        .collect()
}

/// Merges multiple `PersonCluster` entries (identified by `merge_ids`) into a single cluster
/// with a weighted-average L2-normalized centroid, combined appearance count, and merged timestamps.
pub fn merge_people(clusters: Vec<PersonCluster>, merge_ids: &[usize]) -> Vec<PersonCluster> {
    if merge_ids.len() < 2 {
        return clusters;
    }

    let mut to_merge = Vec::new();
    let mut remaining = Vec::new();

    for c in clusters {
        if merge_ids.contains(&c.id) {
            to_merge.push(c);
        } else {
            remaining.push(c);
        }
    }

    if to_merge.len() < 2 {
        remaining.extend(to_merge);
        return remaining;
    }

    // Pick the cluster with the highest appearance count / best_score as the primary
    to_merge.sort_by(|a, b| {
        b.appearance_count
            .cmp(&a.appearance_count)
            .then_with(|| {
                b.best_score
                    .partial_cmp(&a.best_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let dim = to_merge[0].centroid.len();
    let mut centroid_sum = vec![0.0f32; dim];
    let mut total_count = 0usize;
    let mut any_blur = false;
    let mut all_ts = Vec::new();
    let mut best_style = None;
    let mut best_region = None;

    for c in &to_merge {
        let weight = c.appearance_count.max(1) as f32;
        for (sum_v, &emb_v) in centroid_sum.iter_mut().zip(c.centroid.iter()) {
            *sum_v += emb_v * weight;
        }
        total_count += c.appearance_count;
        any_blur |= c.blur_enabled;
        if best_style.is_none() && c.style_override.is_some() {
            best_style = c.style_override;
        }
        if best_region.is_none() && c.region_override.is_some() {
            best_region = c.region_override;
        }
        all_ts.extend_from_slice(&c.sample_timestamps);
    }

    l2_normalize(&mut centroid_sum);
    all_ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    all_ts.dedup_by(|a, b| (*a - *b).abs() < 0.25);

    let primary = to_merge.into_iter().next().unwrap();
    let merged = PersonCluster {
        id: primary.id,
        name: primary.name,
        blur_enabled: any_blur,
        style_override: best_style,
        region_override: best_region,
        centroid: centroid_sum,
        thumbnail: primary.thumbnail,
        best_score: primary.best_score,
        appearance_count: total_count,
        sample_timestamps: all_ts,
    };

    remaining.push(merged);
    remaining.sort_by(|a, b| b.appearance_count.cmp(&a.appearance_count));
    remaining
}

#[derive(Debug, Clone)]
pub struct MergeSuggestion {
    pub target_id: usize,
    pub candidate_ids: Vec<usize>,
    pub avg_similarity: f32,
}

/// Finds groups of clusters that likely belong to the same person (e.g. side profiles
/// or tilted faces slightly below the primary clustering threshold) so the user can
/// merge them in 1 click.
pub fn suggest_merges(clusters: &[PersonCluster], min_similarity: f32) -> Vec<MergeSuggestion> {
    if clusters.len() < 2 {
        return Vec::new();
    }

    // Order indices by appearance_count descending so major clusters act as anchors
    let mut order: Vec<usize> = (0..clusters.len()).collect();
    order.sort_by(|&a, &b| {
        clusters[b]
            .appearance_count
            .cmp(&clusters[a].appearance_count)
    });

    let mut assigned = vec![false; clusters.len()];
    let mut suggestions = Vec::new();

    for &anchor_idx in &order {
        if assigned[anchor_idx] {
            continue;
        }
        let anchor = &clusters[anchor_idx];
        let mut candidate_ids = Vec::new();
        let mut sim_sum = 0.0f32;

        for &other_idx in &order {
            if other_idx == anchor_idx || assigned[other_idx] {
                continue;
            }
            let sim = cosine_similarity(&anchor.centroid, &clusters[other_idx].centroid);
            if sim >= min_similarity {
                assigned[other_idx] = true;
                candidate_ids.push(clusters[other_idx].id);
                sim_sum += sim;
            }
        }

        if !candidate_ids.is_empty() {
            assigned[anchor_idx] = true;
            let avg_similarity = sim_sum / candidate_ids.len() as f32;
            suggestions.push(MergeSuggestion {
                target_id: anchor.id,
                candidate_ids,
                avg_similarity,
            });
        }
    }

    suggestions.sort_by(|a, b| {
        b.avg_similarity
            .partial_cmp(&a.avg_similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    suggestions
}

/// Applies a list of `MergeSuggestion` groups in one pass.
pub fn apply_merge_suggestions(
    mut clusters: Vec<PersonCluster>,
    suggestions: &[MergeSuggestion],
) -> Vec<PersonCluster> {
    for s in suggestions {
        let mut ids = Vec::with_capacity(1 + s.candidate_ids.len());
        ids.push(s.target_id);
        ids.extend_from_slice(&s.candidate_ids);
        clusters = merge_people(clusters, &ids);
    }
    clusters
}
