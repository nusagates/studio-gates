use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use egui::{Color32, ColorImage, CornerRadius, RichText, Stroke, TextureHandle, Vec2};
use faceblur_core::{
    BBox, BlurSettings, BlurStyle, DetectedFace, EmojiKind, FaceObservation, InsightFaceEngine,
    MaskShape, MergeSuggestion, PersonCluster, TargetRegion, apply_blur_to_frame,
    apply_merge_suggestions, cluster_faces, cosine_similarity, crop_face_thumbnail, merge_people,
    suggest_merges,
};
use image::RgbImage;

use crate::ffmpeg_manager;
use crate::i18n::{I18n, Language};
use crate::model_manager::{self, ModelPack};
use crate::project::{self, FaceBlurProject, SavedPerson};
use crate::video::{
    self, ExportOptions, ExportQuality, ExportResolution, FfmpegFrameReader, FfmpegFrameWriter,
    VideoInfo,
};

enum WorkerEvent {
    ModelProgress(f32, String),
    ModelReady(ModelPack, PathBuf, PathBuf),
    ModelError(String),

    FfmpegProgress(f32, String),
    FfmpegReady,
    FfmpegError(String),

    ScanProgress(f32, String),
    ScanComplete(Vec<PersonCluster>),
    ScanError(String),

    PreviewReady(f64, RgbImage, Vec<(DetectedFace, Vec<f32>)>),
    PreviewError(String),

    ExportProgress(f32, String),
    ExportComplete(PathBuf),
    ExportError(String),
}

enum PlayEvent {
    Frame(f64, RgbImage, Vec<(DetectedFace, Vec<f32>)>),
    Error(String),
    Finished,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BusyState {
    Idle,
    DownloadingModel,
    DownloadingFfmpeg,
    ScanningFaces,
    ExportingVideo,
}

struct PersonCard {
    cluster: PersonCluster,
    texture: TextureHandle,
    merge_selected: bool,
}

pub struct FaceBlurApp {
    lang: Language,
    i18n: I18n,
    ffmpeg_ok: bool,
    selected_pack: ModelPack,
    model_paths: Option<(PathBuf, PathBuf)>,

    video_info: Option<VideoInfo>,
    sample_fps: f64,
    blur_settings: BlurSettings,
    export_options: ExportOptions,
    selected_emoji: EmojiKind,
    custom_sticker_name: Option<String>,
    custom_sticker_path: Option<PathBuf>,
    current_project_path: Option<PathBuf>,
    show_unblurred_boxes: bool,
    invert_blur_mode: bool,

    people: Vec<PersonCard>,
    merge_suggestions: Vec<MergeSuggestion>,

    // Preview & playback state
    preview_time_sec: f64,
    last_requested_preview_time: f64,
    raw_preview_frame: Option<RgbImage>,
    preview_faces: Vec<(DetectedFace, Vec<f32>)>,
    preview_texture: Option<TextureHandle>,
    preview_dirty: bool,
    preview_loading: bool,
    is_playing: bool,
    play_stop_flag: Arc<AtomicBool>,
    play_rx: Option<Receiver<PlayEvent>>,

    // Background worker state
    busy: BusyState,
    progress: f32,
    status_text: String,
    error_text: Option<String>,
    cancel_flag: Arc<AtomicBool>,
    rx: Option<Receiver<WorkerEvent>>,
}

impl FaceBlurApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::apply_dark_theme(&cc.egui_ctx);

        let i18n = I18n::load_default();
        let ffmpeg_ok = video::check_ffmpeg_available();
        let selected_pack = ModelPack::BuffaloL;
        let model_paths = model_manager::get_model_paths(selected_pack)
            .or_else(|| model_manager::get_model_paths(ModelPack::BuffaloSc));

        let active_pack = if model_manager::get_model_paths(ModelPack::BuffaloL).is_some() {
            ModelPack::BuffaloL
        } else if model_manager::get_model_paths(ModelPack::BuffaloSc).is_some() {
            ModelPack::BuffaloSc
        } else {
            selected_pack
        };

        let status_text = if !ffmpeg_ok {
            i18n.t("ffmpeg.missing_status").to_string()
        } else if model_paths.is_some() {
            i18n.t("status.ready").to_string()
        } else {
            i18n.t("model.missing").to_string()
        };

        Self {
            lang: Language::English,
            i18n,
            ffmpeg_ok,
            selected_pack: active_pack,
            model_paths,
            video_info: None,
            sample_fps: 2.0,
            blur_settings: BlurSettings::default(),
            export_options: ExportOptions::default(),
            selected_emoji: EmojiKind::Smile,
            custom_sticker_name: None,
            custom_sticker_path: None,
            current_project_path: None,
            show_unblurred_boxes: true,
            invert_blur_mode: false,
            people: Vec::new(),
            merge_suggestions: Vec::new(),
            preview_time_sec: 0.0,
            last_requested_preview_time: -1.0,
            raw_preview_frame: None,
            preview_faces: Vec::new(),
            preview_texture: None,
            preview_dirty: false,
            preview_loading: false,
            is_playing: false,
            play_stop_flag: Arc::new(AtomicBool::new(false)),
            play_rx: None,
            busy: BusyState::Idle,
            progress: 0.0,
            status_text,
            error_text: None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            rx: None,
        }
    }

    fn apply_dark_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = Color32::from_rgb(18, 20, 26);
        visuals.panel_fill = Color32::from_rgb(22, 25, 32);
        visuals.faint_bg_color = Color32::from_rgb(30, 34, 44);
        visuals.extreme_bg_color = Color32::from_rgb(13, 15, 20);
        visuals.selection.bg_fill = Color32::from_rgb(56, 114, 224);
        visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(8);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(8);
        visuals.widgets.active.corner_radius = CornerRadius::same(8);
        ctx.set_visuals(visuals);
    }

    fn start_model_download(&mut self, ctx: &egui::Context) {
        let pack = self.selected_pack;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = BusyState::DownloadingModel;
        self.progress = 0.0;
        self.error_text = None;
        let pack_label = self.i18n.t(pack.label_key());
        self.status_text = self.i18n.fmt("model.downloading", &[("pack", pack_label)]);
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let res = model_manager::download_and_extract_pack(pack, |p, msg| {
                let _ = tx.send(WorkerEvent::ModelProgress(p, msg.to_string()));
                ctx_clone.request_repaint();
            });
            match res {
                Ok((det, rec)) => {
                    let _ = tx.send(WorkerEvent::ModelReady(pack, det, rec));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::ModelError(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn start_ffmpeg_download(&mut self, ctx: &egui::Context) {
        self.stop_playback();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = BusyState::DownloadingFfmpeg;
        self.progress = 0.0;
        self.error_text = None;
        self.status_text = self.i18n.t("ffmpeg.downloading").to_string();
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let res = ffmpeg_manager::download_ffmpeg_lgpl(|p, msg| {
                let _ = tx.send(WorkerEvent::FfmpegProgress(p, msg.to_string()));
                ctx_clone.request_repaint();
            });
            match res {
                Ok(()) => {
                    let _ = tx.send(WorkerEvent::FfmpegReady);
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::FfmpegError(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn pick_video(&mut self, ctx: &egui::Context) {
        self.stop_playback();
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Video Files", &["mp4", "mkv", "mov", "avi", "webm", "m4v"])
            .pick_file()
        else {
            return;
        };
        self.load_video_from_path(ctx, &path);
    }

    fn load_video_from_path(&mut self, ctx: &egui::Context, path: &std::path::Path) {
        self.stop_playback();
        match video::probe_video(path) {
            Ok(info) => {
                self.video_info = Some(info);
                self.current_project_path = None;
                self.people.clear();
                self.merge_suggestions.clear();
                self.preview_time_sec = 0.0;
                self.last_requested_preview_time = -1.0;
                self.raw_preview_frame = None;
                self.preview_faces.clear();
                self.preview_texture = None;
                self.error_text = None;
                self.status_text = self.i18n.t("status.video_loaded").to_string();
                self.request_preview_frame(ctx, 0.0);
            }
            Err(e) => {
                self.error_text = Some(self.i18n.fmt("error.open_video", &[("err", &format!("{e:#}"))]));
            }
        }
    }

    fn pick_custom_sticker(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Image Stickers", &["png", "jpg", "jpeg", "webp", "gif"])
            .pick_file()
        else {
            return;
        };

        match image::open(&path) {
            Ok(dyn_img) => {
                let rgba = dyn_img.to_rgba8();
                self.blur_settings.custom_sticker = Some(Arc::new(rgba));
                self.blur_settings.style = BlurStyle::CustomImage;
                self.custom_sticker_name = path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string());
                self.custom_sticker_path = Some(path);
                self.preview_dirty = true;
                self.error_text = None;
            }
            Err(e) => {
                self.error_text = Some(format!("Failed to load sticker image: {e:#}"));
            }
        }
    }

    fn save_project_clicked(&mut self) {
        if let Some(path) = self.current_project_path.clone() {
            self.save_project_to_path(&path);
        } else {
            self.save_project_as_dialog();
        }
    }

    fn save_project_as_dialog(&mut self) {
        let Some(info) = &self.video_info else {
            return;
        };

        let default_name = info
            .path
            .file_stem()
            .map(|s| format!("{}.faceblur", s.to_string_lossy()))
            .unwrap_or_else(|| "project.faceblur".into());

        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("FaceBlur Project", &["faceblur"])
            .save_file()
        else {
            return;
        };

        self.save_project_to_path(&path);
    }

    fn save_project_to_path(&mut self, path: &std::path::Path) {
        let Some(info) = &self.video_info else {
            return;
        };

        let res = (|| -> anyhow::Result<()> {
            let mut saved_people = Vec::with_capacity(self.people.len());
            for card in &self.people {
                saved_people.push(SavedPerson::from_cluster(&card.cluster)?);
            }

            let proj = FaceBlurProject {
                version: 1,
                video_path: info.path.clone(),
                sample_fps: self.sample_fps,
                blur_settings: self.blur_settings.clone(),
                selected_emoji: self.selected_emoji,
                custom_sticker_path: self.custom_sticker_path.clone(),
                show_unblurred_boxes: self.show_unblurred_boxes,
                invert_blur_mode: self.invert_blur_mode,
                people: saved_people,
            };

            project::save_project(path, &proj)
        })();

        match res {
            Ok(()) => {
                self.current_project_path = Some(path.to_path_buf());
                self.error_text = None;
                let p_str = path.display().to_string();
                self.status_text = self.i18n.fmt("status.project_saved", &[("path", &p_str)]);
            }
            Err(e) => {
                let err_str = format!("{e:#}");
                self.error_text = Some(self.i18n.fmt("error.project_save", &[("err", &err_str)]));
            }
        }
    }

    fn open_project_dialog(&mut self, ctx: &egui::Context) {
        self.stop_playback();
        let Some(path) = rfd::FileDialog::new()
            .add_filter("FaceBlur Project", &["faceblur"])
            .pick_file()
        else {
            return;
        };
        self.open_project_from_path(ctx, &path);
    }

    fn open_project_from_path(&mut self, ctx: &egui::Context, path: &std::path::Path) {
        self.stop_playback();
        let res = (|| -> anyhow::Result<FaceBlurProject> { project::load_project(path) })();
        let proj = match res {
            Ok(p) => p,
            Err(e) => {
                let err_str = format!("{e:#}");
                self.error_text = Some(self.i18n.fmt("error.project_load", &[("err", &err_str)]));
                return;
            }
        };

        let info = match video::probe_video(&proj.video_path) {
            Ok(i) => i,
            Err(e) => {
                let err_str = format!("{e:#}");
                self.error_text = Some(self.i18n.fmt("error.project_load", &[("err", &err_str)]));
                return;
            }
        };

        let mut restored_people = Vec::with_capacity(proj.people.len());
        for sp in proj.people {
            match sp.into_cluster() {
                Ok(cluster) => {
                    let tex = rgb_to_texture(ctx, &format!("person_{}", cluster.id), &cluster.thumbnail);
                    restored_people.push(PersonCard {
                        cluster,
                        texture: tex,
                        merge_selected: false,
                    });
                }
                Err(e) => {
                    let err_str = format!("{e:#}");
                    self.error_text = Some(self.i18n.fmt("error.project_load", &[("err", &err_str)]));
                    return;
                }
            }
        }

        let mut settings = proj.blur_settings;
        let mut custom_name = None;
        let mut custom_path = proj.custom_sticker_path;
        if let Some(ref sticker_path) = custom_path {
            if let Ok(dyn_img) = image::open(sticker_path) {
                settings.custom_sticker = Some(Arc::new(dyn_img.to_rgba8()));
                custom_name = sticker_path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string());
            } else {
                custom_path = None;
                if matches!(settings.style, BlurStyle::CustomImage) {
                    settings.style = BlurStyle::Emoji(proj.selected_emoji);
                }
            }
        }

        self.video_info = Some(info);
        self.current_project_path = Some(path.to_path_buf());
        self.sample_fps = proj.sample_fps;
        self.blur_settings = settings;
        self.selected_emoji = proj.selected_emoji;
        self.custom_sticker_name = custom_name;
        self.custom_sticker_path = custom_path;
        self.show_unblurred_boxes = proj.show_unblurred_boxes;
        self.invert_blur_mode = proj.invert_blur_mode;
        self.people = restored_people;
        self.recompute_merge_suggestions();

        self.preview_time_sec = 0.0;
        self.last_requested_preview_time = -1.0;
        self.raw_preview_frame = None;
        self.preview_faces.clear();
        self.preview_texture = None;
        self.error_text = None;

        let cnt = self.people.len().to_string();
        self.status_text = self.i18n.fmt("status.project_loaded", &[("count", &cnt)]);
        self.request_preview_frame(ctx, 0.0);
    }

    fn start_scan(&mut self, ctx: &egui::Context) {
        self.stop_playback();
        let Some(info) = self.video_info.clone() else {
            return;
        };
        let Some((det_path, rec_path)) = self.model_paths.clone() else {
            self.error_text = Some(self.i18n.t("model.missing_error").to_string());
            return;
        };

        self.cancel_flag.store(false, Ordering::Relaxed);
        let cancel = self.cancel_flag.clone();
        let sample_fps = self.sample_fps;
        let sim_thresh = self.blur_settings.similarity_threshold;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = BusyState::ScanningFaces;
        self.progress = 0.0;
        self.error_text = None;
        self.people.clear();
        self.merge_suggestions.clear();
        self.status_text = self.i18n.t("status.loading_model").to_string();
        let msg_scanning = self.i18n.t("status.scanning").to_string();
        let msg_clustering = self.i18n.t("status.clustering").to_string();
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let run = (|| -> anyhow::Result<Vec<PersonCluster>> {
                let mut engine = InsightFaceEngine::load(&det_path, &rec_path)?;
                let mut reader = FfmpegFrameReader::open(&info, Some(sample_fps))?;
                let total_samples = ((info.duration_sec * sample_fps).ceil() as usize).max(1);

                let mut observations = Vec::new();
                let mut frame_idx = 0usize;

                while let Some(frame) = reader.read_frame()? {
                    if cancel.load(Ordering::Relaxed) {
                        anyhow::bail!("Scan cancelled by user.");
                    }

                    let ts = frame_idx as f64 / sample_fps;
                    let detected = engine.detect_and_embed(&frame, 0.50)?;
                    for (face, emb) in detected {
                        if face.bbox.width() < 20.0 || face.bbox.height() < 20.0 {
                            continue;
                        }
                        let thumb = crop_face_thumbnail(&frame, &face.bbox, 112);
                        observations.push(FaceObservation {
                            frame_index: frame_idx,
                            timestamp_sec: ts,
                            bbox: face.bbox,
                            score: face.score,
                            embedding: emb,
                            thumbnail: thumb,
                        });
                    }

                    frame_idx += 1;
                    let p = (frame_idx as f32 / total_samples as f32).min(0.95);
                    let status = msg_scanning
                        .replace("{done}", &frame_idx.to_string())
                        .replace("{total}", &total_samples.to_string())
                        .replace("{faces}", &observations.len().to_string());
                    let _ = tx.send(WorkerEvent::ScanProgress(p, status));
                    ctx_clone.request_repaint();
                }

                let _ = tx.send(WorkerEvent::ScanProgress(0.97, msg_clustering));
                ctx_clone.request_repaint();

                Ok(cluster_faces(&observations, sim_thresh))
            })();

            match run {
                Ok(clusters) => {
                    let _ = tx.send(WorkerEvent::ScanComplete(clusters));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::ScanError(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn request_preview_frame(&mut self, ctx: &egui::Context, timestamp_sec: f64) {
        if self.busy != BusyState::Idle || self.preview_loading {
            return;
        }
        let Some(info) = self.video_info.clone() else {
            return;
        };
        let model_paths = self.model_paths.clone();

        self.last_requested_preview_time = timestamp_sec;
        self.preview_loading = true;

        let (tx, rx) = mpsc::channel();
        // Only overwrite rx if idle
        self.rx = Some(rx);
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let res = (|| -> anyhow::Result<(RgbImage, Vec<(DetectedFace, Vec<f32>)>)> {
                let raw_frame = video::extract_single_frame(&info, timestamp_sec)?;
                let frame = downscale_for_preview(raw_frame, 800);
                let faces = if let Some((det, rec)) = model_paths {
                    let mut engine = InsightFaceEngine::load(&det, &rec)?;
                    engine.detect_and_embed(&frame, 0.45)?
                } else {
                    Vec::new()
                };
                Ok((frame, faces))
            })();

            match res {
                Ok((frame, faces)) => {
                    let _ = tx.send(WorkerEvent::PreviewReady(timestamp_sec, frame, faces));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::PreviewError(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn start_export(&mut self, ctx: &egui::Context) {
        self.stop_playback();
        let Some(info) = self.video_info.clone() else {
            return;
        };
        let Some((det_path, rec_path)) = self.model_paths.clone() else {
            self.error_text = Some(self.i18n.t("model.missing_error").to_string());
            return;
        };

        let targets: Vec<(Vec<f32>, Option<BlurStyle>, Option<TargetRegion>)> = self
            .people
            .iter()
            .filter(|p| p.cluster.blur_enabled)
            .map(|p| {
                (
                    p.cluster.centroid.clone(),
                    p.cluster.style_override,
                    p.cluster.region_override,
                )
            })
            .collect();

        if targets.is_empty() && !self.invert_blur_mode {
            self.error_text = Some(self.i18n.t("error.no_target").to_string());
            return;
        }

        let default_name = info
            .path
            .file_stem()
            .map(|s| format!("{}_blurred.mp4", s.to_string_lossy()))
            .unwrap_or_else(|| "output_blurred.mp4".into());

        let Some(output_path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("MP4 Video", &["mp4"])
            .save_file()
        else {
            return;
        };

        self.cancel_flag.store(false, Ordering::Relaxed);
        let cancel = self.cancel_flag.clone();
        let settings = self.blur_settings.clone();
        let export_opts = self.export_options;
        let invert_mode = self.invert_blur_mode;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy = BusyState::ExportingVideo;
        self.progress = 0.0;
        self.error_text = None;
        self.status_text = self.i18n.t("status.export_starting").to_string();
        let msg_progress = self.i18n.t("status.export_progress").to_string();
        let msg_finishing = self.i18n.t("status.export_finishing").to_string();
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let run = (|| -> anyhow::Result<PathBuf> {
                let mut engine = InsightFaceEngine::load(&det_path, &rec_path)?;
                let mut reader = FfmpegFrameReader::open(&info, None)?;
                let mut writer =
                    FfmpegFrameWriter::open_with_options(&info, &output_path, &export_opts)?;

                let total = info.estimated_frames.max(1);
                let mut frame_idx = 0usize;

                // Short-term persistence (hold box + style + velocity up to 2 frames if face briefly misses)
                let mut prev_boxes: Vec<(BBox, BlurStyle, (f32, f32), u8)> = Vec::new();

                while let Some(mut frame) = reader.read_frame()? {
                    if cancel.load(Ordering::Relaxed) {
                        anyhow::bail!("Export cancelled by user.");
                    }

                    let detected = engine.detect_and_embed(&frame, 0.38)?;
                    let mut matched_boxes: Vec<(BBox, BlurStyle, (f32, f32))> = Vec::new();

                    for (face, emb) in &detected {
                        if let Some((style, region)) = classify_face_effect(
                            emb,
                            &targets,
                            settings.similarity_threshold,
                            invert_mode,
                            settings.style,
                            settings.target_region,
                        ) {
                            let target_b = face.target_bbox(region);
                            let vel = estimate_box_velocity(&target_b, &prev_boxes);
                            matched_boxes.push((target_b, style, vel));
                        }
                    }

                    // Keep brief velocity-predicted persistence for any previous box not re-detected this frame
                    let mut next_prev: Vec<(BBox, BlurStyle, (f32, f32), u8)> =
                        matched_boxes.iter().map(|&(b, s, v)| (b, s, v, 2)).collect();
                    for &(old_box, old_style, (vx, vy), ttl) in &prev_boxes {
                        if ttl > 0 {
                            let predicted_box = old_box.translate(vx, vy);
                            let still_covered = matched_boxes
                                .iter()
                                .any(|(b, _, _)| b.iou(&old_box) > 0.25 || b.iou(&predicted_box) > 0.25);
                            if !still_covered {
                                matched_boxes.push((predicted_box, old_style, (vx * 0.85, vy * 0.85)));
                                next_prev.push((predicted_box, old_style, (vx * 0.85, vy * 0.85), ttl - 1));
                            }
                        }
                    }
                    prev_boxes = next_prev;

                    for (bbox, style, _) in matched_boxes {
                        let mut per_face = settings.clone();
                        per_face.style = style;
                        apply_blur_to_frame(&mut frame, &[bbox], &per_face);
                    }

                    writer.write_frame(&frame)?;
                    frame_idx += 1;

                    if frame_idx.is_multiple_of(5) || frame_idx == total {
                        let p = (frame_idx as f32 / total as f32).min(0.99);
                        let status = msg_progress
                            .replace("{done}", &frame_idx.to_string())
                            .replace("{total}", &total.to_string());
                        let _ = tx.send(WorkerEvent::ExportProgress(p, status));
                        ctx_clone.request_repaint();
                    }
                }

                let _ = tx.send(WorkerEvent::ExportProgress(0.99, msg_finishing));
                ctx_clone.request_repaint();

                writer.finish()?;
                Ok(output_path)
            })();

            match run {
                Ok(out) => {
                    let _ = tx.send(WorkerEvent::ExportComplete(out));
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::ExportError(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let Some(rx) = self.rx.as_ref() else {
            return;
        };

        let mut finished = false;
        let mut scan_completed = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                WorkerEvent::ModelProgress(p, msg) => {
                    self.progress = p;
                    self.status_text = msg;
                }
                WorkerEvent::ModelReady(pack, det, rec) => {
                    self.selected_pack = pack;
                    self.model_paths = Some((det, rec));
                    self.busy = BusyState::Idle;
                    self.progress = 1.0;
                    self.status_text = self.i18n.t("model.ready").to_string();
                    finished = true;
                }
                WorkerEvent::ModelError(err) => {
                    self.busy = BusyState::Idle;
                    self.error_text = Some(err);
                    finished = true;
                }
                WorkerEvent::FfmpegProgress(p, msg) => {
                    self.progress = p;
                    self.status_text = msg;
                }
                WorkerEvent::FfmpegReady => {
                    self.ffmpeg_ok = true;
                    self.busy = BusyState::Idle;
                    self.progress = 1.0;
                    self.status_text = self.i18n.t("ffmpeg.ready_status").to_string();
                    finished = true;
                }
                WorkerEvent::FfmpegError(err) => {
                    self.busy = BusyState::Idle;
                    self.error_text = Some(err);
                    finished = true;
                }
                WorkerEvent::ScanProgress(p, msg) => {
                    self.progress = p;
                    self.status_text = msg;
                }
                WorkerEvent::ScanComplete(clusters) => {
                    self.people = clusters
                        .into_iter()
                        .map(|c| {
                            let tex = rgb_to_texture(
                                ctx,
                                &format!("person_{}", c.id),
                                &c.thumbnail,
                            );
                            PersonCard {
                                cluster: c,
                                texture: tex,
                                merge_selected: false,
                            }
                        })
                        .collect();
                    self.busy = BusyState::Idle;
                    self.progress = 1.0;
                    let count_str = self.people.len().to_string();
                    self.status_text = self.i18n.fmt("status.scan_complete", &[("count", &count_str)]);
                    scan_completed = true;
                    self.preview_dirty = true;
                    finished = true;
                }
                WorkerEvent::ScanError(err) => {
                    self.busy = BusyState::Idle;
                    self.error_text = Some(err);
                    finished = true;
                }
                WorkerEvent::PreviewReady(ts, frame, faces) => {
                    self.preview_time_sec = ts;
                    self.raw_preview_frame = Some(frame);
                    self.preview_faces = faces;
                    self.preview_dirty = true;
                    self.preview_loading = false;
                    finished = true;
                }
                WorkerEvent::PreviewError(err) => {
                    self.preview_loading = false;
                    self.error_text = Some(err);
                    finished = true;
                }
                WorkerEvent::ExportProgress(p, msg) => {
                    self.progress = p;
                    self.status_text = msg;
                }
                WorkerEvent::ExportComplete(path) => {
                    self.busy = BusyState::Idle;
                    self.progress = 1.0;
                    let p_str = path.display().to_string();
                    self.status_text = self.i18n.fmt("status.export_complete", &[("path", &p_str)]);
                    finished = true;
                }
                WorkerEvent::ExportError(err) => {
                    self.busy = BusyState::Idle;
                    self.error_text = Some(err);
                    finished = true;
                }
            }
        }

        if finished {
            self.rx = None;
        }
        if scan_completed {
            self.recompute_merge_suggestions();
        }
    }

    fn start_playback(&mut self, ctx: &egui::Context) {
        if self.busy != BusyState::Idle {
            return;
        }
        let Some(info) = self.video_info.clone() else {
            return;
        };

        self.stop_playback();

        let start_sec = if self.preview_time_sec >= (info.duration_sec - 0.15).max(0.0) {
            0.0
        } else {
            self.preview_time_sec
        };

        self.play_stop_flag.store(false, Ordering::Relaxed);
        let stop_flag = self.play_stop_flag.clone();
        let model_paths = self.model_paths.clone();
        let (tx, rx) = mpsc::sync_channel::<PlayEvent>(2);
        self.play_rx = Some(rx);
        self.is_playing = true;
        let ctx_clone = ctx.clone();

        thread::spawn(move || {
            let run = (|| -> anyhow::Result<()> {
                let preview_fps = info.fps.clamp(1.0, 24.0);
                let frame_interval = Duration::from_secs_f64(1.0 / preview_fps);
                let mut engine = match model_paths {
                    Some((det, rec)) => Some(InsightFaceEngine::load(&det, &rec)?),
                    None => None,
                };
                let mut reader = FfmpegFrameReader::open_from(&info, start_sec, Some(preview_fps))?;
                let mut frame_idx = 0usize;
                // Tracked faces: (face, embedding, per-frame velocity (vx, vy))
                let mut tracked: Vec<(DetectedFace, Vec<f32>, (f32, f32))> = Vec::new();

                while let Some(raw_frame) = reader.read_frame()? {
                    if stop_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let t0 = Instant::now();
                    let frame = downscale_for_preview(raw_frame, 800);

                    if let Some(eng) = engine.as_mut() {
                        if frame_idx.is_multiple_of(4) {
                            // Full detection + ArcFace embedding every 4th frame
                            let dets = eng.detect_and_embed(&frame, 0.40)?;
                            tracked = update_tracked_with_embeddings(dets, &tracked, 1.0);
                        } else if frame_idx.is_multiple_of(2) {
                            // Fast box-only detection every 2nd frame, inheriting nearest embedding
                            let boxes = eng.detect(&frame, 0.40)?;
                            tracked = update_tracked_boxes_only(boxes, &tracked, 2.0);
                        } else {
                            // Odd frames: extrapolate motion using smoothed velocity
                            for (face, _, (vx, vy)) in &mut tracked {
                                *face = shift_detected_face(face, *vx, *vy);
                            }
                        }
                    }

                    let out_faces: Vec<(DetectedFace, Vec<f32>)> = tracked
                        .iter()
                        .map(|(f, e, _)| (f.clone(), e.clone()))
                        .collect();

                    let ts = (start_sec + (frame_idx as f64 / preview_fps)).min(info.duration_sec);
                    frame_idx += 1;

                    if tx.send(PlayEvent::Frame(ts, frame, out_faces)).is_err() {
                        break;
                    }
                    ctx_clone.request_repaint();

                    let elapsed = t0.elapsed();
                    if elapsed < frame_interval {
                        thread::sleep(frame_interval - elapsed);
                    }
                }
                Ok(())
            })();

            match run {
                Ok(()) => {
                    let _ = tx.send(PlayEvent::Finished);
                }
                Err(e) => {
                    let _ = tx.send(PlayEvent::Error(format!("{e:#}")));
                }
            }
            ctx_clone.request_repaint();
        });
    }

    fn stop_playback(&mut self) {
        self.play_stop_flag.store(true, Ordering::Relaxed);
        self.is_playing = false;
        self.play_rx = None;
    }

    fn poll_playback(&mut self) {
        let Some(rx) = self.play_rx.as_ref() else {
            return;
        };

        let mut finished = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                PlayEvent::Frame(ts, frame, faces) => {
                    self.preview_time_sec = ts;
                    self.raw_preview_frame = Some(frame);
                    self.preview_faces = faces;
                    self.preview_dirty = true;
                }
                PlayEvent::Error(err) => {
                    self.error_text = Some(err);
                    finished = true;
                }
                PlayEvent::Finished => {
                    finished = true;
                }
            }
        }

        if finished {
            self.stop_playback();
        }
    }

    fn rebuild_preview_texture(&mut self, ctx: &egui::Context) {
        let Some(raw) = &self.raw_preview_frame else {
            return;
        };

        let mut rendered = raw.clone();
        let targets: Vec<(Vec<f32>, Option<BlurStyle>, Option<TargetRegion>)> = self
            .people
            .iter()
            .filter(|p| p.cluster.blur_enabled)
            .map(|p| {
                (
                    p.cluster.centroid.clone(),
                    p.cluster.style_override,
                    p.cluster.region_override,
                )
            })
            .collect();

        let mut blur_boxes: Vec<(BBox, BlurStyle)> = Vec::new();
        let mut unblurred_boxes = Vec::new();

        for (face, emb) in &self.preview_faces {
            if let Some((style, region)) = classify_face_effect(
                emb,
                &targets,
                self.blur_settings.similarity_threshold,
                self.invert_blur_mode,
                self.blur_settings.style,
                self.blur_settings.target_region,
            ) {
                blur_boxes.push((face.target_bbox(region), style));
            } else if self.show_unblurred_boxes {
                unblurred_boxes.push(face.bbox);
            }
        }

        for (bbox, style) in blur_boxes {
            let mut per_face = self.blur_settings.clone();
            per_face.style = style;
            apply_blur_to_frame(&mut rendered, &[bbox], &per_face);
        }

        // Draw subtle green outline for detected but unblurred faces in preview
        for b in unblurred_boxes {
            draw_rect_outline(&mut rendered, &b, [80, 220, 130]);
        }

        self.preview_texture = Some(rgb_to_texture(ctx, "video_preview", &rendered));
        self.preview_dirty = false;
    }

    fn merge_selected_people(&mut self, ctx: &egui::Context) {
        let merge_ids: Vec<usize> = self
            .people
            .iter()
            .filter(|p| p.merge_selected)
            .map(|p| p.cluster.id)
            .collect();
        if merge_ids.len() < 2 {
            return;
        }
        let clusters: Vec<PersonCluster> =
            self.people.drain(..).map(|p| p.cluster).collect();
        let merged = merge_people(clusters, &merge_ids);
        self.people = merged
            .into_iter()
            .map(|c| {
                let tex = rgb_to_texture(ctx, &format!("person_{}", c.id), &c.thumbnail);
                PersonCard {
                    cluster: c,
                    texture: tex,
                    merge_selected: false,
                }
            })
            .collect();
        self.recompute_merge_suggestions();
        self.preview_dirty = true;
    }

    fn recompute_merge_suggestions(&mut self) {
        let clusters: Vec<PersonCluster> =
            self.people.iter().map(|p| p.cluster.clone()).collect();
        let min_sim = (self.blur_settings.similarity_threshold - 0.14).max(0.24);
        self.merge_suggestions = suggest_merges(&clusters, min_sim);
    }

    fn apply_single_suggestion(&mut self, ctx: &egui::Context, idx: usize) {
        if idx >= self.merge_suggestions.len() {
            return;
        }
        let s = self.merge_suggestions.remove(idx);
        let mut ids = Vec::with_capacity(1 + s.candidate_ids.len());
        ids.push(s.target_id);
        ids.extend_from_slice(&s.candidate_ids);

        let clusters: Vec<PersonCluster> =
            self.people.drain(..).map(|p| p.cluster).collect();
        let merged = merge_people(clusters, &ids);
        self.people = merged
            .into_iter()
            .map(|c| {
                let tex = rgb_to_texture(ctx, &format!("person_{}", c.id), &c.thumbnail);
                PersonCard {
                    cluster: c,
                    texture: tex,
                    merge_selected: false,
                }
            })
            .collect();
        self.recompute_merge_suggestions();
        self.preview_dirty = true;
    }

    fn apply_all_suggestions(&mut self, ctx: &egui::Context) {
        if self.merge_suggestions.is_empty() {
            return;
        }
        let suggestions = std::mem::take(&mut self.merge_suggestions);
        let clusters: Vec<PersonCluster> =
            self.people.drain(..).map(|p| p.cluster).collect();
        let merged = apply_merge_suggestions(clusters, &suggestions);
        self.people = merged
            .into_iter()
            .map(|c| {
                let tex = rgb_to_texture(ctx, &format!("person_{}", c.id), &c.thumbnail);
                PersonCard {
                    cluster: c,
                    texture: tex,
                    merge_selected: false,
                }
            })
            .collect();
        self.recompute_merge_suggestions();
        self.preview_dirty = true;
    }

    fn can_export(&self) -> bool {
        let any_selected = self.people.iter().any(|p| p.cluster.blur_enabled);
        self.busy == BusyState::Idle
            && self.video_info.is_some()
            && self.model_paths.is_some()
            && (any_selected || self.invert_blur_mode)
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.busy != BusyState::Idle {
            return;
        }
        let typing = ctx.text_edit_focused();
        let (save_as, save, open_proj, export, toggle_play) = ctx.input(|i| {
            let cmd = i.modifiers.command;
            let shift = i.modifiers.shift;
            let save_as = cmd && shift && i.key_pressed(egui::Key::S);
            let save = cmd && !shift && i.key_pressed(egui::Key::S);
            let open_proj = cmd && i.key_pressed(egui::Key::O);
            let export = cmd && i.key_pressed(egui::Key::E);
            let toggle_play = !typing && i.key_pressed(egui::Key::Space);
            (save_as, save, open_proj, export, toggle_play)
        });

        if save_as && self.video_info.is_some() {
            self.save_project_as_dialog();
        } else if save && self.video_info.is_some() {
            self.save_project_clicked();
        } else if open_proj && self.ffmpeg_ok {
            self.open_project_dialog(ctx);
        } else if export && self.can_export() {
            self.start_export(ctx);
        } else if toggle_play && self.video_info.is_some() {
            if self.is_playing {
                self.stop_playback();
            } else {
                self.start_playback(ctx);
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        if self.busy != BusyState::Idle {
            return;
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        let Some(path) = dropped.into_iter().next() else {
            return;
        };
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if ext == "faceblur" {
            self.open_project_from_path(ctx, &path);
        } else if matches!(
            ext.as_str(),
            "mp4" | "mkv" | "mov" | "avi" | "webm" | "m4v"
        ) {
            self.load_video_from_path(ctx, &path);
        }
    }
}

fn classify_face_effect(
    emb: &[f32],
    targets: &[(Vec<f32>, Option<BlurStyle>, Option<TargetRegion>)],
    threshold: f32,
    invert_mode: bool,
    global_style: BlurStyle,
    global_region: TargetRegion,
) -> Option<(BlurStyle, TargetRegion)> {
    let mut best_sim = threshold;
    let mut best_match: Option<(Option<BlurStyle>, Option<TargetRegion>)> = None;

    for (target_emb, style_ov, region_ov) in targets {
        let sim = cosine_similarity(emb, target_emb);
        if sim >= best_sim {
            best_sim = sim;
            best_match = Some((*style_ov, *region_ov));
        }
    }

    if invert_mode {
        if best_match.is_some() {
            None
        } else {
            Some((global_style, global_region))
        }
    } else {
        best_match.map(|(s_ov, r_ov)| (s_ov.unwrap_or(global_style), r_ov.unwrap_or(global_region)))
    }
}

impl eframe::App for FaceBlurApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker(&ctx);
        self.poll_playback();
        self.handle_dropped_files(&ctx);
        self.handle_shortcuts(&ctx);

        if self.preview_dirty {
            self.rebuild_preview_texture(&ctx);
        }

        let is_idle = self.busy == BusyState::Idle;
        let can_export = self.can_export();

        // Top Menu Bar + Top-Right Export Button
        egui::Panel::top("top_bar")
            .resizable(false)
            .show(ui, |ui| {
                ui.add_space(3.0);
                egui::MenuBar::new().ui(ui, |ui| {
                    ui.label(
                        RichText::new(self.i18n.t("app.title"))
                            .strong()
                            .size(16.0)
                            .color(Color32::from_rgb(235, 240, 250)),
                    );
                    ui.separator();

                    // File Menu
                    let lbl_file = self.i18n.t("menu.file").to_string();
                    ui.menu_button(lbl_file, |ui| {
                        if ui
                            .add_enabled(
                                is_idle && self.ffmpeg_ok,
                                egui::Button::new(self.i18n.t("step1.open_video")),
                            )
                            .clicked()
                        {
                            ui.close();
                            self.pick_video(&ctx);
                        }
                        ui.separator();
                        if ui
                            .add_enabled(
                                is_idle && self.ffmpeg_ok,
                                egui::Button::new(format!("{}  (Ctrl+O)", self.i18n.t("project.open"))),
                            )
                            .clicked()
                        {
                            ui.close();
                            self.open_project_dialog(&ctx);
                        }
                        if ui
                            .add_enabled(
                                is_idle && self.video_info.is_some(),
                                egui::Button::new(format!("{}  (Ctrl+S)", self.i18n.t("project.save"))),
                            )
                            .clicked()
                        {
                            ui.close();
                            self.save_project_clicked();
                        }
                        if ui
                            .add_enabled(
                                is_idle && self.video_info.is_some(),
                                egui::Button::new(format!(
                                    "{}  (Ctrl+Shift+S)",
                                    self.i18n.t("project.save_as")
                                )),
                            )
                            .clicked()
                        {
                            ui.close();
                            self.save_project_as_dialog();
                        }
                        ui.separator();
                        if ui
                            .add_enabled(
                                can_export,
                                egui::Button::new(format!(
                                    "{}  (Ctrl+E)",
                                    self.i18n.t("btn.export_video")
                                )),
                            )
                            .clicked()
                        {
                            ui.close();
                            self.start_export(&ctx);
                        }
                        ui.separator();
                        if ui.button(self.i18n.t("menu.exit")).clicked() {
                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    });

                    // Tools Menu (Model & FFmpeg)
                    let lbl_tools = self.i18n.t("menu.tools").to_string();
                    ui.menu_button(lbl_tools, |ui| {
                        ui.add_enabled_ui(is_idle, |ui| {
                            for pack in [ModelPack::BuffaloL, ModelPack::BuffaloSc] {
                                if ui
                                    .radio_value(
                                        &mut self.selected_pack,
                                        pack,
                                        self.i18n.t(pack.label_key()),
                                    )
                                    .changed()
                                {
                                    self.model_paths = model_manager::get_model_paths(pack);
                                }
                            }
                        });
                        if self.model_paths.is_none() {
                            ui.separator();
                            if ui
                                .add_enabled(
                                    is_idle,
                                    egui::Button::new(self.i18n.t("model.download")),
                                )
                                .clicked()
                            {
                                ui.close();
                                self.start_model_download(&ctx);
                            }
                        }
                        if !self.ffmpeg_ok {
                            ui.separator();
                            if ui
                                .add_enabled(
                                    is_idle,
                                    egui::Button::new(self.i18n.t("ffmpeg.download")),
                                )
                                .clicked()
                            {
                                ui.close();
                                self.start_ffmpeg_download(&ctx);
                            }
                        }
                    });

                    // Language Menu
                    let lbl_lang = self.i18n.t("menu.language").to_string();
                    ui.menu_button(lbl_lang, |ui| {
                        for lang in [Language::English, Language::Indonesian] {
                            let label = match lang {
                                Language::English => "English (EN)",
                                Language::Indonesian => "Indonesia (ID)",
                            };
                            if ui.radio_value(&mut self.lang, lang, label).changed() {
                                self.i18n = I18n::load(lang);
                                ui.close();
                            }
                        }
                    });

                    ui.separator();

                    // Compact status / action indicators
                    if self.model_paths.is_some() {
                        ui.label(
                            RichText::new(self.i18n.t("model.ready"))
                                .small()
                                .color(Color32::from_rgb(90, 220, 140)),
                        );
                    } else if ui
                        .add_enabled(is_idle, egui::Button::new(self.i18n.t("model.download")))
                        .clicked()
                    {
                        self.start_model_download(&ctx);
                    }

                    if self.ffmpeg_ok {
                        ui.label(
                            RichText::new(self.i18n.t("ffmpeg.ok"))
                                .small()
                                .color(Color32::from_rgb(90, 220, 140)),
                        );
                    } else if ui
                        .add_enabled(is_idle, egui::Button::new(self.i18n.t("ffmpeg.download")))
                        .clicked()
                    {
                        self.start_ffmpeg_download(&ctx);
                    }

                    // Top-Right Export Button
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .add_enabled(
                                can_export,
                                egui::Button::new(
                                    RichText::new(self.i18n.t("btn.export_video")).strong(),
                                )
                                .fill(Color32::from_rgb(200, 60, 65))
                                .min_size(Vec2::new(130.0, 26.0)),
                            )
                            .clicked()
                        {
                            self.start_export(&ctx);
                        }
                    });
                });
                ui.add_space(3.0);
            });

        // Bottom Status & Progress Bar
        egui::Panel::bottom("status_bar")
            .exact_size(42.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if self.busy != BusyState::Idle {
                        ui.add(
                            egui::ProgressBar::new(self.progress)
                                .desired_width(220.0)
                                .show_percentage(),
                        );
                        if ui.button(self.i18n.t("btn.cancel")).clicked() {
                            self.cancel_flag.store(true, Ordering::Relaxed);
                        }
                    }

                    if let Some(err) = &self.error_text {
                        ui.label(RichText::new(err).color(Color32::from_rgb(255, 110, 110)));
                    } else {
                        ui.label(&self.status_text);
                    }
                });
            });

        // Left Panel: Video Input, Scan, and Face List
        egui::Panel::left("left_panel")
            .default_size(340.0)
            .min_size(290.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                let is_idle = self.busy == BusyState::Idle;

                // Step 1: Video Input
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(self.i18n.t("step1.title")).strong());
                    ui.add_space(4.0);

                    if ui
                        .add_enabled(
                            is_idle && self.ffmpeg_ok,
                            egui::Button::new(self.i18n.t("step1.open_video"))
                                .min_size(Vec2::new(160.0, 30.0)),
                        )
                        .clicked()
                    {
                        self.pick_video(&ctx);
                    }

                    if let Some(info) = &self.video_info {
                        ui.add_space(4.0);
                        let name = info
                            .path
                            .file_name()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_default();
                        ui.label(RichText::new(name).strong());
                        ui.label(
                            RichText::new(format!(
                                "{}x{}  •  {:.1} fps  •  {}",
                                info.width,
                                info.height,
                                info.fps,
                                format_time(info.duration_sec)
                            ))
                            .small()
                            .color(Color32::GRAY),
                        );
                    }
                });

                ui.add_space(8.0);

                // Step 2: Face Scan
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(RichText::new(self.i18n.t("step2.title")).strong());
                    ui.add_space(4.0);

                    ui.horizontal(|ui| {
                        ui.label(self.i18n.t("step2.sampling"));
                        ui.add_enabled(
                            is_idle,
                            egui::Slider::new(&mut self.sample_fps, 0.5..=5.0)
                                .step_by(0.5)
                                .suffix(" fps"),
                        );
                    });

                    let can_scan = is_idle && self.video_info.is_some() && self.model_paths.is_some();
                    if ui
                        .add_enabled(
                            can_scan,
                            egui::Button::new(self.i18n.t("step2.scan_now"))
                                .fill(Color32::from_rgb(46, 102, 210))
                                .min_size(Vec2::new(ui.available_width(), 32.0)),
                        )
                        .clicked()
                    {
                        self.start_scan(&ctx);
                    }
                });

                ui.add_space(8.0);

                // Step 3: Detected People List
                let merge_count = self.people.iter().filter(|p| p.merge_selected).count();
                let mut do_merge = false;

                ui.horizontal(|ui| {
                    let count_str = self.people.len().to_string();
                    ui.label(
                        RichText::new(self.i18n.fmt("step3.title", &[("count", &count_str)]))
                            .strong(),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.people.is_empty() {
                            if merge_count >= 2 {
                                let mc = merge_count.to_string();
                                if ui
                                    .small_button(self.i18n.fmt("step3.merge", &[("count", &mc)]))
                                    .clicked()
                                {
                                    do_merge = true;
                                }
                            }
                            if ui.small_button(self.i18n.t("step3.clear_all")).clicked() {
                                for p in &mut self.people {
                                    p.cluster.blur_enabled = false;
                                }
                                self.preview_dirty = true;
                            }
                            if ui.small_button(self.i18n.t("step3.select_all")).clicked() {
                                for p in &mut self.people {
                                    p.cluster.blur_enabled = true;
                                }
                                self.preview_dirty = true;
                            }
                        }
                    });
                });

                ui.add_space(4.0);

                // Merge Suggestions Banner (1-click merge for similar clusters)
                if !self.merge_suggestions.is_empty() {
                    let mut accept_idx: Option<usize> = None;
                    let mut dismiss_idx: Option<usize> = None;
                    let mut accept_all = false;

                    egui::Frame::new()
                        .fill(Color32::from_rgb(30, 38, 54))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(70, 120, 210)))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(8.0)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let sc = self.merge_suggestions.len().to_string();
                                ui.label(
                                    RichText::new(
                                        self.i18n.fmt("suggest.title", &[("count", &sc)]),
                                    )
                                    .strong()
                                    .color(Color32::from_rgb(140, 190, 255)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button(self.i18n.t("suggest.merge_all"))
                                            .clicked()
                                        {
                                            accept_all = true;
                                        }
                                    },
                                );
                            });

                            ui.add_space(4.0);

                            egui::ScrollArea::vertical()
                                .id_salt("merge_suggest_scroll")
                                .max_height(130.0)
                                .show(ui, |ui| {
                                    for (idx, s) in self.merge_suggestions.iter().enumerate() {
                                        let Some(target_card) =
                                            self.people.iter().find(|p| p.cluster.id == s.target_id)
                                        else {
                                            continue;
                                        };
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                egui::Image::new(&target_card.texture)
                                                    .fit_to_exact_size(Vec2::new(28.0, 28.0))
                                                    .corner_radius(CornerRadius::same(4)),
                                            );
                                            ui.label("<-");
                                            for &cid in s.candidate_ids.iter().take(3) {
                                                if let Some(ccard) =
                                                    self.people.iter().find(|p| p.cluster.id == cid)
                                                {
                                                    ui.add(
                                                        egui::Image::new(&ccard.texture)
                                                            .fit_to_exact_size(Vec2::new(
                                                                28.0, 28.0,
                                                            ))
                                                            .corner_radius(CornerRadius::same(4)),
                                                    );
                                                }
                                            }
                                            if s.candidate_ids.len() > 3 {
                                                ui.label(
                                                    RichText::new(format!(
                                                        "+{}",
                                                        s.candidate_ids.len() - 3
                                                    ))
                                                    .small(),
                                                );
                                            }
                                            let pct = (s.avg_similarity * 100.0).round() as u32;
                                            let pct_str = pct.to_string();
                                            ui.label(
                                                RichText::new(self.i18n.fmt(
                                                    "suggest.similarity",
                                                    &[("pct", &pct_str)],
                                                ))
                                                .small()
                                                .color(Color32::LIGHT_GRAY),
                                            );

                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    if ui
                                                        .small_button(self.i18n.t("suggest.dismiss"))
                                                        .clicked()
                                                    {
                                                        dismiss_idx = Some(idx);
                                                    }
                                                    if ui
                                                        .small_button(
                                                            self.i18n.t("suggest.merge_one"),
                                                        )
                                                        .clicked()
                                                    {
                                                        accept_idx = Some(idx);
                                                    }
                                                },
                                            );
                                        });
                                        ui.add_space(2.0);
                                    }
                                });
                        });

                    ui.add_space(6.0);

                    if accept_all {
                        self.apply_all_suggestions(&ctx);
                    } else if let Some(idx) = accept_idx {
                        self.apply_single_suggestion(&ctx, idx);
                    } else if let Some(idx) = dismiss_idx
                        && idx < self.merge_suggestions.len()
                    {
                        self.merge_suggestions.remove(idx);
                    }
                }

                let mut jump_to_ts: Option<f64> = None;
                let mut selection_changed = false;
                let invert_mode = self.invert_blur_mode;
                let has_custom_sticker = self.blur_settings.custom_sticker.is_some();

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if self.people.is_empty() {
                            ui.add_space(20.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new(self.i18n.t("step3.empty"))
                                        .color(Color32::GRAY),
                                );
                            });
                            return;
                        }

                        for card in &mut self.people {
                            let active = card.cluster.blur_enabled;
                            let stroke = if active {
                                if invert_mode {
                                    Stroke::new(1.5, Color32::from_rgb(80, 210, 130))
                                } else {
                                    Stroke::new(1.5, Color32::from_rgb(235, 85, 85))
                                }
                            } else {
                                Stroke::new(1.0, Color32::from_rgb(50, 56, 70))
                            };
                            let fill = if active {
                                if invert_mode {
                                    Color32::from_rgb(26, 46, 34)
                                } else {
                                    Color32::from_rgb(48, 28, 32)
                                }
                            } else {
                                Color32::from_rgb(28, 32, 42)
                            };

                            egui::Frame::new()
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(8.0)
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Image::new(&card.texture)
                                                .fit_to_exact_size(Vec2::new(60.0, 60.0))
                                                .corner_radius(CornerRadius::same(6)),
                                        );

                                        ui.vertical(|ui| {
                                            ui.horizontal(|ui| {
                                                ui.add(
                                                    egui::TextEdit::singleline(&mut card.cluster.name)
                                                        .desired_width(135.0),
                                                );
                                                ui.checkbox(
                                                    &mut card.merge_selected,
                                                    self.i18n.t("step3.merge_check"),
                                                );
                                            });
                                            let cnt = card.cluster.appearance_count.to_string();
                                            let sc = format!("{:.2}", card.cluster.best_score);
                                            ui.label(
                                                RichText::new(self.i18n.fmt(
                                                    "step3.person_stats",
                                                    &[("count", &cnt), ("score", &sc)],
                                                ))
                                                .small()
                                                .color(Color32::LIGHT_GRAY),
                                            );
                                            ui.horizontal(|ui| {
                                                let blur_chk_label = if invert_mode {
                                                    self.i18n.t("step3.keep_clear_this")
                                                } else {
                                                    self.i18n.t("step3.blur_this")
                                                };
                                                if ui
                                                    .checkbox(
                                                        &mut card.cluster.blur_enabled,
                                                        RichText::new(blur_chk_label).strong(),
                                                    )
                                                    .changed()
                                                {
                                                    selection_changed = true;
                                                }

                                                if let Some(&first_ts) =
                                                    card.cluster.sample_timestamps.first()
                                                    && ui
                                                        .small_button(self.i18n.t("step3.view"))
                                                        .clicked()
                                                {
                                                    jump_to_ts = Some(first_ts);
                                                }
                                            });

                                            if !invert_mode && card.cluster.blur_enabled {
                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(
                                                            self.i18n.t("person.style_label"),
                                                        )
                                                        .small(),
                                                    );
                                                    let cur_text = match card.cluster.style_override {
                                                        None => self.i18n.t("person.style_global"),
                                                        Some(BlurStyle::Gaussian) => {
                                                            self.i18n.t("blur.style.gaussian")
                                                        }
                                                        Some(BlurStyle::Pixelate) => {
                                                            self.i18n.t("blur.style.pixelate")
                                                        }
                                                        Some(BlurStyle::Emoji(k)) => {
                                                            self.i18n.emoji_label(k)
                                                        }
                                                        Some(BlurStyle::CustomImage) => {
                                                            self.i18n.t("person.style_custom_img")
                                                        }
                                                    };
                                                    egui::ComboBox::from_id_salt(format!(
                                                        "p_style_{}",
                                                        card.cluster.id
                                                    ))
                                                    .width(130.0)
                                                    .selected_text(cur_text)
                                                    .show_ui(ui, |ui| {
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.style_override,
                                                                None,
                                                                self.i18n.t("person.style_global"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.style_override,
                                                                Some(BlurStyle::Gaussian),
                                                                self.i18n.t("blur.style.gaussian"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.style_override,
                                                                Some(BlurStyle::Pixelate),
                                                                self.i18n.t("blur.style.pixelate"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        for k in EmojiKind::ALL {
                                                            if ui
                                                                .selectable_value(
                                                                    &mut card.cluster.style_override,
                                                                    Some(BlurStyle::Emoji(k)),
                                                                    self.i18n.emoji_label(k),
                                                                )
                                                                .changed()
                                                            {
                                                                selection_changed = true;
                                                            }
                                                        }
                                                        if has_custom_sticker
                                                            && ui
                                                                .selectable_value(
                                                                    &mut card.cluster.style_override,
                                                                    Some(BlurStyle::CustomImage),
                                                                    self.i18n.t("person.style_custom_img"),
                                                                )
                                                                .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                    });
                                                });

                                                ui.horizontal(|ui| {
                                                    ui.label(
                                                        RichText::new(
                                                            self.i18n.t("person.region_label"),
                                                        )
                                                        .small(),
                                                    );
                                                    let reg_text = match card.cluster.region_override {
                                                        None => self.i18n.t("person.region_global"),
                                                        Some(TargetRegion::FullFace) => {
                                                            self.i18n.t("blur.region.full_face")
                                                        }
                                                        Some(TargetRegion::MouthOnly) => {
                                                            self.i18n.t("blur.region.mouth_only")
                                                        }
                                                        Some(TargetRegion::EyesOnly) => {
                                                            self.i18n.t("blur.region.eyes_only")
                                                        }
                                                    };
                                                    egui::ComboBox::from_id_salt(format!(
                                                        "p_region_{}",
                                                        card.cluster.id
                                                    ))
                                                    .width(130.0)
                                                    .selected_text(reg_text)
                                                    .show_ui(ui, |ui| {
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.region_override,
                                                                None,
                                                                self.i18n.t("person.region_global"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.region_override,
                                                                Some(TargetRegion::FullFace),
                                                                self.i18n.t("blur.region.full_face"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.region_override,
                                                                Some(TargetRegion::MouthOnly),
                                                                self.i18n.t("blur.region.mouth_only"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                        if ui
                                                            .selectable_value(
                                                                &mut card.cluster.region_override,
                                                                Some(TargetRegion::EyesOnly),
                                                                self.i18n.t("blur.region.eyes_only"),
                                                            )
                                                            .changed()
                                                        {
                                                            selection_changed = true;
                                                        }
                                                    });
                                                });
                                            }
                                        });
                                    });
                                });
                            ui.add_space(6.0);
                        }
                    });

                if do_merge {
                    self.merge_selected_people(&ctx);
                }

                if selection_changed {
                    self.preview_dirty = true;
                }
                if let Some(ts) = jump_to_ts {
                    self.preview_time_sec = ts;
                    self.request_preview_frame(&ctx, ts);
                }
            });

        // Main Center Panel: Live Preview + Blur Settings + Export
        egui::CentralPanel::default().show(ui, |ui| {
            let is_idle = self.busy == BusyState::Idle;

            // Blur Settings & Export Card
            egui::Frame::new()
                .fill(Color32::from_rgb(26, 30, 39))
                .stroke(Stroke::new(1.0, Color32::from_rgb(44, 50, 64)))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(12.0)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);

                    // Row 1: Style + Shape + Target
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(self.i18n.t("blur.style_label")).strong());
                        if ui
                            .selectable_value(
                                &mut self.blur_settings.style,
                                BlurStyle::Gaussian,
                                self.i18n.t("blur.style.gaussian"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.blur_settings.style,
                                BlurStyle::Pixelate,
                                self.i18n.t("blur.style.pixelate"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                        let is_emoji_mode = matches!(
                            self.blur_settings.style,
                            BlurStyle::Emoji(_) | BlurStyle::CustomImage
                        );
                        if ui
                            .selectable_label(is_emoji_mode, self.i18n.t("blur.style.emoticon"))
                            .clicked()
                        {
                            if self.blur_settings.custom_sticker.is_some()
                                && matches!(self.blur_settings.style, BlurStyle::CustomImage)
                            {
                                // keep CustomImage
                            } else {
                                self.blur_settings.style = BlurStyle::Emoji(self.selected_emoji);
                            }
                            self.preview_dirty = true;
                        }

                        if !is_emoji_mode {
                            ui.separator();
                            ui.label(RichText::new(self.i18n.t("blur.shape_label")).strong());
                            if ui
                                .selectable_value(
                                    &mut self.blur_settings.mask_shape,
                                    MaskShape::FeatheredOval,
                                    self.i18n.t("blur.shape.oval"),
                                )
                                .changed()
                            {
                                self.preview_dirty = true;
                            }
                            if ui
                                .selectable_value(
                                    &mut self.blur_settings.mask_shape,
                                    MaskShape::Box,
                                    self.i18n.t("blur.shape.box"),
                                )
                                .changed()
                            {
                                self.preview_dirty = true;
                            }
                        }

                        ui.separator();
                        ui.label(RichText::new(self.i18n.t("blur.region_label")).strong());
                        if ui
                            .selectable_value(
                                &mut self.blur_settings.target_region,
                                TargetRegion::FullFace,
                                self.i18n.t("blur.region.full_face"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.blur_settings.target_region,
                                TargetRegion::MouthOnly,
                                self.i18n.t("blur.region.mouth_only"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.blur_settings.target_region,
                                TargetRegion::EyesOnly,
                                self.i18n.t("blur.region.eyes_only"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                    });

                    // Optional Emoticon row
                    if matches!(
                        self.blur_settings.style,
                        BlurStyle::Emoji(_) | BlurStyle::CustomImage
                    ) {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(self.i18n.t("emoticon.choose")).strong());
                            for kind in EmojiKind::ALL {
                                let selected = self.blur_settings.style == BlurStyle::Emoji(kind);
                                if ui
                                    .selectable_label(selected, self.i18n.emoji_label(kind))
                                    .clicked()
                                {
                                    self.selected_emoji = kind;
                                    self.blur_settings.style = BlurStyle::Emoji(kind);
                                    self.preview_dirty = true;
                                }
                            }

                            ui.separator();
                            let is_custom =
                                matches!(self.blur_settings.style, BlurStyle::CustomImage);
                            let custom_text = if is_custom {
                                if let Some(name) = &self.custom_sticker_name {
                                    self.i18n.fmt("emoticon.custom_loaded", &[("name", name)])
                                } else {
                                    self.i18n.t("emoticon.custom_btn").to_string()
                                }
                            } else {
                                self.i18n.t("emoticon.custom_btn").to_string()
                            };
                            if ui.selectable_label(is_custom, custom_text).clicked() {
                                self.pick_custom_sticker();
                            }
                        });
                    }

                    // Row 2: Sliders + Preview Toggles
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().slider_width = 88.0;

                        if !matches!(
                            self.blur_settings.style,
                            BlurStyle::Emoji(_) | BlurStyle::CustomImage
                        ) {
                            ui.label(self.i18n.t("slider.strength"));
                            if ui
                                .add(egui::Slider::new(&mut self.blur_settings.strength, 6.0..=55.0))
                                .changed()
                            {
                                self.preview_dirty = true;
                            }
                        }

                        ui.label(self.i18n.t("slider.padding"));
                        if ui
                            .add(egui::Slider::new(&mut self.blur_settings.padding, 0.0..=0.45))
                            .changed()
                        {
                            self.preview_dirty = true;
                        }

                        ui.label(self.i18n.t("slider.threshold"));
                        if ui
                            .add(egui::Slider::new(
                                &mut self.blur_settings.similarity_threshold,
                                0.25..=0.70,
                            ))
                            .changed()
                        {
                            self.preview_dirty = true;
                        }

                        ui.separator();
                        if ui
                            .checkbox(
                                &mut self.show_unblurred_boxes,
                                self.i18n.t("blur.show_others"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                        if ui
                            .checkbox(
                                &mut self.invert_blur_mode,
                                self.i18n.t("blur.invert_mode"),
                            )
                            .changed()
                        {
                            self.preview_dirty = true;
                        }
                    });

                    // Row 3: Export Options & Action
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(self.i18n.t("export.quality_label")).strong());
                        egui::ComboBox::from_id_salt("export_quality_combo")
                            .width(88.0)
                            .selected_text(match self.export_options.quality {
                                ExportQuality::Fast => self.i18n.t("export.quality.fast"),
                                ExportQuality::Balanced => self.i18n.t("export.quality.balanced"),
                                ExportQuality::High => self.i18n.t("export.quality.high"),
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.export_options.quality,
                                    ExportQuality::Fast,
                                    self.i18n.t("export.quality.fast"),
                                );
                                ui.selectable_value(
                                    &mut self.export_options.quality,
                                    ExportQuality::Balanced,
                                    self.i18n.t("export.quality.balanced"),
                                );
                                ui.selectable_value(
                                    &mut self.export_options.quality,
                                    ExportQuality::High,
                                    self.i18n.t("export.quality.high"),
                                );
                            });

                        ui.label(RichText::new(self.i18n.t("export.res_label")).strong());
                        egui::ComboBox::from_id_salt("export_res_combo")
                            .width(82.0)
                            .selected_text(match self.export_options.resolution {
                                ExportResolution::Original => self.i18n.t("export.res.original"),
                                ExportResolution::P1080 => "1080p",
                                ExportResolution::P720 => "720p",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.export_options.resolution,
                                    ExportResolution::Original,
                                    self.i18n.t("export.res.original"),
                                );
                                ui.selectable_value(
                                    &mut self.export_options.resolution,
                                    ExportResolution::P1080,
                                    "1080p",
                                );
                                ui.selectable_value(
                                    &mut self.export_options.resolution,
                                    ExportResolution::P720,
                                    "720p",
                                );
                            });

                        ui.checkbox(
                            &mut self.export_options.mute_audio,
                            self.i18n.t("export.mute_audio"),
                        );
                    });
                });

            ui.add_space(8.0);

            // Preview Canvas (reserving space below for player controls)
            let player_bar_h = if self.video_info.is_some() { 42.0 } else { 0.0 };
            let canvas_h = (ui.available_height() - player_bar_h).max(160.0);
            let canvas_w = ui.available_width();

            egui::Frame::new()
                .fill(Color32::from_rgb(12, 14, 18))
                .corner_radius(CornerRadius::same(10))
                .show(ui, |ui| {
                    ui.allocate_ui_with_layout(
                        Vec2::new(canvas_w, canvas_h),
                        egui::Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            if let Some(tex) = &self.preview_texture {
                                let tex_size = tex.resolution_vec2();
                                let scale = (canvas_w / tex_size.x)
                                    .min(canvas_h / tex_size.y)
                                    .min(1.0);
                                ui.image((tex.id(), tex_size * scale));
                            } else {
                                ui.label(
                                    RichText::new(self.i18n.t("preview.drop_hint"))
                                        .size(16.0)
                                        .color(Color32::GRAY),
                                );
                            }
                        },
                    );
                });

            // Bottom Player Controls Bar (below video preview)
            if let Some(info) = &self.video_info {
                let duration = info.duration_sec.max(0.1);
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let play_label = if self.is_playing {
                        self.i18n.t("preview.pause")
                    } else {
                        self.i18n.t("preview.play")
                    };
                    if ui
                        .add_enabled(
                            is_idle,
                            egui::Button::new(RichText::new(play_label).strong())
                                .fill(if self.is_playing {
                                    Color32::from_rgb(185, 115, 35)
                                } else {
                                    Color32::from_rgb(46, 130, 82)
                                })
                                .min_size(Vec2::new(118.0, 28.0)),
                        )
                        .clicked()
                    {
                        if self.is_playing {
                            self.stop_playback();
                        } else {
                            self.start_playback(&ctx);
                        }
                    }

                    ui.label(format!(
                        "{} / {}",
                        format_time(self.preview_time_sec),
                        format_time(duration)
                    ));

                    let slider_w = ui.available_width().max(120.0);
                    ui.spacing_mut().slider_width = slider_w;
                    let slider = ui.add_enabled(
                        is_idle,
                        egui::Slider::new(&mut self.preview_time_sec, 0.0..=duration)
                            .show_value(false),
                    );
                    if slider.drag_started() && self.is_playing {
                        self.stop_playback();
                    }
                    if slider.drag_stopped()
                        || (slider.changed() && !ctx.input(|i| i.pointer.any_down()))
                    {
                        if self.is_playing {
                            self.stop_playback();
                        }
                        let ts = self.preview_time_sec;
                        self.request_preview_frame(&ctx, ts);
                    }
                });
            }
        });
    }
}

fn rgb_to_texture(ctx: &egui::Context, name: &str, img: &RgbImage) -> TextureHandle {
    let size = [img.width() as usize, img.height() as usize];
    let color_img = ColorImage::from_rgb(size, img.as_raw());
    ctx.load_texture(name, color_img, egui::TextureOptions::LINEAR)
}

fn draw_rect_outline(img: &mut RgbImage, bbox: &BBox, color: [u8; 3]) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let x1 = (bbox.x1 as i32).clamp(0, w - 1);
    let y1 = (bbox.y1 as i32).clamp(0, h - 1);
    let x2 = (bbox.x2 as i32).clamp(0, w - 1);
    let y2 = (bbox.y2 as i32).clamp(0, h - 1);

    for t in 0..2 {
        for x in x1..=x2 {
            if y1 + t < h {
                img.put_pixel(x as u32, (y1 + t) as u32, image::Rgb(color));
            }
            if y2 - t >= 0 {
                img.put_pixel(x as u32, (y2 - t) as u32, image::Rgb(color));
            }
        }
        for y in y1..=y2 {
            if x1 + t < w {
                img.put_pixel((x1 + t) as u32, y as u32, image::Rgb(color));
            }
            if x2 - t >= 0 {
                img.put_pixel((x2 - t) as u32, y as u32, image::Rgb(color));
            }
        }
    }
}

fn format_time(sec: f64) -> String {
    let total = sec.max(0.0).round() as u64;
    let mins = total / 60;
    let secs = total % 60;
    format!("{:02}:{:02}", mins, secs)
}

fn downscale_for_preview(img: RgbImage, max_side: u32) -> RgbImage {
    let w = img.width();
    let h = img.height();
    let longest = w.max(h);
    if longest <= max_side || longest == 0 {
        return img;
    }
    let scale = max_side as f32 / longest as f32;
    let nw = ((w as f32 * scale).round() as u32).max(2);
    let nh = ((h as f32 * scale).round() as u32).max(2);
    image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle)
}

fn shift_detected_face(face: &DetectedFace, dx: f32, dy: f32) -> DetectedFace {
    let mut shifted = face.clone();
    shifted.bbox = face.bbox.translate(dx, dy);
    for lm in &mut shifted.landmarks {
        lm[0] += dx;
        lm[1] += dy;
    }
    shifted
}

fn estimate_box_velocity(
    cur: &BBox,
    prev: &[(BBox, BlurStyle, (f32, f32), u8)],
) -> (f32, f32) {
    let (cx, cy) = cur.center();
    let max_dist = cur.width().max(cur.height()) * 1.6;
    let mut best_dist = max_dist;
    let mut best_vel = (0.0f32, 0.0f32);

    for (old_b, _, (old_vx, old_vy), _) in prev {
        let (ox, oy) = old_b.center();
        let dist = (cx - ox).hypot(cy - oy);
        if dist < best_dist {
            best_dist = dist;
            best_vel = (0.7 * (cx - ox) + 0.3 * old_vx, 0.7 * (cy - oy) + 0.3 * old_vy);
        }
    }
    best_vel
}

fn update_tracked_with_embeddings(
    dets: Vec<(DetectedFace, Vec<f32>)>,
    prev: &[(DetectedFace, Vec<f32>, (f32, f32))],
    dt_frames: f32,
) -> Vec<(DetectedFace, Vec<f32>, (f32, f32))> {
    dets.into_iter()
        .map(|(face, emb)| {
            let (cx, cy) = face.bbox.center();
            let max_dist = face.bbox.width().max(face.bbox.height()) * 1.8;
            let mut best_dist = max_dist;
            let mut vel = (0.0f32, 0.0f32);
            for (pf, _, (pvx, pvy)) in prev {
                let (px, py) = pf.bbox.center();
                let d = (cx - px).hypot(cy - py);
                if d < best_dist {
                    best_dist = d;
                    let inst_vx = (cx - px) / dt_frames.max(1.0);
                    let inst_vy = (cy - py) / dt_frames.max(1.0);
                    vel = (0.7 * inst_vx + 0.3 * pvx, 0.7 * inst_vy + 0.3 * pvy);
                }
            }
            (face, emb, vel)
        })
        .collect()
}

fn update_tracked_boxes_only(
    boxes: Vec<DetectedFace>,
    prev: &[(DetectedFace, Vec<f32>, (f32, f32))],
    dt_frames: f32,
) -> Vec<(DetectedFace, Vec<f32>, (f32, f32))> {
    boxes
        .into_iter()
        .filter_map(|face| {
            let (cx, cy) = face.bbox.center();
            let max_dist = face.bbox.width().max(face.bbox.height()) * 2.0;
            let mut best_dist = max_dist;
            let mut best_match: Option<(&Vec<f32>, (f32, f32))> = None;
            for (pf, pemb, (pvx, pvy)) in prev {
                let (px, py) = pf.bbox.center();
                let d = (cx - px).hypot(cy - py);
                if d < best_dist {
                    best_dist = d;
                    let inst_vx = (cx - px) / dt_frames.max(1.0);
                    let inst_vy = (cy - py) / dt_frames.max(1.0);
                    let vel = (0.7 * inst_vx + 0.3 * pvx, 0.7 * inst_vy + 0.3 * pvy);
                    best_match = Some((pemb, vel));
                }
            }
            best_match.map(|(emb, vel)| (face, emb.clone(), vel))
        })
        .collect()
}
