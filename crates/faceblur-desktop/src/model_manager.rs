use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use directories::ProjectDirs;
use zip::ZipArchive;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPack {
    /// High accuracy (det_10g.onnx + w600k_r50.onnx, ~280MB zip)
    BuffaloL,
    /// Lightweight & fast (det_500m.onnx + w600k_mbf.onnx, ~15MB zip)
    BuffaloSc,
}

impl ModelPack {
    pub fn label_key(&self) -> &'static str {
        match self {
            ModelPack::BuffaloL => "model.pack.buffalo_l",
            ModelPack::BuffaloSc => "model.pack.buffalo_sc",
        }
    }

    pub fn url(&self) -> &'static str {
        match self {
            ModelPack::BuffaloL => {
                "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
            }
            ModelPack::BuffaloSc => {
                "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
            }
        }
    }

    pub fn files(&self) -> (&'static str, &'static str) {
        match self {
            ModelPack::BuffaloL => ("det_10g.onnx", "w600k_r50.onnx"),
            ModelPack::BuffaloSc => ("det_500m.onnx", "w600k_mbf.onnx"),
        }
    }

    pub fn subdir(&self) -> &'static str {
        match self {
            ModelPack::BuffaloL => "buffalo_l",
            ModelPack::BuffaloSc => "buffalo_sc",
        }
    }
}

pub fn models_base_dir() -> PathBuf {
    // Prefer portable ./models folder next to executable if it already exists
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let portable = dir.join("models");
        if portable.exists() {
            return portable;
        }
    }

    if let Some(proj) = ProjectDirs::from("com", "FaceBlur", "FaceBlur") {
        proj.data_local_dir().join("models")
    } else {
        PathBuf::from("models")
    }
}

pub fn get_model_paths(pack: ModelPack) -> Option<(PathBuf, PathBuf)> {
    let base = models_base_dir().join(pack.subdir());
    let (det_name, rec_name) = pack.files();
    let det = base.join(det_name);
    let rec = base.join(rec_name);
    if det.exists() && rec.exists() {
        Some((det, rec))
    } else {
        None
    }
}

pub fn download_and_extract_pack<F>(pack: ModelPack, mut on_progress: F) -> Result<(PathBuf, PathBuf)>
where
    F: FnMut(f32, &str),
{
    let target_dir = models_base_dir().join(pack.subdir());
    fs::create_dir_all(&target_dir)
        .with_context(|| format!("Gagal membuat folder model: {}", target_dir.display()))?;

    let zip_path = target_dir.join("pack.zip");
    on_progress(0.02, "Connecting to InsightFace server...");

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;

    let mut resp = client
        .get(pack.url())
        .send()
        .context("Failed to download InsightFace model")?
        .error_for_status()
        .context("Server returned an error while downloading model")?;

    let total_size = resp.content_length().unwrap_or(0);
    let mut file = File::create(&zip_path)?;
    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if total_size > 0 {
            let frac = (downloaded as f32 / total_size as f32) * 0.85;
            let mb_done = downloaded as f32 / (1024.0 * 1024.0);
            let mb_total = total_size as f32 / (1024.0 * 1024.0);
            on_progress(
                frac,
                &format!("Downloading model: {:.1} / {:.1} MB", mb_done, mb_total),
            );
        } else {
            let mb_done = downloaded as f32 / (1024.0 * 1024.0);
            on_progress(0.4, &format!("Downloading model: {:.1} MB", mb_done));
        }
    }
    drop(file);

    on_progress(0.88, "Extracting ONNX files...");
    let zip_file = File::open(&zip_path)?;
    let mut archive = ZipArchive::new(zip_file)?;

    let (det_name, rec_name) = pack.files();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(entry_name) = entry.enclosed_name().and_then(|p| p.file_name().map(|s| s.to_os_string())) else {
            continue;
        };
        let name_str = entry_name.to_string_lossy();
        if name_str == det_name || name_str == rec_name {
            let out_path = target_dir.join(&*name_str);
            let mut out_file = File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
        }
    }

    let _ = fs::remove_file(&zip_path);

    let det_path = target_dir.join(det_name);
    let rec_path = target_dir.join(rec_name);
    if !det_path.exists() || !rec_path.exists() {
        bail!(
            "Ekstraksi selesai tetapi file {} / {} tidak ditemukan",
            det_name,
            rec_name
        );
    }

    on_progress(1.0, "Model ready!");
    Ok((det_path, rec_path))
}
