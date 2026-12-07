use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use zip::ZipArchive;

use crate::video;

pub fn download_ffmpeg_lgpl<F>(mut on_progress: F) -> Result<()>
where
    F: FnMut(f32, &str),
{
    let bin_dir = video::ffmpeg_bin_dir();
    fs::create_dir_all(&bin_dir)
        .with_context(|| format!("Failed to create FFmpeg directory: {}", bin_dir.display()))?;

    #[cfg(target_os = "windows")]
    {
        let url = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-lgpl.zip";
        let archive_path = bin_dir.join("ffmpeg-lgpl.zip");
        download_file(url, &archive_path, &mut on_progress)?;

        on_progress(0.88, "Extracting ffmpeg.exe & ffprobe.exe...");
        extract_from_zip(&archive_path, &bin_dir, &["ffmpeg.exe", "ffprobe.exe"])?;
        let _ = fs::remove_file(&archive_path);
    }

    #[cfg(target_os = "linux")]
    {
        let url = if cfg!(target_arch = "aarch64") {
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-lgpl.tar.xz"
        } else {
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-lgpl.tar.xz"
        };
        let archive_path = bin_dir.join("ffmpeg-lgpl.tar.xz");
        download_file(url, &archive_path, &mut on_progress)?;

        on_progress(0.88, "Extracting ffmpeg & ffprobe...");
        extract_from_tar_xz(&archive_path, &bin_dir, &["ffmpeg", "ffprobe"])?;
        let _ = fs::remove_file(&archive_path);
    }

    #[cfg(target_os = "macos")]
    {
        let ff_zip = bin_dir.join("ffmpeg.zip");
        download_file("https://evermeet.cx/ffmpeg/getrelease/zip", &ff_zip, &mut |p, msg| {
            on_progress(p * 0.45, msg);
        })?;
        extract_from_zip(&ff_zip, &bin_dir, &["ffmpeg"])?;
        let _ = fs::remove_file(&ff_zip);

        let fp_zip = bin_dir.join("ffprobe.zip");
        download_file(
            "https://evermeet.cx/ffmpeg/getrelease/ffprobe/zip",
            &fp_zip,
            &mut |p, msg| {
                on_progress(0.45 + p * 0.45, msg);
            },
        )?;
        extract_from_zip(&fp_zip, &bin_dir, &["ffprobe"])?;
        let _ = fs::remove_file(&fp_zip);
    }

    if !video::check_ffmpeg_available() {
        bail!("FFmpeg downloaded, but failed to execute.");
    }

    on_progress(1.0, "FFmpeg ready!");
    Ok(())
}

fn download_file<F>(url: &str, dest: &Path, on_progress: &mut F) -> Result<()>
where
    F: FnMut(f32, &str),
{
    on_progress(0.02, "Connecting to FFmpeg release server...");
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;

    let mut resp = client
        .get(url)
        .send()
        .context("Failed to download FFmpeg")?
        .error_for_status()
        .context("Server returned an error while downloading FFmpeg")?;

    let total_size = resp.content_length().unwrap_or(0);
    let mut file = File::create(dest)?;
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
                &format!("Downloading FFmpeg: {:.1} / {:.1} MB", mb_done, mb_total),
            );
        } else {
            let mb_done = downloaded as f32 / (1024.0 * 1024.0);
            on_progress(0.4, &format!("Downloading FFmpeg: {:.1} MB", mb_done));
        }
    }
    Ok(())
}

fn extract_from_zip(zip_path: &Path, out_dir: &Path, targets: &[&str]) -> Result<()> {
    let file = File::open(zip_path)?;
    let mut archive = ZipArchive::new(file)?;

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(fname) = entry
            .enclosed_name()
            .and_then(|p| p.file_name().map(|s| s.to_os_string()))
        else {
            continue;
        };
        let name_str = fname.to_string_lossy();
        if targets.iter().any(|&t| t == name_str) {
            let out_path = out_dir.join(&*name_str);
            let mut out_file = File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            set_executable(&out_path)?;
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn extract_from_tar_xz(tar_xz_path: &Path, out_dir: &Path, targets: &[&str]) -> Result<()> {
    let file = File::open(tar_xz_path)?;
    let decompressor = xz2::read::XzDecoder::new(file);
    let mut archive = tar::Archive::new(decompressor);

    for entry in archive.entries()? {
        let mut entry = entry?;
        let path = entry.path()?;
        let Some(fname) = path.file_name().map(|s| s.to_os_string()) else {
            continue;
        };
        let name_str = fname.to_string_lossy();
        if targets.iter().any(|&t| t == name_str) {
            let out_path = out_dir.join(&*name_str);
            let mut out_file = File::create(&out_path)?;
            std::io::copy(&mut entry, &mut out_file)?;
            set_executable(&out_path)?;
        }
    }
    Ok(())
}

fn set_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
