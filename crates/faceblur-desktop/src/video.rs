use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, bail};
use directories::ProjectDirs;
use image::RgbImage;

#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_sec: f64,
    pub estimated_frames: usize,
}

pub fn ffmpeg_bin_dir() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("com", "FaceBlur", "FaceBlur") {
        proj.data_local_dir().join("bin")
    } else {
        PathBuf::from("bin")
    }
}

fn find_binary(name: &str) -> PathBuf {
    let exe_name = format!("{}{}", name, std::env::consts::EXE_SUFFIX);
    if let Ok(curr) = std::env::current_exe()
        && let Some(dir) = curr.parent()
    {
        let local = dir.join(&exe_name);
        if local.exists() {
            return local;
        }
    }
    let downloaded = ffmpeg_bin_dir().join(&exe_name);
    if downloaded.exists() {
        return downloaded;
    }
    PathBuf::from(name)
}

fn configure_command(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

pub fn check_ffmpeg_available() -> bool {
    let mut cmd = Command::new(find_binary("ffmpeg"));
    cmd.arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    configure_command(&mut cmd);
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

pub fn probe_video(path: &Path) -> Result<VideoInfo> {
    let mut cmd = Command::new(find_binary("ffprobe"));
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,duration:format=duration",
        "-of",
        "default=noprint_wrappers=1",
    ])
    .arg(path);
    configure_command(&mut cmd);

    let output = cmd
        .output()
        .context("Gagal menjalankan ffprobe. Pastikan FFmpeg terinstall.")?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        bail!("ffprobe gagal: {}", err);
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut fps: f64 = 30.0;
    let mut duration_sec: f64 = 0.0;
    let mut nb_frames: usize = 0;

    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            let v = v.trim();
            match k.trim() {
                "width" => width = v.parse().unwrap_or(0),
                "height" => height = v.parse().unwrap_or(0),
                "r_frame_rate" => {
                    if let Some((num, den)) = v.split_once('/') {
                        let n: f64 = num.parse().unwrap_or(30.0);
                        let d: f64 = den.parse().unwrap_or(1.0);
                        if d > 0.0 {
                            fps = n / d;
                        }
                    } else if let Ok(f) = v.parse::<f64>() {
                        fps = f;
                    }
                }
                "duration" => {
                    if let Ok(d) = v.parse::<f64>()
                        && d > 0.0
                    {
                        duration_sec = d;
                    }
                }
                "nb_frames" => {
                    if let Ok(n) = v.parse::<usize>() {
                        nb_frames = n;
                    }
                }
                _ => {}
            }
        }
    }

    if width == 0 || height == 0 {
        bail!("Tidak dapat membaca resolusi video dari {}", path.display());
    }

    if nb_frames == 0 && duration_sec > 0.0 {
        nb_frames = (duration_sec * fps).round() as usize;
    }

    Ok(VideoInfo {
        path: path.to_path_buf(),
        width,
        height,
        fps,
        duration_sec,
        estimated_frames: nb_frames.max(1),
    })
}

/// Extracts a single RGB24 frame near `timestamp_sec` for fast UI preview.
pub fn extract_single_frame(info: &VideoInfo, timestamp_sec: f64) -> Result<RgbImage> {
    let mut cmd = Command::new(find_binary("ffmpeg"));
    cmd.args(["-v", "error", "-ss", &format!("{:.3}", timestamp_sec.max(0.0))])
        .arg("-i")
        .arg(&info.path)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_command(&mut cmd);

    let output = cmd.output().context("Gagal mengekstrak frame preview")?;
    let expected = (info.width * info.height * 3) as usize;
    if output.stdout.len() < expected {
        let err = String::from_utf8_lossy(&output.stderr);
        bail!("Frame preview kosong ({})", err.trim());
    }

    RgbImage::from_raw(info.width, info.height, output.stdout[..expected].to_vec())
        .context("Gagal mengonversi raw buffer ke RgbImage")
}

pub struct FfmpegFrameReader {
    child: Child,
    stdout: BufReader<ChildStdout>,
    width: u32,
    height: u32,
    frame_bytes: usize,
}

impl FfmpegFrameReader {
    pub fn open(info: &VideoInfo, sample_fps: Option<f64>) -> Result<Self> {
        Self::open_from(info, 0.0, sample_fps)
    }

    pub fn open_from(info: &VideoInfo, start_sec: f64, sample_fps: Option<f64>) -> Result<Self> {
        let mut cmd = Command::new(find_binary("ffmpeg"));
        cmd.args(["-v", "error"]);
        if start_sec > 0.01 {
            cmd.args(["-ss", &format!("{:.3}", start_sec)]);
        }
        cmd.arg("-i").arg(&info.path);

        if let Some(fps) = sample_fps {
            cmd.args(["-vf", &format!("fps={:.4}", fps)]);
        }

        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        configure_command(&mut cmd);

        let mut child = cmd.spawn().context("Gagal menjalankan ffmpeg reader")?;
        let stdout = child.stdout.take().context("Gagal membuka stdout ffmpeg")?;
        let frame_bytes = (info.width * info.height * 3) as usize;

        Ok(Self {
            child,
            stdout: BufReader::with_capacity(frame_bytes * 2, stdout),
            width: info.width,
            height: info.height,
            frame_bytes,
        })
    }

    pub fn read_frame(&mut self) -> Result<Option<RgbImage>> {
        let mut buf = vec![0u8; self.frame_bytes];
        let mut read_total = 0usize;
        while read_total < self.frame_bytes {
            let n = self.stdout.read(&mut buf[read_total..])?;
            if n == 0 {
                if read_total == 0 {
                    return Ok(None);
                } else {
                    return Ok(None);
                }
            }
            read_total += n;
        }
        let img = RgbImage::from_raw(self.width, self.height, buf)
            .context("Gagal membentuk RgbImage dari stream ffmpeg")?;
        Ok(Some(img))
    }
}

impl Drop for FfmpegFrameReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportQuality {
    Fast,
    Balanced,
    High,
}

impl ExportQuality {
    pub fn crf_and_preset(&self) -> (&'static str, &'static str) {
        match self {
            ExportQuality::Fast => ("23", "veryfast"),
            ExportQuality::Balanced => ("18", "medium"),
            ExportQuality::High => ("14", "slow"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportResolution {
    Original,
    P1080,
    P720,
}

impl ExportResolution {
    /// Returns `Some((w, h))` with even dimensions if downscaling is needed.
    pub fn scaled_dims(&self, orig_w: u32, orig_h: u32) -> Option<(u32, u32)> {
        let max_short = match self {
            ExportResolution::Original => return None,
            ExportResolution::P1080 => 1080,
            ExportResolution::P720 => 720,
        };
        let short_side = orig_w.min(orig_h);
        if short_side <= max_short {
            return None;
        }
        let scale = max_short as f64 / short_side as f64;
        let w = (((orig_w as f64 * scale) / 2.0).round() as u32 * 2).max(2);
        let h = (((orig_h as f64 * scale) / 2.0).round() as u32 * 2).max(2);
        Some((w, h))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ExportOptions {
    pub quality: ExportQuality,
    pub resolution: ExportResolution,
    pub mute_audio: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            quality: ExportQuality::Balanced,
            resolution: ExportResolution::Original,
            mute_audio: false,
        }
    }
}

pub struct FfmpegFrameWriter {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum H264Encoder {
    Libx264,
    H264Mf,
    H264VideoToolbox,
    LibOpenH264,
    Mpeg4,
}

fn detect_best_h264_encoder() -> H264Encoder {
    let mut cmd = Command::new(find_binary("ffmpeg"));
    cmd.args(["-hide_banner", "-encoders"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    configure_command(&mut cmd);

    let Ok(output) = cmd.output() else {
        return H264Encoder::Libx264;
    };
    let text = String::from_utf8_lossy(&output.stdout);

    if text.contains(" libx264 ") {
        H264Encoder::Libx264
    } else if text.contains(" h264_mf ") {
        H264Encoder::H264Mf
    } else if text.contains(" h264_videotoolbox ") {
        H264Encoder::H264VideoToolbox
    } else if text.contains(" libopenh264 ") {
        H264Encoder::LibOpenH264
    } else {
        H264Encoder::Mpeg4
    }
}

impl FfmpegFrameWriter {
    pub fn open_with_options(
        info: &VideoInfo,
        output_path: &Path,
        opts: &ExportOptions,
    ) -> Result<Self> {
        let size_str = format!("{}x{}", info.width, info.height);
        let fps_str = format!("{:.6}", info.fps);
        let (crf, preset) = opts.quality.crf_and_preset();
        let encoder = detect_best_h264_encoder();

        let mut cmd = Command::new(find_binary("ffmpeg"));
        cmd.args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size_str,
            "-r",
            &fps_str,
            "-i",
            "-",
        ]);

        if !opts.mute_audio {
            cmd.arg("-i").arg(&info.path);
            cmd.args(["-map", "0:v:0", "-map", "1:a?"]);
        } else {
            cmd.arg("-an");
        }

        if let Some((sw, sh)) = opts.resolution.scaled_dims(info.width, info.height) {
            cmd.args(["-vf", &format!("scale={sw}:{sh}")]);
        }

        let bitrate = match opts.quality {
            ExportQuality::Fast => "3M",
            ExportQuality::Balanced => "6M",
            ExportQuality::High => "10M",
        };

        match encoder {
            H264Encoder::Libx264 => {
                cmd.args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf, "-preset", preset]);
            }
            H264Encoder::H264Mf => {
                cmd.args(["-c:v", "h264_mf", "-pix_fmt", "nv12", "-b:v", bitrate]);
            }
            H264Encoder::H264VideoToolbox => {
                cmd.args(["-c:v", "h264_videotoolbox", "-pix_fmt", "yuv420p", "-b:v", bitrate]);
            }
            H264Encoder::LibOpenH264 => {
                cmd.args(["-c:v", "libopenh264", "-pix_fmt", "yuv420p", "-b:v", bitrate]);
            }
            H264Encoder::Mpeg4 => {
                cmd.args(["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "3"]);
            }
        }

        if !opts.mute_audio {
            cmd.args(["-c:a", "copy", "-shortest"]);
        }

        cmd.arg(output_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        configure_command(&mut cmd);

        let mut child = cmd.spawn().context("Failed to start ffmpeg writer")?;
        let stdin = child.stdin.take().context("Failed to open ffmpeg stdin")?;

        Ok(Self {
            child,
            stdin: Some(BufWriter::with_capacity(
                (info.width * info.height * 3) as usize,
                stdin,
            )),
        })
    }

    pub fn write_frame(&mut self, img: &RgbImage) -> Result<()> {
        if let Some(stdin) = self.stdin.as_mut() {
            stdin.write_all(img.as_raw())?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(mut stdin) = self.stdin.take() {
            stdin.flush()?;
        }
        let output = self.child.wait_with_output()?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            bail!("FFmpeg gagal saat menyimpan video: {}", err.trim());
        }
        Ok(())
    }
}
