# Studio Gates — App Store Submission Presets & Checklist

## 1. Store Listing Copy (English)
**App Name:** Studio Gates  
**Tagline:** Selective AI Video Face Blur & Privacy Studio — 100% Offline  

**Description:**
Protect privacy in your videos effortlessly with **Studio Gates**. Scan any video to automatically group unique faces, then choose exactly who to blur—or invert the selection to keep yourself clear while blurring everyone else in the background.

**Key Features:**
- **Smart Face Scanning & 1-Click Merge:** Automatically groups people across your video and suggests merges for angled/tilted faces.
- **Per-Person Styles & Targets:** Mix Gaussian blur, Pixelate, built-in Emoticons, or your own custom PNG stickers—and target the **Full Face**, **Mouth Only**, or **Eyes Only** per person.
- **Live Preview & Motion Tracking:** Preview your edits before exporting with smooth playback and velocity-predicted motion tracking.
- **Project Save/Load (`.faceblur`):** Save your scan results and blur settings anytime (`Ctrl+S`) and pick up right where you left off.
- **100% Local & Private:** All AI detection runs on your device. Your videos are never uploaded to any server.

---

## 2. Store Listing Copy (Indonesian)
**Nama Aplikasi:** Studio Gates  
**Tagline:** Studio Sensor & Blur Wajah Video Offline Berbasis AI  

**Deskripsi:**
Jaga privasi video Anda dengan mudah menggunakan **Studio Gates**. Scan video untuk mendeteksi dan mengelompokkan setiap orang secara otomatis, lalu pilih wajah mana yang ingin disensor—atau gunakan mode *Invert* untuk membiarkan wajah Anda tetap jelas dan memblur orang lain.

---

## 3. Privacy Policy Template
> **Privacy Policy for Studio Gates**  
> Studio Gates processes all videos, facial detections, and project files **100% locally on your device**. No videos, images, or facial embeddings are ever transmitted to external servers. Network access is only used when you explicitly click *Download Model* or *Download FFmpeg* to fetch open-source runtime components from GitHub.

---

## 4. Packaging Checklist

### Microsoft Store (Windows MSIX)
1. Build release binary:
   ```powershell
   cargo build --release -p faceblur-desktop
   ```
2. Copy into a staging folder (e.g. `dist/msix/`):
   - `target\release\faceblur-desktop.exe`
   - `packaging\msix\AppxManifest.xml` (update `Publisher` with your Partner Center CN)
   - `packaging\icons\msix\` -> rename/place into `dist\msix\Assets\`:
     - `Square44x44Logo.png`
     - `Square150x150Logo.png`
     - `StoreLogo.png`
     - `Wide310x150Logo.png`
   - *(Recommended for 100% offline Store approval)*: Bundle LGPL `ffmpeg.exe` & `ffprobe.exe` next to `faceblur-desktop.exe`.
3. Package with Windows SDK `makeappx.exe`:
   ```powershell
   makeappx pack /d dist\msix /p StudioGates.msix
   ```

### Linux Store (Flathub / Snapcraft)
- **Flathub**: Use `packaging/flatpak/com.studiogates.FaceBlur.yml` + `.desktop` + `.metainfo.xml`.
- **Snapcraft**: Use `packaging/snap/snapcraft.yaml` (`snapcraft pack`).
