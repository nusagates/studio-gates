# Studio Gates

**Studio Gates** is a fast, 100% offline cross-platform desktop application built in **Rust** for selectively blurring or covering specific faces in videos.

## Features

- **Automatic Face Scanning & Clustering:** Scans videos to detect unique faces and groups them automatically, with **1-click Merge Suggestions** for angled or tilted faces.
- **Per-Person Blur Styles & Target Regions:** Choose **Gaussian Blur**, **Pixelate**, **Built-in Emoticons** (`Smile`, `Cool`, `Laugh`, `Love`, `Heart`, `Cat`, `Star`), or **Custom Image Stickers**—and target **Full Face**, **Mouth Only**, or **Eyes Only** per person.
- **Invert Mode:** Keep selected people clear while automatically blurring everyone else.
- **Live Preview & Motion Tracking:** Play/pause preview directly in the app with velocity-predicted tracking for fast movement.
- **Project Save/Load (`.faceblur`):** Save your scanned faces and blur settings (`Ctrl+S`) and resume anytime.
- **Export Options:** Choose quality (`Fast`, `Balanced`, `High`), resolution (`Original`, `1080p`, `720p`), and optional audio muting.
- **Multi-language UI (`.po`):** Includes English (`en.po`) and Indonesian (`id.po`).
- **Built-in Runtime Setup:** One-click automatic download for ONNX face models and LGPL FFmpeg binaries if not already installed.

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+O` (`Cmd+O`) | Open Project (`.faceblur`) |
| `Ctrl+S` (`Cmd+S`) | Save Project |
| `Ctrl+Shift+S` | Save Project As |
| `Ctrl+E` (`Cmd+E`) | Export Video |
| `Space` | Play / Pause Preview |

## Build & Run

```bash
cargo run --release -p faceblur-desktop
```

Run tests:

```bash
cargo test --workspace
```

## Project Structure

- `crates/faceblur-core/` — OS-agnostic face detection, alignment, recognition, clustering, emoji rendering, and blurring engine.
- `crates/faceblur-desktop/` — Cross-platform desktop GUI (`eframe`/`egui`), FFmpeg wrapper, project persistence, and `.po` localization.
- `locales/` — GNU gettext `.po` translation catalogs (`en.po`, `id.po`).
- `packaging/` — Store presets for Microsoft Store (MSIX), Linux Flathub (Flatpak), Snapcraft, and Store listing templates.

## License

MIT
