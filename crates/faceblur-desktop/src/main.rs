#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod ffmpeg_manager;
mod i18n;
mod model_manager;
mod project;
mod video;

use app::FaceBlurApp;

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([1240.0, 800.0])
        .with_min_inner_size([920.0, 620.0])
        .with_title("Studio Gates");

    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../../../assets/icon.png")) {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }

    let native_options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Studio Gates",
        native_options,
        Box::new(|cc| Ok(Box::new(FaceBlurApp::new(cc)))),
    )
}
