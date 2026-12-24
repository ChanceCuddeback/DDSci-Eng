//! Pole-zero playground: drag poles and zeros in the complex plane and watch the
//! step response, root locus and Bode plot follow.
//!
//! Run: `cargo run -p ch08-pole-zero-app --release`

use ch08_pole_zero_app::app::PoleZeroApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Pole-zero playground")
            .with_inner_size([1500.0, 950.0]),
        ..Default::default()
    };
    eframe::run_native(
        "pole-zero-playground",
        options,
        Box::new(|_cc| Ok(Box::new(PoleZeroApp::default()))),
    )
}
