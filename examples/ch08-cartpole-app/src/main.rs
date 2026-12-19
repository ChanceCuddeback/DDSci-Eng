//! Interactive inverted pendulum on a cart.
//!
//! Run: `cargo run -p ch08-cartpole-app --release`

use ch08_cartpole_app::app::CartPoleApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Cart-pendulum: LQR / LQG")
            .with_inner_size([1400.0, 900.0]),
        ..Default::default()
    };
    eframe::run_native(
        "cart-pendulum",
        options,
        Box::new(|_cc| Ok(Box::new(CartPoleApp::default()))),
    )
}
