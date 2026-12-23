//! egui front end: controls on the left, the animated cart and live plots on the right.

use std::f64::consts::PI;
use std::fmt::Write as _;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2,
};
use egui_plot::{Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points, VLine};
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::core::linalg::eigenvalues;
use skeg_lab::dynamics::systems::CartPendulum;

use crate::design::{Estimator, KalmanWeights, LqrWeights, Model, Regulator};
use crate::sim::{Controller, Environment, Mode, Simulation, wrap_angle};

const STATE_NAMES: [&str; 4] = ["x", "v", "θ", "ω"];
const BLUE: Color32 = Color32::from_rgb(0, 114, 178);
const ORANGE: Color32 = Color32::from_rgb(213, 94, 0);
const GREEN: Color32 = Color32::from_rgb(0, 158, 115);
const GRAY: Color32 = Color32::from_rgb(140, 140, 140);
/// Duration of a button push (s).
const PUSH_SECONDS: f64 = 0.1;

/// Everything derived from the current settings by [`design_for`].
#[derive(Debug)]
struct DesignState {
    a: Mat,
    b: Mat,
    open_loop: Vec<C64>,
    regulator: Result<Regulator, String>,
    estimator: Result<Estimator, String>,
}

/// The application state.
#[derive(Debug)]
pub struct CartPoleApp {
    sim: Simulation,
    mode: Mode,
    model: Model,
    lqr: LqrWeights,
    kalman: KalmanWeights,
    env: Environment,
    /// The controller is designed on the true plant parameters (else on the book's nominal ones).
    controller_knows_plant: bool,
    force_limit: f64,
    limit_enabled: bool,
    push_strength: f64,
    /// Remaining duration and direction of a button push.
    push_left: (f64, f64),
    initial_tilt_deg: f64,
    speed: f64,
    paused: bool,
    camera_x: f64,
    message: Option<String>,
    design: DesignState,
}

impl Default for CartPoleApp {
    fn default() -> Self {
        let plant = CartPendulum::default();
        let mut app = Self {
            sim: Simulation::new(plant, [0.0, 0.0, PI + 0.1, 0.0], 0),
            mode: Mode::FullState,
            model: Model::Exact,
            lqr: LqrWeights::default(),
            kalman: KalmanWeights::default(),
            env: Environment::default(),
            controller_knows_plant: true,
            force_limit: 50.0,
            limit_enabled: false,
            push_strength: 40.0,
            push_left: (0.0, 0.0),
            initial_tilt_deg: 6.0,
            speed: 1.0,
            paused: false,
            camera_x: 0.0,
            message: None,
            design: design_for(
                &plant,
                Model::Exact,
                &LqrWeights::default(),
                &KalmanWeights::default(),
            ),
        };
        app.reset();
        app
    }
}

impl CartPoleApp {
    fn reset(&mut self) {
        let tilt = self.initial_tilt_deg.to_radians();
        self.sim.reset([self.env.reference, 0.0, PI + tilt, 0.0]);
        self.camera_x = self.env.reference;
        self.push_left = (0.0, 0.0);
        self.message = None;
    }

    /// The controller for `mode`, borrowing only the designed matrices.
    fn controller(mode: Mode, d: &DesignState) -> Result<Controller<'_>, String> {
        match mode {
            Mode::OpenLoop => Ok(Controller::OpenLoop),
            Mode::FullState => {
                let reg = d.regulator.as_ref().map_err(|e| format!("LQR: {e}"))?;
                Ok(Controller::FullState { k: reg.k.as_ref() })
            }
            Mode::Lqg => {
                let reg = d.regulator.as_ref().map_err(|e| format!("LQR: {e}"))?;
                let est = d
                    .estimator
                    .as_ref()
                    .map_err(|e| format!("Kalman filter: {e}"))?;
                Ok(Controller::Lqg {
                    a: d.a.as_ref(),
                    b: d.b.as_ref(),
                    k: reg.k.as_ref(),
                    c: est.c.as_ref(),
                    kf: est.kf.as_ref(),
                })
            }
        }
    }

    /// Apply keyboard shortcuts and button pushes, then advance the simulation.
    fn simulate(&mut self, ui: &egui::Ui) {
        let (dt, left, right, space, r) = ui.input(|i| {
            (
                f64::from(i.stable_dt).min(0.05),
                i.key_down(Key::ArrowLeft),
                i.key_down(Key::ArrowRight),
                i.key_pressed(Key::Space),
                i.key_pressed(Key::R),
            )
        });
        if space {
            self.paused = !self.paused;
        }
        if r {
            self.reset();
        }
        if self.paused {
            return;
        }
        let key_push = match (left, right) {
            (true, false) => -self.push_strength,
            (false, true) => self.push_strength,
            _ => 0.0,
        };
        let button_push = if self.push_left.0 > 0.0 {
            self.push_left.1
        } else {
            0.0
        };
        self.push_left.0 -= dt * self.speed;
        self.env.push = key_push + button_push;
        self.env.force_limit = self.limit_enabled.then_some(self.force_limit);

        let advance = match Self::controller(self.mode, &self.design) {
            Ok(ctrl) => {
                // Field-disjoint borrows: the controller borrows `design`, stepping mutates `sim`.
                let result = self.sim.advance(&ctrl, &self.env, dt * self.speed);
                result.map_err(|e| format!("{e}; press Reset"))
            }
            Err(e) => {
                self.sim
                    .advance(&Controller::OpenLoop, &self.env, dt * self.speed)
                    .ok();
                Err(format!("{e} (running open loop)"))
            }
        };
        match advance {
            Ok(()) => self.message = None,
            Err(e) => {
                if e.contains("Reset") {
                    self.paused = true;
                }
                self.message = Some(e);
            }
        }

        // Smoothly follow the cart once it leaves the middle of the view.
        let x = self.sim.state()[0];
        let lag = x - self.camera_x;
        if lag.abs() > 1.5 {
            self.camera_x += (lag - 1.5 * lag.signum()) * (5.0 * dt).min(1.0);
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Cart-pendulum");
        ui.label("Click or drag on the track to move the target. ← → push, Space pause, R reset.");
        ui.horizontal(|ui| {
            if ui
                .button(if self.paused { "▶ Run" } else { "⏸ Pause" })
                .clicked()
            {
                self.paused = !self.paused;
            }
            if ui.button("⟲ Reset").clicked() {
                self.reset();
            }
            if ui.button("◀ Push").clicked() {
                self.push_left = (PUSH_SECONDS, -self.push_strength);
            }
            if ui.button("Push ▶").clicked() {
                self.push_left = (PUSH_SECONDS, self.push_strength);
            }
        });
        ui.add(
            egui::Slider::new(&mut self.speed, 0.1..=4.0)
                .logarithmic(true)
                .text("speed ×"),
        );
        ui.add(
            egui::Slider::new(&mut self.push_strength, 1.0..=200.0)
                .logarithmic(true)
                .text("push (N)"),
        );
        ui.add(egui::Slider::new(&mut self.initial_tilt_deg, -60.0..=60.0).text("reset tilt (°)"));
        ui.separator();

        egui::CollapsingHeader::new("Controller")
            .default_open(true)
            .show(ui, |ui| {
                for mode in Mode::ALL {
                    ui.radio_value(&mut self.mode, mode, mode.label());
                }
                egui::ComboBox::from_label("design model")
                    .selected_text(self.model.label())
                    .show_ui(ui, |ui| {
                        for m in Model::ALL {
                            ui.selectable_value(&mut self.model, m, m.label());
                        }
                    });
                ui.label("LQR weights Q = diag(q), R:");
                for (q, name) in self.lqr.q.iter_mut().zip(STATE_NAMES) {
                    ui.add(
                        egui::Slider::new(q, 1e-3..=1e3)
                            .logarithmic(true)
                            .text(format!("q_{name}")),
                    );
                }
                ui.add(
                    egui::Slider::new(&mut self.lqr.r, 1e-7..=1e1)
                        .logarithmic(true)
                        .text("R"),
                );
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.limit_enabled, "force limit");
                    ui.add_enabled(
                        self.limit_enabled,
                        egui::Slider::new(&mut self.force_limit, 1.0..=500.0)
                            .logarithmic(true)
                            .suffix(" N"),
                    );
                });
                if let Ok(reg) = &self.design.regulator {
                    ui.monospace(format!("K = {}", fmt_row(&reg.k)));
                }
            });

        egui::CollapsingHeader::new("Kalman filter (LQG)")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("sensors:");
                    for (on, name) in self.kalman.sensors.0.iter_mut().zip(STATE_NAMES) {
                        ui.checkbox(on, name);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.kalman.vd, 1e-6..=10.0)
                        .logarithmic(true)
                        .text("assumed V_d"),
                );
                ui.add(
                    egui::Slider::new(&mut self.kalman.vn, 1e-8..=1.0)
                        .logarithmic(true)
                        .text("assumed V_n"),
                );
                match &self.design.estimator {
                    Ok(est) => {
                        for r in 0..est.kf.ncols() {
                            let col = Mat::from_fn(1, 4, |_, i| est.kf[(i, r)]);
                            ui.monospace(format!("Kf[:,{r}] = {}", fmt_row(&col)));
                        }
                    }
                    Err(e) => {
                        ui.colored_label(ORANGE, e);
                    }
                }
            });

        egui::CollapsingHeader::new("World").default_open(true).show(ui, |ui| {
            ui.add(egui::Slider::new(&mut self.env.disturbance_sd, 0.0..=2.0).text("disturbance σ"));
            ui.add(egui::Slider::new(&mut self.env.noise_sd, 0.0..=0.5).text("sensor noise σ"));
            ui.small("Actual noise per 1 ms step. The Kalman filter only knows the assumed V_d, V_n.");
        });

        egui::CollapsingHeader::new("Plant")
            .default_open(false)
            .show(ui, |ui| {
                let p = &mut self.sim.plant;
                ui.add(egui::Slider::new(&mut p.m, 0.1..=5.0).text("pendulum mass m"));
                ui.add(egui::Slider::new(&mut p.cart_mass, 0.5..=20.0).text("cart mass M"));
                ui.add(egui::Slider::new(&mut p.length, 0.5..=4.0).text("length L"));
                ui.add(egui::Slider::new(&mut p.damping, 0.0..=5.0).text("cart damping δ"));
                ui.checkbox(
                    &mut self.controller_knows_plant,
                    "controller knows these values",
                )
                .on_hover_text(
                    "Unchecked: the controller keeps designing for the book's m=1, M=5, L=2, δ=1.",
                );
            });

        ui.separator();
        let d = &self.design;
        ui.label("Poles");
        ui.monospace(format!("open loop  {}", fmt_poles(&d.open_loop)));
        if let Ok(reg) = &d.regulator {
            ui.monospace(format!("A − BK     {}", fmt_poles(&reg.poles)));
        }
        if let Ok(est) = &d.estimator {
            ui.monospace(format!("A − KfC    {}", fmt_poles(&est.poles)));
        }
    }

    fn canvas(&mut self, ui: &mut egui::Ui, height: f32) {
        let (response, painter) = ui.allocate_painter(
            Vec2::new(ui.available_width(), height),
            Sense::click_and_drag(),
        );
        let rect = response.rect;
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_gray(250));

        let plant = &self.sim.plant;
        let ground = rect.bottom() - 28.0;
        let scale = f64::from(rect.width() / 9.0)
            .min(f64::from(rect.height() - 50.0) / (plant.length + 0.9));
        let to_screen = |x: f64, y: f64| {
            Pos2::new(
                rect.center().x + ((x - self.camera_x) * scale) as f32,
                ground - (y * scale) as f32,
            )
        };

        // Track with a tick every metre, so motion is visible when the camera follows.
        painter.line_segment(
            [
                Pos2::new(rect.left(), ground),
                Pos2::new(rect.right(), ground),
            ],
            Stroke::new(2.0, GRAY),
        );
        let half_width = f64::from(rect.width()) / (2.0 * scale);
        let first = (self.camera_x - half_width).floor() as i64;
        let last = (self.camera_x + half_width).ceil() as i64;
        for m in first..=last {
            let p = to_screen(m as f64, 0.0);
            painter.line_segment([p, p + Vec2::new(0.0, 6.0)], Stroke::new(1.0, GRAY));
            painter.text(
                p + Vec2::new(0.0, 8.0),
                Align2::CENTER_TOP,
                m.to_string(),
                FontId::monospace(11.0),
                GRAY,
            );
        }

        // Target marker; clicking or dragging moves it.
        let target = to_screen(self.env.reference, 0.0);
        painter.line_segment(
            [target, Pos2::new(target.x, rect.top() + 8.0)],
            Stroke::new(1.0, GREEN.gamma_multiply(0.5)),
        );
        painter.add(egui::Shape::convex_polygon(
            vec![
                target,
                target + Vec2::new(-7.0, 12.0),
                target + Vec2::new(7.0, 12.0),
            ],
            GREEN,
            Stroke::NONE,
        ));
        if let Some(pos) = response.interact_pointer_pos() {
            self.env.reference = self.camera_x + f64::from(pos.x - rect.center().x) / scale;
        }

        let cart_h = 0.5 * (plant.cart_mass / 5.0).sqrt();
        let draw_cart = |state: [f64; 4], color: Color32, fill: bool| {
            let [x, _, theta, _] = state;
            let wheel = 0.12;
            let body = Rect::from_two_pos(
                to_screen(x - 0.45, wheel),
                to_screen(x + 0.45, wheel + cart_h),
            );
            if fill {
                painter.rect_filled(body, CornerRadius::same(3), color);
                for dx in [-0.28, 0.28] {
                    painter.circle_filled(
                        to_screen(x + dx, wheel),
                        (wheel * scale) as f32,
                        Color32::from_gray(60),
                    );
                }
            } else {
                painter.rect_stroke(
                    body,
                    CornerRadius::same(3),
                    Stroke::new(1.5, color),
                    StrokeKind::Middle,
                );
            }
            let pivot = to_screen(x, wheel + cart_h);
            let bob = to_screen(
                x + plant.length * theta.sin(),
                wheel + cart_h - plant.length * theta.cos(),
            );
            painter.line_segment(
                [pivot, bob],
                Stroke::new(if fill { 4.0 } else { 2.0 }, color),
            );
            let r = (0.13 * plant.m.sqrt() * scale) as f32;
            if fill {
                painter.circle_filled(bob, r, color);
            } else {
                painter.circle_stroke(bob, r, Stroke::new(1.5, color));
            }
            (pivot, x)
        };

        if self.mode == Mode::Lqg {
            draw_cart(self.sim.estimate(), ORANGE.gamma_multiply(0.8), false);
        }
        let (pivot, x) = draw_cart(self.sim.state(), BLUE, true);

        // Actuator force (green) and external push (red) as arrows at the cart.
        let arrow = |force: f64, y: f32, color: Color32| {
            if force.abs() > 1e-3 {
                let len = (force.abs().ln_1p() * 18.0).min(120.0) as f32 * force.signum() as f32;
                let start = Pos2::new(to_screen(x, 0.0).x, y);
                painter.arrow(start, Vec2::new(len, 0.0), Stroke::new(3.0, color));
            }
        };
        arrow(
            self.sim.force(),
            pivot.y + (cart_h * scale * 0.5) as f32,
            GREEN,
        );
        arrow(
            self.env.push,
            pivot.y - 12.0,
            Color32::from_rgb(200, 30, 30),
        );

        let status = format!(
            "t = {:6.2} s   tilt = {:+6.1}°   u = {:+8.1} N   {}",
            self.sim.time(),
            self.sim.tilt().to_degrees(),
            self.sim.force(),
            if self.sim.is_upright() {
                "upright"
            } else {
                "FALLEN"
            }
        );
        painter.text(
            rect.left_top() + Vec2::new(8.0, 6.0),
            Align2::LEFT_TOP,
            status,
            FontId::monospace(13.0),
            Color32::BLACK,
        );
        if let Some(msg) = &self.message {
            painter.text(
                rect.left_top() + Vec2::new(8.0, 24.0),
                Align2::LEFT_TOP,
                msg,
                FontId::proportional(13.0),
                ORANGE,
            );
        }
    }

    fn plots(&self, ui: &mut egui::Ui) {
        let h = self.sim.history();
        let series = |f: &dyn Fn(&crate::sim::Sample) -> f64| -> PlotPoints<'static> {
            h.iter().map(|s| [s.t, f(s)]).collect()
        };
        let lqg = self.mode == Mode::Lqg;
        let link = ui.scope_id().with("time");
        let plot_h = ((ui.available_height() - 20.0) / 3.0).max(80.0);
        let dashed = LineStyle::Dashed { length: 8.0 };

        ui.columns(2, |cols| {
            let ui = &mut cols[0];
            Plot::new("x")
                .height(plot_h)
                .legend(Legend::default())
                .link_axis(link, [true, false])
                .show(ui, |p| {
                    p.line(Line::new("reference", series(&|s| s.reference)).color(GREEN));
                    p.line(Line::new("x", series(&|s| s.state[0])).color(BLUE));
                    if lqg {
                        p.line(
                            Line::new("x̂", series(&|s| s.estimate[0]))
                                .color(ORANGE)
                                .style(dashed),
                        );
                    }
                });
            Plot::new("tilt")
                .height(plot_h)
                .legend(Legend::default())
                .link_axis(link, [true, false])
                .show(ui, |p| {
                    p.line(
                        Line::new(
                            "θ − π (°)",
                            series(&|s| wrap_angle(s.state[2] - PI).to_degrees()),
                        )
                        .color(BLUE),
                    );
                    if lqg {
                        p.line(
                            Line::new(
                                "θ̂ − π (°)",
                                series(&|s| wrap_angle(s.estimate[2] - PI).to_degrees()),
                            )
                            .color(ORANGE)
                            .style(dashed),
                        );
                    }
                });
            Plot::new("force")
                .height(plot_h)
                .legend(Legend::default())
                .link_axis(link, [true, false])
                .show(ui, |p| {
                    p.line(Line::new("u (N)", series(&|s| s.force)).color(GREEN));
                });

            let ui = &mut cols[1];
            ui.label("Poles (complex plane)");
            let d = &self.design;
            let pts = |poles: &[C64]| -> PlotPoints<'static> {
                poles.iter().map(|l| [l.re, l.im]).collect()
            };
            Plot::new("poles")
                .data_aspect(1.0)
                .legend(Legend::default())
                .show(ui, |p| {
                    p.vline(VLine::new("", 0.0).color(GRAY));
                    p.points(
                        Points::new("open loop", pts(&d.open_loop))
                            .shape(MarkerShape::Cross)
                            .radius(6.0)
                            .color(GRAY),
                    );
                    if let Ok(reg) = &d.regulator {
                        p.points(
                            Points::new("A − BK", pts(&reg.poles))
                                .shape(MarkerShape::Circle)
                                .radius(5.0)
                                .color(BLUE),
                        );
                    }
                    if let Ok(est) = &d.estimator {
                        p.points(
                            Points::new("A − KfC", pts(&est.poles))
                                .shape(MarkerShape::Diamond)
                                .radius(5.0)
                                .color(ORANGE),
                        );
                    }
                });
        });
    }
}

impl eframe::App for CartPoleApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let design_plant = if self.controller_knows_plant {
            self.sim.plant
        } else {
            CartPendulum::default()
        };
        self.design = design_for(&design_plant, self.model, &self.lqr, &self.kalman);
        self.simulate(ui);

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(330.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let canvas_h = (ui.available_height() * 0.42).max(220.0);
            self.canvas(ui, canvas_h);
            self.plots(ui);
        });
        if !self.paused {
            ui.ctx().request_repaint();
        }
    }
}

/// Redesign controller and estimator for the given (believed) plant parameters.
fn design_for(
    plant: &CartPendulum,
    model: Model,
    lqr: &LqrWeights,
    kalman: &KalmanWeights,
) -> DesignState {
    let (a, b) = model.linearize(plant);
    let open_loop = eigenvalues(a.as_ref()).unwrap_or_default();
    let regulator = Regulator::design(a.as_ref(), b.as_ref(), lqr).map_err(|e| e.to_string());
    let estimator = Estimator::design(a.as_ref(), kalman).map_err(|e| e.to_string());
    DesignState {
        a,
        b,
        open_loop,
        regulator,
        estimator,
    }
}

/// `[k₀, k₁, …]` with 4 significant digits.
fn fmt_row(m: &Mat) -> String {
    let mut s = String::from("[");
    for j in 0..m.ncols() {
        let sep = if j == 0 { "" } else { ", " };
        let _ = write!(s, "{sep}{:.4}", m[(0, j)]);
    }
    s.push(']');
    s
}

/// Poles as `-1.00, -2.00±0.50i, …`, sorted by real part.
fn fmt_poles(poles: &[C64]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while let Some(l) = poles.get(i) {
        let sep = if out.is_empty() { "" } else { ", " };
        if l.im.abs() < 1e-9 {
            let _ = write!(out, "{sep}{:.2}", l.re);
            i += 1;
        } else {
            let _ = write!(out, "{sep}{:.2}±{:.2}i", l.re, l.im.abs());
            i += if poles.get(i + 1).is_some_and(|m| (m.re - l.re).abs() < 1e-9) {
                2
            } else {
                1
            };
        }
    }
    out
}
