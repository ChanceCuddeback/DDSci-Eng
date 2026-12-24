//! egui front end: controls and readouts on the left, the complex plane in the
//! middle, step response and Bode plot on the right.

use std::fmt::Write as _;
use std::ops::RangeInclusive;

use eframe::egui::{self, Color32, Key, RichText};
use egui_plot::{
    GridInput, GridMark, HLine, HoverPosition, Legend, Line, LineStyle, MarkerShape, Plot,
    PlotBounds, PlotPoint, PlotPoints, PlotUi, Points, Polygon, Text, VLine,
};
use skeg_lab::core::C64;

use crate::model::{Analysis, Challenge, Kind, Plant, Preset, Root, StepInfo, challenges, presets};

const BLUE: Color32 = Color32::from_rgb(0, 114, 178);
const ORANGE: Color32 = Color32::from_rgb(213, 94, 0);
const GREEN: Color32 = Color32::from_rgb(0, 158, 115);
const GRAY: Color32 = Color32::from_rgb(150, 150, 150);
const LOCUS: Color32 = Color32::from_rgb(150, 100, 200);
const RED: Color32 = Color32::from_rgb(200, 40, 40);
/// Pick radius around a marker, in pixels.
const PICK_PX: f32 = 12.0;
/// Snap to an axis within this many pixels while dragging.
const SNAP_PX: f64 = 7.0;
/// Damping ratios of the guide rays in the complex plane.
const ZETA_GUIDES: [f64; 4] = [0.2, 0.4, 0.6, 0.8];

/// A marker in the complex plane: root index, and whether it is the lower
/// (conjugate) member of a pair.
type Marker = (usize, bool);

/// One row of the step-response table: label and how to format the value.
type InfoRow = (&'static str, fn(&StepInfo) -> String);

/// The application state.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent display toggles, each bound to its own checkbox"
)]
pub struct PoleZeroApp {
    plant: Plant,
    k: f64,
    analysis: Analysis,
    /// The plant and gain `analysis` was computed from (`k` as bits).
    analysed: (Plant, u64),
    presets: Vec<Preset>,
    challenges: Vec<Challenge>,
    preset: usize,
    challenge: Option<usize>,
    show_locus: bool,
    show_zeta: bool,
    show_open: bool,
    show_closed: bool,
    selected: Option<usize>,
    hover: Option<Marker>,
    drag: Option<Marker>,
    /// Where the context menu was opened: plot coordinate and the marker under it.
    menu: Option<(PlotPoint, Option<Marker>)>,
    fit_view: bool,
    message: Option<String>,
}

impl Default for PoleZeroApp {
    fn default() -> Self {
        let presets = presets();
        let first = presets[0].clone();
        let analysis = Analysis::new(&first.plant, first.k).expect("built-in preset analyses");
        Self {
            analysed: (first.plant.clone(), first.k.to_bits()),
            plant: first.plant,
            k: first.k,
            analysis,
            presets,
            challenges: challenges(),
            preset: 0,
            challenge: None,
            show_locus: true,
            show_zeta: true,
            show_open: true,
            show_closed: true,
            selected: None,
            hover: None,
            drag: None,
            menu: None,
            fit_view: true,
            message: None,
        }
    }
}

impl PoleZeroApp {
    fn load_preset(&mut self, i: usize) {
        let p = self.presets[i].clone();
        self.preset = i;
        self.plant = p.plant;
        self.k = p.k;
        self.selected = None;
        self.drag = None;
        self.fit_view = true;
        self.message = None;
    }

    /// Replace the roots if the result is a valid plant, else explain why not.
    fn try_set_roots(&mut self, roots: Vec<Root>) -> bool {
        if let Some(why) = self.plant.check_change(roots.clone()) {
            self.message = Some(why.to_string());
            false
        } else {
            self.plant.roots = roots;
            self.message = None;
            true
        }
    }

    fn add_root(&mut self, root: Root) {
        let mut roots = self.plant.roots.clone();
        roots.push(root);
        if self.try_set_roots(roots) {
            self.selected = Some(self.plant.roots.len() - 1);
        }
    }

    fn delete_root(&mut self, i: usize) {
        let mut roots = self.plant.roots.clone();
        roots.remove(i);
        if self.try_set_roots(roots) {
            self.selected = None;
            self.drag = None;
        }
    }

    /// Turn a real root into a pair (one unit above the axis) or a pair into one
    /// real root.
    fn toggle_pair(&mut self, i: usize) {
        let mut roots = self.plant.roots.clone();
        let r = &mut roots[i];
        r.pair = !r.pair;
        r.im = if r.pair { 1.0 } else { 0.0 };
        self.try_set_roots(roots);
    }

    /// Recompute the analysis if the plant or gain changed.
    fn refresh(&mut self) {
        if !self.stale() {
            return;
        }
        self.analysed = (self.plant.clone(), self.k.to_bits());
        match Analysis::new(&self.plant, self.k) {
            Ok(a) => self.analysis = a,
            Err(e) => self.message = Some(format!("analysis failed: {e}")),
        }
    }

    /// The plant or gain changed since the last analysis.
    fn stale(&self) -> bool {
        self.analysed.0 != self.plant || self.analysed.1 != self.k.to_bits()
    }

    // ---------------------------------------------------------------- controls

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Pole-zero playground");
        ui.label(
            "Drag poles (×) and zeros (o). Real roots slide along the axis; pairs move \
             as conjugates. Right-click the plane to add or remove roots.",
        );
        if let Some(m) = &self.message {
            ui.colored_label(RED, m);
        }
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Preset");
            let mut chosen = None;
            egui::ComboBox::from_id_salt("preset")
                .width(250.0)
                .selected_text(self.presets[self.preset].name)
                .show_ui(ui, |ui| {
                    for (i, p) in self.presets.iter().enumerate() {
                        if ui.selectable_label(i == self.preset, p.name).clicked() {
                            chosen = Some(i);
                        }
                    }
                });
            if let Some(i) = chosen {
                self.challenge = None;
                self.load_preset(i);
            }
        });
        ui.label(RichText::new(self.presets[self.preset].note).italics());
        if ui.button("Reset preset").clicked() {
            self.load_preset(self.preset);
        }

        ui.separator();
        self.challenge_ui(ui);
        ui.separator();
        self.roots_ui(ui);
        ui.separator();

        ui.strong("Feedback");
        ui.add(
            egui::Slider::new(&mut self.k, 0.01..=1000.0)
                .logarithmic(true)
                .text("gain k"),
        )
        .on_hover_text("Unity negative feedback around k·G(s): T = kG / (1 + kG).");
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_open, RichText::new("plant step").color(BLUE));
            ui.checkbox(
                &mut self.show_closed,
                RichText::new("closed-loop step").color(ORANGE),
            );
        });
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.show_locus, "root locus");
            ui.checkbox(&mut self.show_zeta, "ζ guides");
            if ui.button("Fit view").clicked() {
                self.fit_view = true;
            }
        });

        ui.separator();
        self.readouts(ui);
    }

    fn challenge_ui(&mut self, ui: &mut egui::Ui) {
        ui.strong("Challenges");
        ui.horizontal_wrapped(|ui| {
            for i in 0..self.challenges.len() {
                let c = self.challenges[i];
                if ui
                    .selectable_label(self.challenge == Some(i), c.name)
                    .clicked()
                {
                    self.challenge = Some(i);
                    self.load_preset(c.preset);
                }
            }
        });
        if let Some(i) = self.challenge {
            let c = self.challenges[i];
            ui.label(c.goal);
            if (c.check)(&self.analysis) {
                ui.label(RichText::new("Solved!").color(GREEN).strong().size(18.0));
            } else {
                ui.label(RichText::new("Not yet…").color(GRAY));
            }
        }
    }

    fn roots_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Plant");
            ui.label(format_tf(&self.plant));
        });
        ui.horizontal(|ui| {
            if ui.button("+ pole").clicked() {
                self.add_root(Root::pole(-2.0));
            }
            if ui.button("+ pole pair").clicked() {
                self.add_root(Root::pole_pair(-1.0, 1.0));
            }
            if ui.button("+ zero").clicked() {
                self.add_root(Root::zero(-3.0));
            }
            if ui.button("+ zero pair").clicked() {
                self.add_root(Root::zero_pair(-2.0, 2.0));
            }
        });

        let mut delete = None;
        let mut toggle = None;
        let mut edited = None;
        egui::Grid::new("roots")
            .num_columns(5)
            .striped(true)
            .show(ui, |ui| {
                ui.label("");
                ui.label("real");
                ui.label("± imag");
                ui.label("");
                ui.label("");
                ui.end_row();
                for (i, r) in self.plant.roots.iter().enumerate() {
                    let (sym, color) = match r.kind {
                        Kind::Pole => ("×", BLUE),
                        Kind::Zero => ("o", BLUE),
                    };
                    let text = RichText::new(sym).color(color).strong();
                    let text = if self.selected == Some(i) {
                        text.background_color(Color32::from_gray(220))
                    } else {
                        text
                    };
                    ui.label(text);
                    let mut root = *r;
                    let mut changed = ui
                        .add(
                            egui::DragValue::new(&mut root.re)
                                .speed(0.02)
                                .max_decimals(3),
                        )
                        .changed();
                    if root.pair {
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut root.im)
                                    .speed(0.02)
                                    .range(0.0..=f64::INFINITY)
                                    .max_decimals(3),
                            )
                            .changed();
                    } else {
                        ui.label("");
                    }
                    if changed {
                        edited = Some((i, root));
                    }
                    if ui
                        .small_button(if r.pair { "make real" } else { "make pair" })
                        .clicked()
                    {
                        toggle = Some(i);
                    }
                    if ui.small_button("delete").clicked() {
                        delete = Some(i);
                    }
                    ui.end_row();
                }
            });
        if let Some((i, root)) = edited {
            self.plant.roots[i] = root;
        }
        if let Some(i) = toggle {
            self.toggle_pair(i);
        }
        if let Some(i) = delete {
            self.delete_root(i);
        }

        let normalizable = self.plant.dc_normalizable();
        ui.horizontal(|ui| {
            ui.add_enabled(
                normalizable,
                egui::Checkbox::new(&mut self.plant.normalize_dc, "scale |K| so |G(0)| = 1"),
            )
            .on_disabled_hover_text("A pole or zero at the origin makes G(0) infinite or zero.");
            if self.plant.normalize_dc && normalizable {
                ui.checkbox(&mut self.plant.negative, "K < 0")
                    .on_hover_text(
                        "The sign of K is a modelling choice: (1 − s) rather than (s − 1). \
                     It decides which way raising k moves the closed-loop poles.",
                    );
            }
        });
        if !(self.plant.normalize_dc && normalizable) {
            ui.add(egui::Slider::new(&mut self.plant.gain, -100.0..=100.0).text("plant gain K"));
        }
    }

    fn readouts(&self, ui: &mut egui::Ui) {
        let a = &self.analysis;
        let badge = |ui: &mut egui::Ui, name: &str, stable: bool| {
            let (text, color) = if stable {
                ("stable", GREEN)
            } else {
                ("unstable", RED)
            };
            ui.horizontal(|ui| {
                ui.label(name);
                ui.label(RichText::new(text).color(color).strong());
            });
        };
        badge(ui, "Plant G:", a.open_loop_stable());
        badge(ui, "Closed loop T:", a.closed_loop_stable());
        let dc = a.g.eval(C64::new(0.0, 0.0));
        if dc.re.is_finite() {
            ui.label(format!("G(0) = {}", fmt_num(dc.re)));
        } else {
            ui.label("G(0) = ∞ (integrator)");
        }

        ui.add_space(4.0);
        egui::Grid::new("step-info")
            .num_columns(3)
            .striped(true)
            .show(ui, |ui| {
                ui.label("step response");
                ui.label(RichText::new("plant").color(BLUE));
                ui.label(RichText::new("closed loop").color(ORANGE));
                ui.end_row();
                let rows: [InfoRow; 5] = [
                    ("final value", |i| format!("{:.3}", i.final_value)),
                    ("overshoot", |i| format!("{:.1} %", i.overshoot_pct)),
                    ("undershoot", |i| format!("{:.1} %", i.undershoot_pct)),
                    ("rise time 10–90 %", |i| fmt_time(i.rise_time)),
                    ("settling time 2 %", |i| fmt_time(i.settling_time)),
                ];
                for (name, f) in rows {
                    ui.label(name);
                    for info in [a.open_step.info, a.closed_step.info] {
                        ui.label(info.as_ref().map_or_else(|| "—".to_string(), f));
                    }
                    ui.end_row();
                }
            });

        ui.add_space(4.0);
        if let Some(d) = a.dominant {
            ui.label(format!(
                "Slowest closed-loop pole {}: ζ = {:.3}, ωn = {:.3} rad/s",
                fmt_c(d.pole),
                d.zeta,
                d.omega_n
            ));
        }
        let mut poles = String::new();
        for p in &a.closed_poles {
            if p.im >= 0.0 {
                let _ = write!(poles, "{}   ", fmt_c(*p));
            }
        }
        ui.label(format!("Closed-loop poles: {poles}"));

        ui.add_space(4.0);
        ui.strong("Margins of the loop k·G");
        let m = &a.margins;
        ui.label(m.gain_margin().map_or_else(
            || "gain margin: ∞ (phase never reaches −180°)".to_string(),
            |gm| {
                format!(
                    "gain margin: {:.2} dB at ω = {:.3} rad/s",
                    20.0 * gm.value.log10(),
                    gm.omega
                )
            },
        ));
        ui.label(m.phase_margin().map_or_else(
            || "phase margin: ∞ (|k·G| never crosses 1)".to_string(),
            |pm| {
                format!(
                    "phase margin: {:.1}° at ω = {:.3} rad/s",
                    pm.value, pm.omega
                )
            },
        ));
        ui.label(format!(
            "distance from −1 (stability margin): {:.3}",
            m.stability.value
        ));
        if !a.open_loop_stable() {
            ui.label(
                RichText::new(
                    "The plant is unstable, so these margins do not tell the whole story: \
                     check the closed-loop poles.",
                )
                .italics()
                .color(GRAY),
            );
        }
    }

    // ---------------------------------------------------------- complex plane

    fn s_plane(&mut self, ui: &mut egui::Ui, height: f32) {
        let a = &self.analysis;
        let (show_locus, show_zeta) = (self.show_locus, self.show_zeta);
        // Fit only once the analysis matches the plant (a preset loaded this frame
        // is analysed on the next).
        let fit = (self.fit_view && !self.stale()).then(|| fit_bounds(a));
        if fit.is_some() {
            self.fit_view = false;
        }
        let plant = &mut self.plant;
        let mut hover = None;
        let mut drag = self.drag;
        let mut selected = self.selected;
        let mut menu_request = None;
        let mut moved = false;

        let response = Plot::new("s-plane")
            .height(height)
            .data_aspect(1.0)
            .legend(Legend::default())
            .allow_drag(self.hover.is_none() && self.drag.is_none())
            .allow_boxed_zoom(false)
            .allow_double_click_reset(false)
            .auto_bounds([false, false])
            .default_x_bounds(-5.0, 2.0)
            .default_y_bounds(-3.0, 3.0)
            .x_axis_label("Re s")
            .y_axis_label("Im s")
            .label_formatter(|h| {
                let p = hover_point(h);
                let sign = if p.y < 0.0 { '−' } else { '+' };
                Some(format!("s = {:.3} {sign} {:.3}i", p.x, p.y.abs()))
            })
            .show(ui, |p| {
                if let Some(b) = fit {
                    p.set_plot_bounds(b);
                }
                let resp = p.response().clone();
                let per_px = p.transform().dvalue_dpos();
                let pointer = p.pointer_coordinate();

                // Which marker is under the pointer?
                if let Some(pos) = resp.hover_pos() {
                    let mut best = (PICK_PX, None);
                    for (i, r) in plant.roots.iter().enumerate() {
                        for lower in [false, true] {
                            if lower && !r.pair {
                                continue;
                            }
                            let y = if lower { -r.im } else { r.im };
                            let d = p.screen_from_plot(PlotPoint::new(r.re, y)).distance(pos);
                            if d < best.0 {
                                best = (d, Some((i, lower)));
                            }
                        }
                    }
                    hover = best.1;
                }
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    drag = hover;
                    if let Some((i, _)) = drag {
                        selected = Some(i);
                    }
                }
                if let (Some((i, lower)), Some(pc)) = (drag, pointer)
                    && resp.dragged_by(egui::PointerButton::Primary)
                {
                    let r = &mut plant.roots[i];
                    let snap_x = SNAP_PX * per_px[0].abs();
                    let snap_y = SNAP_PX * per_px[1].abs();
                    r.re = if pc.x.abs() < snap_x { 0.0 } else { pc.x };
                    if r.pair {
                        let im = if lower { -pc.y } else { pc.y };
                        r.im = if im.abs() < snap_y { 0.0 } else { im.abs() };
                    }
                    moved = true;
                }
                if resp.drag_stopped() {
                    drag = None;
                }
                if resp.clicked() {
                    selected = hover.map(|(i, _)| i);
                }
                if resp.secondary_clicked()
                    && let Some(pc) = pointer
                {
                    menu_request = Some((pc, hover));
                }

                draw_s_plane(p, a, plant, selected, show_locus, show_zeta);
            });

        self.hover = hover;
        self.drag = drag;
        self.selected = selected;
        if let Some(m) = menu_request {
            self.menu = Some(m);
        }
        if moved {
            self.message = None;
        }
        response.response.context_menu(|ui| self.context_menu(ui));
    }

    fn context_menu(&mut self, ui: &mut egui::Ui) {
        let Some((pc, target)) = self.menu else {
            ui.close();
            return;
        };
        if let Some((i, _)) = target {
            let Some(&r) = self.plant.roots.get(i) else {
                ui.close();
                return;
            };
            {
                let what = match r.kind {
                    Kind::Pole => "pole",
                    Kind::Zero => "zero",
                };
                if ui.button(format!("Delete this {what}")).clicked() {
                    self.delete_root(i);
                    ui.close();
                }
                let label = if r.pair {
                    format!("Make it one real {what}")
                } else {
                    format!("Split into a complex {what} pair")
                };
                if ui.button(label).clicked() {
                    self.toggle_pair(i);
                    ui.close();
                }
            }
        } else {
            {
                let (x, y) = (pc.x, pc.y.abs());
                let near_axis = y < 0.15;
                let add = |ui: &mut egui::Ui, text: String| ui.button(text).clicked();
                if add(ui, format!("Add real pole at {x:.2}")) {
                    self.add_root(Root::pole(x));
                    ui.close();
                }
                if add(ui, format!("Add real zero at {x:.2}")) {
                    self.add_root(Root::zero(x));
                    ui.close();
                }
                if !near_axis {
                    if add(ui, format!("Add pole pair at {x:.2} ± {y:.2}i")) {
                        self.add_root(Root::pole_pair(x, y));
                        ui.close();
                    }
                    if add(ui, format!("Add zero pair at {x:.2} ± {y:.2}i")) {
                        self.add_root(Root::zero_pair(x, y));
                        ui.close();
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ time/freq

    fn step_plot(&self, ui: &mut egui::Ui, height: f32) {
        let a = &self.analysis;
        let series = |y: &[f64]| -> PlotPoints<'static> {
            a.t.iter().zip(y).map(|(&t, &v)| [t, v]).collect()
        };
        let dashed = LineStyle::Dashed { length: 6.0 };
        Plot::new("step")
            .height(height)
            .legend(Legend::default())
            .x_axis_label("t (s)")
            .y_axis_label("step response")
            .auto_bounds([true, true])
            .show(ui, |p| {
                p.hline(HLine::new("", 0.0).color(GRAY).width(0.5));
                for (show, resp, name, color) in [
                    (self.show_open, &a.open_step, "plant G", BLUE),
                    (self.show_closed, &a.closed_step, "closed loop T", ORANGE),
                ] {
                    if !show {
                        continue;
                    }
                    p.line(Line::new(name, series(&resp.y)).color(color).width(2.0));
                    if let Some(info) = resp.info {
                        p.hline(
                            HLine::new("", info.final_value)
                                .color(color)
                                .style(dashed)
                                .width(1.0),
                        );
                        if let Some(ts) = info.settling_time {
                            p.vline(VLine::new("", ts).color(color).style(dashed).width(1.0));
                        }
                    }
                }
            });
    }

    fn bode_plots(&self, ui: &mut egui::Ui, height: f32) {
        let b = &self.analysis.bode;
        let m = &self.analysis.margins;
        let link = ui.scope_id().with("bode-x");
        let pts = |y: &[f64]| -> PlotPoints<'static> {
            b.log_omega.iter().zip(y).map(|(&x, &v)| [x, v]).collect()
        };
        let dashed = LineStyle::Dashed { length: 6.0 };
        Plot::new("bode-mag")
            .height(height)
            .link_axis(link, [true, false])
            .x_grid_spacer(decade_marks)
            .x_axis_formatter(fmt_decade)
            .y_axis_label("|k·G| (dB)")
            .label_formatter(|h| {
                let p = hover_point(h);
                Some(format!("ω = {:.3} rad/s\n{:.1} dB", 10f64.powf(p.x), p.y))
            })
            .show(ui, |p| {
                p.hline(HLine::new("", 0.0).color(GRAY));
                p.line(Line::new("|k·G|", pts(&b.mag_db)).color(BLUE).width(2.0));
                if let Some(pm) = m.phase_margin() {
                    p.vline(VLine::new("", pm.omega.log10()).color(GREEN).style(dashed));
                }
                if let Some(gm) = m.gain_margin() {
                    p.vline(VLine::new("", gm.omega.log10()).color(ORANGE).style(dashed));
                }
            });
        Plot::new("bode-phase")
            .height(height)
            .link_axis(link, [true, false])
            .x_grid_spacer(decade_marks)
            .x_axis_formatter(fmt_decade)
            .x_axis_label("ω (rad/s)")
            .y_axis_label("phase of k·G (°)")
            .label_formatter(|h| {
                let p = hover_point(h);
                Some(format!("ω = {:.3} rad/s\n{:.1}°", 10f64.powf(p.x), p.y))
            })
            .show(ui, |p| {
                p.hline(HLine::new("", -180.0).color(GRAY));
                p.line(
                    Line::new("phase of k·G", pts(&b.phase_deg))
                        .color(BLUE)
                        .width(2.0),
                );
                if let Some(pm) = m.phase_margin() {
                    p.vline(
                        VLine::new(format!("PM {:.0}°", pm.value), pm.omega.log10())
                            .color(GREEN)
                            .style(dashed),
                    );
                }
                if let Some(gm) = m.gain_margin() {
                    p.vline(
                        VLine::new(
                            format!("GM {:.1} dB", 20.0 * gm.value.log10()),
                            gm.omega.log10(),
                        )
                        .color(ORANGE)
                        .style(dashed),
                    );
                }
            })
            .response
            .on_hover_text_at_pointer(
                "Green: gain crossover (phase margin). Orange: phase crossover (gain margin).",
            );
    }
}

impl eframe::App for PoleZeroApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if let Some(i) = self.selected
            && i < self.plant.roots.len()
            && ui.input(|inp| inp.key_pressed(Key::Delete) || inp.key_pressed(Key::Backspace))
        {
            self.delete_root(i);
        }
        if self.selected.is_some_and(|i| i >= self.plant.roots.len()) {
            self.selected = None;
        }
        self.refresh();

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(400.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let h = ui.available_height();
            ui.columns(2, |cols| {
                self.s_plane(&mut cols[0], h - 10.0);
                let ui = &mut cols[1];
                let plot_h = (h - 30.0) / 3.0;
                self.step_plot(ui, plot_h);
                self.bode_plots(ui, plot_h);
            });
        });
        // Re-analyse right away after a drag moved a root.
        if self.drag.is_some() || self.stale() {
            ui.ctx().request_repaint();
        }
    }
}

/// Everything drawn in the complex plane.
fn draw_s_plane(
    p: &mut PlotUi<'_>,
    a: &Analysis,
    plant: &Plant,
    selected: Option<usize>,
    show_locus: bool,
    show_zeta: bool,
) {
    const FAR: f64 = 1e4;
    p.polygon(
        Polygon::new(
            "unstable (Re s > 0)",
            PlotPoints::from(vec![[0.0, -FAR], [FAR, -FAR], [FAR, FAR], [0.0, FAR]]),
        )
        .fill_color(Color32::from_rgba_unmultiplied(220, 60, 60, 22))
        .stroke(egui::Stroke::NONE),
    );
    p.hline(HLine::new("", 0.0).color(GRAY).width(1.0));
    p.vline(VLine::new("", 0.0).color(GRAY).width(1.0));

    if show_zeta {
        let b = p.plot_bounds();
        let reach = (-b.min()[0]).min(b.max()[1]).max(0.5) * 0.85;
        for zeta in ZETA_GUIDES {
            let (c, s) = (zeta, (1.0 - zeta * zeta).sqrt());
            let ray = |sign: f64| -> PlotPoints<'static> {
                PlotPoints::from(vec![[0.0, 0.0], [-FAR * c, sign * FAR * s]])
            };
            let guide = Color32::from_gray(200);
            p.line(Line::new("", ray(1.0)).color(guide).width(1.0));
            p.line(Line::new("", ray(-1.0)).color(guide).width(1.0));
            p.text(Text::new(
                "",
                PlotPoint::new(-reach * c, reach * s),
                RichText::new(format!("ζ={zeta}"))
                    .color(Color32::from_gray(150))
                    .size(11.0),
            ));
        }
    }

    if show_locus {
        for branch in &a.locus {
            p.line(
                Line::new(
                    "root locus (k from 0 to ∞)",
                    PlotPoints::from(branch.clone()),
                )
                .color(LOCUS)
                .width(2.0),
            );
        }
    }

    let pts = |v: &[C64]| -> PlotPoints<'static> { v.iter().map(|z| [z.re, z.im]).collect() };
    p.points(
        Points::new("closed-loop poles", pts(&a.closed_poles))
            .shape(MarkerShape::Circle)
            .filled(true)
            .radius(5.0)
            .color(ORANGE),
    );
    // Markers follow the plant as edited (the analysis may lag one frame).
    p.points(
        Points::new("plant poles", pts(&plant.values(Kind::Pole)))
            .shape(MarkerShape::Cross)
            .radius(8.0)
            .color(BLUE),
    );
    p.points(
        Points::new("plant zeros", pts(&plant.values(Kind::Zero)))
            .shape(MarkerShape::Circle)
            .filled(false)
            .radius(7.0)
            .color(BLUE),
    );
    if let Some(r) = selected.and_then(|i| plant.roots.get(i)) {
        p.points(
            Points::new("", pts(&r.values()))
                .shape(MarkerShape::Square)
                .filled(false)
                .radius(11.0)
                .color(Color32::BLACK),
        );
    }
}

/// Bounds that show every plant root and closed-loop pole, plus the origin.
fn fit_bounds(a: &Analysis) -> PlotBounds {
    let (mut x0, mut x1, mut y1) = (-1.0_f64, 1.0_f64, 1.0_f64);
    for z in a
        .open_poles
        .iter()
        .chain(&a.open_zeros)
        .chain(&a.closed_poles)
    {
        x0 = x0.min(z.re);
        x1 = x1.max(z.re);
        y1 = y1.max(z.im.abs());
    }
    let pad = 0.25 * (x1 - x0).max(2.0 * y1);
    PlotBounds::from_min_max([x0 - pad, -y1 - pad], [x1 + pad, y1 + pad])
}

/// Grid marks for a `log10 ω` axis: decades, plus 2…9 within each decade.
#[expect(
    clippy::needless_pass_by_value,
    reason = "egui_plot's grid spacer signature takes the input by value"
)]
fn decade_marks(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    let mut marks = Vec::new();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log10 frequencies are small"
    )]
    let (first, last) = (lo.floor() as i32, hi.ceil() as i32);
    for d in first..=last {
        let base = f64::from(d);
        marks.push(GridMark {
            value: base,
            step_size: 1.0,
        });
        for m in 2..10 {
            let v = base + f64::from(m).log10();
            if (lo..=hi).contains(&v) {
                marks.push(GridMark {
                    value: v,
                    step_size: 0.1,
                });
            }
        }
    }
    marks
}

/// Label decades of a `log10 ω` axis as frequencies; leave the minor marks blank.
fn fmt_decade(mark: GridMark, range: &RangeInclusive<f64>) -> String {
    if mark.step_size < 1.0 || !range.contains(&mark.value) {
        return String::new();
    }
    let w = 10f64.powf(mark.value);
    if (1e-3..1e4).contains(&w) {
        let s = format!("{w:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("1e{:.0}", mark.value)
    }
}

/// `G(s)` as a product of factors, e.g. `1.25 (s + 4) / (s² + 2s + 5)`.
fn format_tf(plant: &Plant) -> String {
    let factors = |kind: Kind| -> String {
        let parts: Vec<String> = plant
            .roots
            .iter()
            .filter(|r| r.kind == kind)
            .map(format_factor)
            .collect();
        if parts.is_empty() {
            "1".into()
        } else {
            parts.join("")
        }
    };
    format!(
        "G(s) = {} · {} / {}",
        fmt_num(plant.effective_gain()),
        factors(Kind::Zero),
        factors(Kind::Pole)
    )
}

fn format_factor(r: &Root) -> String {
    let signed = |v: f64| {
        if v < 0.0 {
            format!(" − {}", fmt_num(-v))
        } else {
            format!(" + {}", fmt_num(v))
        }
    };
    if r.pair {
        let b = -2.0 * r.re;
        let c = r.re * r.re + r.im * r.im;
        let lin = if b.abs() < 1e-12 {
            String::new()
        } else {
            format!("{}s", signed(b))
        };
        format!("(s²{lin}{})", signed(c))
    } else if r.re == 0.0 {
        "s".into()
    } else {
        format!("(s{})", signed(-r.re))
    }
}

fn fmt_num(v: f64) -> String {
    let s = format!("{v:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn fmt_c(z: C64) -> String {
    if z.im.abs() < 1e-9 {
        fmt_num(z.re)
    } else {
        format!("{} ± {}i", fmt_num(z.re), fmt_num(z.im.abs()))
    }
}

fn fmt_time(t: Option<f64>) -> String {
    t.map_or_else(|| "—".into(), |t| format!("{t:.3} s"))
}

/// The plot coordinate a hover label refers to.
fn hover_point(h: &HoverPosition<'_>) -> PlotPoint {
    match h {
        HoverPosition::NearDataPoint { position, .. } | HoverPosition::Elsewhere { position } => {
            *position
        }
    }
}
