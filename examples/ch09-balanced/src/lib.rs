//! Shared setup for the Chapter 9 examples: the book's test systems and
//! impulse-response plotting.

use std::path::PathBuf;

use anyhow::Context;
use skeg_lab::Mat;
use skeg_lab::control::Discrete;
use skeg_lab::core::matlab::load_mat;
use skeg_lab::plot::{Figure, LinePlot, Series};

/// Load a discrete-time test system (`A`, `B`, `C`, `D`, sample period 1) from
/// the book's `DATA/` folder: `testSys_ABCD.mat` is the random 100-state,
/// 2-input, 2-output system of Figs. 9.3–9.7 (MATLAB's `drss`), and
/// `testSys_Fig9p5_ABCD.mat` the 10-state SISO system of Fig. 9.5.
///
/// # Errors
///
/// If the file is missing (run `git submodule update --init`) or malformed.
pub fn load_test_system(file: &str) -> anyhow::Result<Discrete> {
    let path = skeg_lab_examples::data_path(file);
    let mat = load_mat(&path).with_context(|| format!("loading {}", path.display()))?;
    Ok(Discrete::new(
        mat.matrix("A")?,
        mat.matrix("B")?,
        mat.matrix("C")?,
        mat.matrix("D")?,
        1.0,
    )?)
}

/// Output figure path under `output/ch09/`.
pub fn figure_path(name: &str) -> PathBuf {
    skeg_lab_examples::output_path("ch09", &format!("{name}.png"))
}

/// Staircase coordinates for a sampled signal `y_k` at `t = t0 + k`, like
/// MATLAB's `stairs`: each value is held until the next sample.
pub fn stairs(t0: f64, y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut ts = Vec::with_capacity(2 * y.len());
    let mut ys = Vec::with_capacity(2 * y.len());
    for (k, &v) in y.iter().enumerate() {
        let t = t0 + k as f64;
        ts.extend([t, t + 1.0]);
        ys.extend([v, v]);
    }
    (ts, ys)
}

/// Entry `(i, j)` of each Markov parameter: output `i`'s response to a pulse
/// in input `j`.
pub fn channel(markov: &[Mat], i: usize, j: usize) -> Vec<f64> {
    markov.iter().map(|m| m[(i, j)]).collect()
}

/// Impulse responses of several models on a grid of panels, one per
/// input/output pair (rows: outputs, columns: inputs), like Figs. 9.4 and 9.7.
/// The first model is drawn widest so the others can be seen on top of it.
pub fn impulse_grid(title: &str, models: &[(&str, &Discrete)], steps: usize) -> Figure {
    let (p, q) = (models[0].1.n_outputs(), models[0].1.n_inputs());
    let responses: Vec<Vec<Mat>> = models.iter().map(|(_, m)| m.markov(steps)).collect();
    let mut fig = Figure::new(p, q).title(title).panel_size(560, 360);
    for i in 0..p {
        for j in 0..q {
            let mut plot = LinePlot::new()
                .title(format!("y{} from u{}", i + 1, j + 1))
                .x_range(0.0, steps as f64);
            if i + 1 == p {
                plot = plot.x_label("t");
            }
            for (k, ((name, _), h)) in models.iter().zip(&responses).enumerate() {
                let (t, y) = stairs(0.0, &channel(h, i, j));
                let width = [3, 2, 1].get(k).copied().unwrap_or(1);
                let mut s = Series::line(&t, &y).width(width);
                if i == 0 && j + 1 == q {
                    s = s.label(*name);
                }
                if k > 0 {
                    s = s.dashed();
                }
                plot = plot.series(s);
            }
            fig = fig.panel(plot);
        }
    }
    fig
}

/// Largest absolute difference between two impulse responses.
pub fn max_markov_error(a: &[Mat], b: &[Mat]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| {
            (0..x.nrows())
                .flat_map(move |i| (0..x.ncols()).map(move |j| (x[(i, j)] - y[(i, j)]).abs()))
        })
        .fold(0.0, f64::max)
}
