//! Section 6.2, Eq. 6.11: the standard activation (transfer) functions and their
//! derivatives, which backpropagation needs (Section 6.3). The radial basis function
//! `radbas` of Code 6.8 is included. The book has no figure for these; the notebooks
//! have no code for them.
//!
//! Run: `cargo run -p ch06-nn --bin activations`

use ch06_nn::figure_path;
use skeg_lab::core::grid::linspace;
use skeg_lab::nn::Activation;
use skeg_lab::plot::{Figure, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let x = linspace(-3.0, 3.0, 601);
    let mut f_plot = LinePlot::new()
        .title("Activation functions f(x) (Eq. 6.11)")
        .x_label("x")
        .y_label("f(x)")
        .y_range(-3.1, 3.1);
    let mut d_plot = LinePlot::new()
        .title("Derivatives f'(x)")
        .x_label("x")
        .y_label("f'(x)")
        .y_range(-1.0, 1.6);
    println!(
        "{:>10} {:>10} {:>10} {:>10}",
        "f", "f(-1)", "f(0.5)", "f'(0.5)"
    );
    for f in Activation::ELEMENTWISE {
        let label = format!("{f:?} ({})", f.matlab_name());
        let y: Vec<f64> = x.iter().map(|&v| f.eval(v)).collect();
        let dy: Vec<f64> = x.iter().map(|&v| f.derivative(v)).collect();
        f_plot = f_plot.series(Series::line(&x, &y).label(label.clone()).width(2));
        d_plot = d_plot.series(Series::line(&x, &dy).label(label).width(2));
        println!(
            "{:>10} {:>10.4} {:>10.4} {:>10.4}",
            f.matlab_name(),
            f.eval(-1.0),
            f.eval(0.5),
            f.derivative(0.5)
        );
    }
    let path = figure_path("activations.png");
    Figure::new(1, 2)
        .panel_size(620, 480)
        .panel(f_plot)
        .panel(d_plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
