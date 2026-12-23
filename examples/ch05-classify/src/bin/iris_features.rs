//! Section 5.1, the Fisher iris features (Code 5.1, Fig. 5.1).
//!
//! * `fig5_1_iris.png`: sepal length, sepal width and petal width of the 150 irises
//!   (setosa green, versicolor magenta, virginica orange) in 3-D.
//!
//! The caption of Fig. 5.1 says the first three features are shown, but Code 5.1
//! (and the notebook) plot columns 1, 2 and 4; this follows the code. Per-class
//! means of all four features are printed.

use ch05_classify::{GREEN, MAGENTA, ORANGE, col, figure_path, load_iris, select};
use skeg_lab::plot::{Figure, Plot3d, Series3d};

fn main() -> anyhow::Result<()> {
    let meas = load_iris()?;
    let names = ["setosa", "versicolor", "virginica"];
    let colors = [GREEN, MAGENTA, ORANGE];
    let mut plot = Plot3d::new()
        .title("Fisher irises (Code 5.1)")
        .axis_labels("sepal length", "sepal width", "petal width")
        .view(-0.9, 0.35);
    for (c, name) in names.iter().enumerate() {
        let rows: Vec<usize> = (50 * c..50 * (c + 1)).collect();
        let x = select(meas.as_ref(), &rows, &[0, 1, 3]);
        let means: Vec<String> = (0..4)
            .map(|j| {
                let m = rows.iter().map(|&i| meas[(i, j)]).sum::<f64>() / 50.0;
                format!("{m:.3}")
            })
            .collect();
        println!(
            "{name:>10}: mean [sepal L, sepal W, petal L, petal W] = [{}]",
            means.join(", ")
        );
        plot = plot.series(
            Series3d::points(
                &col(x.as_ref(), 0),
                &col(x.as_ref(), 1),
                &col(x.as_ref(), 2),
            )
            .color(colors[c])
            .label(*name),
        );
    }
    let path = figure_path("fig5_1_iris.png");
    Figure::new(1, 1)
        .panel_size(800, 700)
        .panel(plot)
        .save(&path)?;
    println!("wrote {}", path.display());
    Ok(())
}
