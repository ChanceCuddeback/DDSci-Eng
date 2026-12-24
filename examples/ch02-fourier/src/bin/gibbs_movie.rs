//! Section 2.1: the Gibbs phenomenon as an animation (the notebook's
//! `CH02_SEC01_2_Gibbs_Movie`): partial Fourier sums of a square wave on `[0, 10]`
//! with 0 to 100 terms, one frame per term.
//!
//! Run: `cargo run -p ch02-fourier --bin gibbs_movie` (writes `output/ch02/gibbs_movie.gif`)

use ch02_fourier::{figure_path, square_wave};
use skeg_lab::plot::plotters::style::{BLACK, RGBColor};
use skeg_lab::plot::{Animation, Figure, LinePlot, Series};
use skeg_lab::spectral::FourierSeries;
use skeg_lab_examples::timed;

fn main() -> anyhow::Result<()> {
    let sq = square_wave(10.0);
    let kmax = 100;
    let fs = FourierSeries::from_samples(&sq.x, &sq.f, sq.period, kmax);

    let anim = timed("render 101 frames", || {
        (0..=kmax).fold(Animation::new(50), |anim, k| {
            let s = fs.partial_sum(&sq.x, k);
            anim.frame(
                Figure::new(1, 1).panel_size(720, 400).panel(
                    LinePlot::new()
                        .title(format!("Square wave and its Fourier series, K = {k}"))
                        .x_label("x")
                        .x_range(0.0, 10.0)
                        .y_range(-0.2, 1.2)
                        .series(Series::line(&sq.x, &sq.f).color(BLACK))
                        .series(Series::line(&sq.x, &s).color(RGBColor(213, 94, 0))),
                ),
            )
        })
    });
    let path = figure_path("gibbs_movie.gif");
    timed("encode GIF", || anim.save(&path))?;
    println!("Wrote {} ({} frames)", path.display(), anim.len());
    Ok(())
}
