//! Section 8.8, Eq. 8.85: right-half-plane zeros limit proportional gain.
//!
//! With `u = K(w_r − y)` the closed-loop poles are the roots of `D + K N`: they
//! start at the open-loop poles and, as `K` grows, move to the open-loop zeros.
//! Compare the minimum-phase `G = (2 + s)/((s+1)(s+3))` with its mirror image
//! `G = (2 − s)/((s+1)(s+3))`. Both have the same `|G(iω)|`, but for the second the
//! locus crosses into the right half-plane at `K = 4` (where
//! `s² + (4 − K)s + 3 + 2K` loses its middle coefficient), which is exactly
//! the gain margin found from the Bode data. The step responses show the
//! other signature of a RHP zero: the output first moves the wrong way.
//!
//! Run: `cargo run -p ch08-control --bin rhp_zero_root_locus`

use skeg_lab::control::{TransferFunction, margins, step};
use skeg_lab::core::grid::logspace;
use skeg_lab::plot::{Figure, LinePlot, PALETTE, Series};

use ch08_control::figure_path;

fn main() -> anyhow::Result<()> {
    let s = TransferFunction::s();
    let den = (&s + 1.0) * (&s + 3.0);
    let plants = [
        ("minimum phase, zero at −2", (2.0 + &s) / &den),
        ("non-minimum phase, zero at +2", (2.0 - &s) / &den),
    ];
    let one = TransferFunction::gain(1.0);
    let gains = logspace(-2.0, 2.5, 400);

    let mut locus = LinePlot::new()
        .title("Root locus of D + K N")
        .x_label("Re")
        .y_label("Im")
        .x_range(-8.0, 4.0)
        .y_range(-6.0, 6.0);
    let mut steps = LinePlot::new()
        .title("Closed-loop step responses")
        .x_label("Time (s)")
        .y_label("y");
    let (dt, n) = (0.01, 801);
    let t: Vec<f64> = (0..n).map(|i| i as f64 * dt).collect();
    for (p, (name, g)) in plants.iter().enumerate() {
        let gm = margins(g, &logspace(-2.0, 3.0, 2000)).gain_margin();
        match gm {
            Some(c) => println!(
                "{name}: gain margin K = {:.4} at ω = {:.4} (√11 = {:.4})",
                c.value,
                c.omega,
                11f64.sqrt()
            ),
            None => println!("{name}: no phase crossover, any K > 0 is stable"),
        }
        // Branches: sort each gain's two closed-loop poles by imaginary part.
        let mut branches = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        for &k in &gains {
            let mut poles = (k * g).feedback(&one).poles()?;
            poles.sort_by(|a, b| a.im.total_cmp(&b.im).then(a.re.total_cmp(&b.re)));
            for (b, pole) in branches.iter_mut().zip(&poles) {
                b.0.push(pole.re);
                b.1.push(pole.im);
            }
        }
        for (i, (re, im)) in branches.iter().enumerate() {
            let mut series = Series::points(re, im).color(PALETTE[p]).width(2);
            if i == 0 {
                series = series.label(*name);
            }
            locus = locus.series(series);
        }
        let zeros: Vec<_> = g.zeros()?;
        locus = locus.series(
            Series::points(&[zeros[0].re], &[0.0])
                .color(PALETTE[p])
                .width(7),
        );
        for k in [1.0, 3.0] {
            let y = step(&(k * g).feedback(&one).to_ss()?, 0, dt, n)?.output(0);
            let series = Series::line(&t, &y)
                .color(PALETTE[p])
                .label(format!("{name}, K = {k}"));
            steps = steps.series(if k > 2.0 { series.dashed() } else { series });
        }
    }
    locus = locus.series(
        Series::points(&[-1.0, -3.0], &[0.0, 0.0])
            .color(PALETTE[3])
            .width(6)
            .label("open-loop poles"),
    );

    let path = figure_path("rhp_zero_root_locus");
    Figure::new(1, 2)
        .panel_size(650, 520)
        .panel(locus)
        .panel(steps)
        .save(&path)?;
    println!("(large dots: the zeros the locus ends on)");
    println!("Wrote {}", path.display());
    Ok(())
}
