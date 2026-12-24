//! Section 9.3, Fig. 9.5: what OKID does. A clean impulse response (top) is
//! hard to measure in practice; OKID recovers it from the response to a burst
//! of random input (middle), which is easy to apply (`CH09_SEC03_Fig9p5`).
//!
//! The system is the book's 10-state SISO `testSys_Fig9p5_ABCD.mat`. The
//! bottom panel overlays the impulse response OKID extracts from the random
//! data on the true one.
//!
//! Run: `cargo run -p ch09-balanced --bin okid_impulse`

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use skeg_lab::Mat;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::sysid::okid;

use ch09_balanced::{channel, figure_path, load_test_system, max_markov_error, stairs};

/// A signal on `t = −10 … 99` (ten samples of rest before `t = 0`).
fn padded(v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; 10];
    out.extend_from_slice(v);
    out
}

fn panel(title: &str, label: &str, v: &[f64]) -> LinePlot {
    let (t, y) = stairs(-10.0, &padded(v));
    LinePlot::new()
        .title(title)
        .y_label(label)
        .x_range(-10.0, 100.0)
        .series(
            Series::line(&t, &y)
                .width(2)
                .color(skeg_lab::plot::plotters::style::RGBColor(0, 0, 0)),
        )
}

fn main() -> anyhow::Result<()> {
    let sys = load_test_system("testSys_Fig9p5_ABCD.mat")?;
    let n = 100;
    let x0 = vec![0.0; sys.n_states()];

    // Unit pulse at t = 0.
    let pulse = Mat::from_fn(1, n, |_, k| if k == 0 { 1.0 } else { 0.0 });
    let y_pulse = sys.simulate(pulse.as_ref(), &x0)?.output(0);

    // Random input for the first 50 samples, then rest.
    let mut rng = StdRng::seed_from_u64(5);
    let u = Mat::from_fn(1, n, |_, k| {
        if k < 50 {
            StandardNormal.sample(&mut rng)
        } else {
            0.0
        }
    });
    let y = sys.simulate(u.as_ref(), &x0)?.y;
    let u_row: Vec<f64> = (0..n).map(|k| u[(0, k)]).collect();
    let y_row: Vec<f64> = (0..n).map(|k| y[(0, k)]).collect();

    let l = 30;
    let h = okid(y.as_ref(), u.as_ref(), l, 1e-10)?;
    let truth = sys.markov(l + 1);
    println!(
        "OKID from {n} samples (l = {l}): max error in {} Markov parameters = {:.2e}",
        l + 1,
        max_markov_error(&truth, &h)
    );

    let (tt, yt) = stairs(0.0, &channel(&truth, 0, 0));
    let (to, yo) = stairs(0.0, &channel(&h, 0, 0));
    let path = figure_path("fig9_5_okid_impulse");
    Figure::new(3, 2)
        .panel_size(520, 260)
        .panel(panel(
            "Impulse experiment: u",
            "u",
            &(0..n).map(|k| pulse[(0, k)]).collect::<Vec<_>>(),
        ))
        .panel(panel("y", "y", &y_pulse))
        .panel(panel("Random-input experiment: u", "u", &u_row))
        .panel(panel("y", "y", &y_row))
        .panel(
            LinePlot::new()
                .title("Impulse response recovered by OKID")
                .x_label("t")
                .x_range(0.0, (l + 1) as f64)
                .series(Series::line(&tt, &yt).width(3).label("true"))
                .series(Series::line(&to, &yo).dashed().label("OKID")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
