//! Section 9.3, Figs. 9.6 and 9.7: system identification of the book's
//! 100-state test system from input–output data only (`CH09_SEC03_ERA_OKID`).
//!
//! * ERA: build an order-10 model from 52 samples of the impulse response
//!   (`m_c = m_o = 25`), with no access to `A`, `B`, `C` or an adjoint.
//! * ERA/OKID: drive the system with 200 samples of random input, let OKID
//!   recover the first 51 impulse-response samples from that data, then run ERA
//!   on them.
//!
//! ERA balances the same empirical Gramians as BPOD, so the ERA model should
//! track the full impulse response as well as the BPOD model of
//! `balanced_truncation` does.
//!
//! Run: `cargo run -p ch09-balanced --bin era_okid`

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use skeg_lab::Mat;
use skeg_lab::plot::{Figure, LinePlot, Series};
use skeg_lab::sysid::{era, okid};

use ch09_balanced::{figure_path, impulse_grid, load_test_system, max_markov_error, stairs};

fn main() -> anyhow::Result<()> {
    let sys = load_test_system("testSys_ABCD.mat")?;
    let r = 10;

    // ERA from the impulse response: samples 0..=51 (t = 0:(5r+1) in the book).
    let h = sys.markov(5 * r + 2);
    let mco = (h.len() - 1) / 2;
    let sys_era = era(&h, mco, mco, r, 1.0)?;
    println!(
        "ERA: Hankel matrix {}×{} blocks, first singular values {:.3?}",
        mco,
        mco,
        &sys_era.hsv[..12]
    );

    // OKID from a random-input experiment.
    let mut rng = StdRng::seed_from_u64(9);
    let m = 200;
    let u = Mat::from_fn(sys.n_inputs(), m, |_, _| StandardNormal.sample(&mut rng));
    let y = sys.simulate(u.as_ref(), &vec![0.0; sys.n_states()])?.y;
    let h_okid = okid(y.as_ref(), u.as_ref(), 5 * r, 1e-3)?;
    let truth = sys.markov(h_okid.len());
    println!(
        "OKID: {} Markov parameters from {m} random samples, max error {:.4} (largest |h| = {:.3})",
        h_okid.len(),
        max_markov_error(&truth, &h_okid),
        max_markov_error(&truth, &vec![Mat::zeros(2, 2); truth.len()])
    );
    let mco = (h_okid.len() - 1) / 2;
    let sys_okid = era(&h_okid, mco, mco, r, 1.0)?;

    let steps = 100;
    for (name, model) in [("ERA", &sys_era.model), ("ERA/OKID", &sys_okid.model)] {
        println!(
            "{name:<9} r = {r}: max impulse error over {steps} steps = {:.4}, stable: {}",
            max_markov_error(&sys.markov(steps), &model.markov(steps)),
            model.is_stable()?
        );
    }

    // Fig. 9.6: the data OKID sees.
    let mut inputs = LinePlot::new().title("Inputs (Fig. 9.6)").y_label("u");
    let mut outputs = LinePlot::new().title("Outputs").x_label("t").y_label("y");
    for i in 0..2 {
        let row = |m: &Mat| (0..m.ncols()).map(|k| m[(i, k)]).collect::<Vec<f64>>();
        let (t, ui) = stairs(0.0, &row(&u));
        inputs = inputs.series(Series::line(&t, &ui).width(1).label(format!("u{}", i + 1)));
        let (t, yi) = stairs(0.0, &row(&y));
        outputs = outputs.series(Series::line(&t, &yi).width(1).label(format!("y{}", i + 1)));
    }
    let path = figure_path("fig9_6_okid_data");
    Figure::new(2, 1)
        .panel_size(900, 320)
        .panel(inputs)
        .panel(outputs)
        .save(&path)?;
    println!("Wrote {}", path.display());

    // Fig. 9.7
    let path = figure_path("fig9_7_era_okid");
    impulse_grid(
        "Impulse responses: full model vs. identified models (Fig. 9.7)",
        &[
            ("Full model, n = 100", &sys),
            ("ERA, r = 10", &sys_era.model),
            ("ERA/OKID, r = 10", &sys_okid.model),
        ],
        60,
    )
    .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
