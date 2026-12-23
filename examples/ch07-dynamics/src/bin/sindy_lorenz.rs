//! Section 7.3 (Codes 7.1–7.2): `SINDy` identifies the Lorenz equations from data
//! (`CH07_SEC03_SINDY_Lorenz`).
//!
//! 5000 samples (`Δt = 0.01`) from `(−8, 8, 27)`; a library of the 20 monomials in
//! `x, y, z` up to degree 3; sequentially thresholded least squares with `λ = 0.025`.
//!
//! * With exact derivatives (as in the book and notebook), `SINDy` keeps exactly the 7
//!   terms of the Lorenz system, with coefficients correct to round-off.
//! * With derivatives estimated from the samples alone (fourth-order central
//!   differences), it still keeps the same 7 terms, with coefficients within 0.01%
//!   (for example `27.998` for `ρ = 28`).
//!
//! The identified model is then integrated from the same initial condition: it stays
//! on the true trajectory until about `t = 7` (several lobe switches) before chaos
//! separates the two, while its attractor is indistinguishable from the true one.
//!
//! Run: `cargo run --release -p ch07-dynamics --bin sindy_lorenz`

use ch07_dynamics::{figure_path, row, simulate, times};
use skeg_lab::Mat;
use skeg_lab::dynamics::Dynamics;
use skeg_lab::dynamics::systems::Lorenz;
use skeg_lab::plot::{Figure, LinePlot, Plot3d, Series, Series3d};
use skeg_lab::sysid::{Sindy, central_difference4, term_names};

const VARS: [&str; 3] = ["x", "y", "z"];

fn report(label: &str, model: &Sindy) {
    println!("\n{label}: {} nonzero terms", model.nnz());
    println!("{:>8} {:>12} {:>12} {:>12}", "term", "x'", "y'", "z'");
    for (i, name) in term_names(&VARS, model.order).iter().enumerate() {
        let c: Vec<f64> = (0..3).map(|j| model.xi[(i, j)]).collect();
        println!("{name:>8} {:>12.6} {:>12.6} {:>12.6}", c[0], c[1], c[2]);
    }
    for eq in model.equations(&VARS) {
        println!("  {eq}");
    }
}

fn main() -> anyhow::Result<()> {
    let sys = Lorenz::default();
    let (dt, m) = (0.01, 5000);
    let x0 = [-8.0, 8.0, 27.0];
    let x = simulate(&sys, &x0, dt, m, 100);

    // Exact derivatives from the vector field, as in Code 7.2.
    let mut dx = Mat::zeros(3, m);
    let mut buf = [0.0; 3];
    for k in 0..m {
        sys.rhs(0.0, &[x[(0, k)], x[(1, k)], x[(2, k)]], &[], &mut buf);
        for i in 0..3 {
            dx[(i, k)] = buf[i];
        }
    }
    let exact = Sindy::fit(x.as_ref(), dx.as_ref(), 3, 0.025)?;
    report("Exact derivatives", &exact);

    // Derivatives from the data alone.
    let dx_fd = central_difference4(x.transpose(), dt)
        .transpose()
        .to_owned();
    let x_inner = x.subcols(2, m - 4).to_owned();
    let fd = Sindy::fit(x_inner.as_ref(), dx_fd.as_ref(), 3, 0.025)?;
    report("Finite-difference derivatives", &fd);

    // Integrate the identified model (finite-difference fit) next to the truth.
    let n_sim = 2001;
    let truth = simulate(&sys, &x0, dt, n_sim, 100);
    let model = simulate(&fd, &x0, dt, n_sim, 100);
    let t = times(n_sim, dt);
    let diverge = (0..n_sim)
        .find(|&k| (truth[(0, k)] - model[(0, k)]).abs() > 1.0)
        .map_or(f64::INFINITY, |k| t[k]);
    println!("\nIdentified model leaves the true trajectory (|Δx| > 1) at t = {diverge:.2}");

    let attractor = |s: &Mat, title: &str| {
        Plot3d::new()
            .title(title.to_string())
            .view(-1.97, 0.31)
            .series(Series3d::line(&row(s, 0), &row(s, 1), &row(s, 2)))
    };
    let path = figure_path("sindy_lorenz.png");
    Figure::new(2, 2)
        .panel_size(640, 520)
        .panel(attractor(&truth, "Lorenz system"))
        .panel(attractor(&model, "Identified model (SINDy)"))
        .panel(
            LinePlot::new()
                .title("x(t)")
                .x_label("t")
                .series(Series::line(&t, &row(&truth, 0)).label("true"))
                .series(Series::line(&t, &row(&model, 0)).dashed().label("SINDy")),
        )
        .panel(
            LinePlot::new()
                .title("z(t)")
                .x_label("t")
                .series(Series::line(&t, &row(&truth, 2)).label("true"))
                .series(Series::line(&t, &row(&model, 2)).dashed().label("SINDy")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
