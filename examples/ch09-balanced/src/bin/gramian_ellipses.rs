//! Section 9.2, Code 9.1 and Fig. 9.2: Gramians of a 2-state system before and
//! after balancing.
//!
//! The balancing transformation is built by hand as in Eqs. 9.16–9.21: the
//! eigenvectors `T_u` of `W_c W_o` diagonalize both Gramians, and rescaling them
//! by `Σ_s = Σ_c^{1/4} Σ_o^{−1/4}` makes the two diagonals equal. The result is
//! compared with the library's square-root balancing (`StateSpace::balred`),
//! and the Moore rescaling example of Eq. 9.12 is checked too.
//!
//! The ellipses are `W^{1/2} x` for unit vectors `x`: the states reachable with
//! unit input energy (`W_c`, red) and the states that produce unit output energy
//! (`W_o`, blue). The balanced ellipse follows the notebook's
//! `T⁻¹ Σ^{1/2} T x`. (The notebook takes an element-wise `np.sqrt` of each
//! Gramian; this uses the matrix square root the text describes.)
//!
//! Run: `cargo run -p ch09-balanced --bin gramian_ellipses`

use std::f64::consts::TAU;

use skeg_lab::Mat;
use skeg_lab::control::{StateSpace, gram_ctrb, gram_obsv};
use skeg_lab::core::faer::Side;
use skeg_lab::core::linalg::inv;
use skeg_lab::plot::plotters::style::RGBColor;
use skeg_lab::plot::{Figure, LinePlot, Series};

use ch09_balanced::figure_path;

fn mat(rows: &[&[f64]]) -> Mat {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

/// Symmetric positive semidefinite square root.
fn sqrtm(w: &Mat) -> anyhow::Result<Mat> {
    let evd = w
        .self_adjoint_eigen(Side::Lower)
        .map_err(skeg_lab::Error::from)?;
    let (u, s) = (evd.U(), evd.S().column_vector());
    let n = w.nrows();
    Ok(Mat::from_fn(n, n, |i, j| {
        (0..n)
            .map(|k| u[(i, k)] * s[k].max(0.0).sqrt() * u[(j, k)])
            .sum()
    }))
}

fn print_mat(name: &str, m: &Mat) {
    println!("{name} =");
    for i in 0..m.nrows() {
        let row: Vec<String> = (0..m.ncols())
            .map(|j| format!("{:9.4}", m[(i, j)]))
            .collect();
        println!("  {}", row.join(" "));
    }
}

fn main() -> anyhow::Result<()> {
    let sys = StateSpace::new(
        mat(&[&[-0.75, 1.0], &[-0.3, -0.75]]),
        mat(&[&[2.0], &[1.0]]),
        mat(&[&[1.0, 2.0]]),
        Mat::zeros(1, 1),
    )?;
    let wc = gram_ctrb(&sys)?;
    let wo = gram_obsv(&sys)?;
    print_mat("Wc", &wc);
    print_mat("Wo", &wo);

    // Eq. 9.16: eigenvectors of Wc Wo, largest eigenvalue first, sign fixed so
    // the first entry of each is positive (as in the notebook).
    let evd = (&wc * &wo).eigen().map_err(skeg_lab::Error::from)?;
    let mut order: Vec<usize> = (0..2).collect();
    let lambda: Vec<f64> = evd.S().column_vector().iter().map(|z| z.re).collect();
    order.sort_by(|&a, &b| lambda[b].total_cmp(&lambda[a]));
    let u = evd.U();
    let tu = Mat::from_fn(2, 2, |i, j| {
        let k = order[j];
        let sign = if u[(0, k)].re < 0.0 { -1.0 } else { 1.0 };
        sign * u[(i, k)].re
    });
    // Eqs. 9.20–9.21: rescale so the two diagonalized Gramians agree.
    let tu_inv = inv(tu.as_ref());
    let sig_c = &tu_inv * &wc * tu_inv.transpose();
    let sig_o = tu.transpose() * &wo * &tu;
    let sig_s = Mat::from_fn(2, 2, |i, j| {
        if i == j {
            sig_c[(i, i)].powf(0.25) * sig_o[(i, i)].powf(-0.25)
        } else {
            0.0
        }
    });
    let t = &tu * &sig_s;
    let ti = inv(t.as_ref());
    let bwc = &ti * &wc * ti.transpose();
    let bwo = t.transpose() * &wo * &t;
    println!("\nBy hand (Eqs. 9.16–9.21):");
    print_mat("BWc", &bwc);
    print_mat("BWo", &bwo);

    let (_, bt) = sys.balred(2)?;
    println!(
        "\nSquare-root balancing (StateSpace::balred): Hankel singular values [{:.4}, {:.4}]",
        bt.hsv[0], bt.hsv[1]
    );
    println!("(book, p. 328: BWc = BWo = diag(1.9439, 0.3207))");

    let moore = StateSpace::new(
        mat(&[&[-10.0, 0.0], &[0.0, -10.0]]),
        mat(&[&[1e-3], &[1e3]]),
        mat(&[&[1e3, 1e-3]]),
        Mat::zeros(1, 1),
    )?;
    let hsv = moore.hsvd()?;
    println!(
        "\nEq. 9.12 (x₁ in mm, x₂ in km): Hankel singular values [{:.4}, {:.1e}]: one state is enough",
        hsv[0], hsv[1]
    );

    // Fig. 9.2.
    let circle: Vec<[f64; 2]> = (0..=400)
        .map(|k| {
            let th = TAU * f64::from(k) / 400.0;
            [th.cos(), th.sin()]
        })
        .collect();
    let map = |m: &Mat| -> (Vec<f64>, Vec<f64>) {
        circle
            .iter()
            .map(|x| {
                (
                    m[(0, 0)] * x[0] + m[(0, 1)] * x[1],
                    m[(1, 0)] * x[0] + m[(1, 1)] * x[1],
                )
            })
            .unzip()
    };
    let sqrt_bal = Mat::from_fn(2, 2, |i, j| {
        if i == j {
            bwc[(i, i)].max(0.0).sqrt()
        } else {
            0.0
        }
    });
    let (xc, yc) = map(&Mat::identity(2, 2));
    let (xr, yr) = map(&sqrtm(&wc)?);
    let (xo, yo) = map(&sqrtm(&wo)?);
    let (xb, yb) = map(&(&ti * &sqrt_bal * &t));
    let lim = xr
        .iter()
        .chain(&yr)
        .chain(&xo)
        .chain(&yo)
        .fold(1.0_f64, |m, v| m.max(v.abs()))
        * 1.1;
    let path = figure_path("fig9_2_gramians");
    Figure::new(1, 1)
        .panel_size(650, 650)
        .panel(
            LinePlot::new()
                .title("Gramians before and after balancing (Fig. 9.2)")
                .x_label("x1")
                .y_label("x2")
                .x_range(-lim, lim)
                .y_range(-lim, lim)
                .series(
                    Series::line(&xc, &yc)
                        .dashed()
                        .color(RGBColor(0, 0, 0))
                        .label("‖x‖ = 1"),
                )
                .series(
                    Series::line(&xr, &yr)
                        .color(RGBColor(220, 30, 30))
                        .width(3)
                        .label("W_c"),
                )
                .series(
                    Series::line(&xo, &yo)
                        .color(RGBColor(30, 60, 220))
                        .width(3)
                        .label("W_o"),
                )
                .series(
                    Series::line(&xb, &yb)
                        .color(RGBColor(120, 0, 120))
                        .width(3)
                        .label("balanced"),
                ),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
