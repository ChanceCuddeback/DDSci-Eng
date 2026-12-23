//! Compare the Chapter 10 implementations with SciPy, python-control and the
//! book's extremum-seeking notebooks (`py/ch10_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).

use std::f64::consts::TAU;

use skeg_lab::control::{Band, butter};
use skeg_lab::mlc::{Esc, Integrator, esc_static};
use skeg_lab_examples::reference_array;

use ch10_data_driven_control::{pid_cost, pid_is_stable, pid_response};

fn reference(name: &str) -> Vec<f64> {
    reference_array(name).1
}

/// `max |got − want| / max |want|`.
fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |m, (g, w)| m.max((g - w).abs()))
        / scale;
    println!("{name}: max relative error {err:.2e}");
    assert!(err < tol, "{name}: error {err:e}");
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn butterworth_matches_scipy() {
    for (band, tag) in [(Band::Lowpass, "lowpass"), (Band::Highpass, "highpass")] {
        for order in 1..=5 {
            for wn in [0.04, 0.3] {
                let f = butter(order, wn, band).unwrap();
                let name = format!("ch10_butter_{tag}_{order}_{:02}", (wn * 100.0_f64).round());
                assert_close(
                    &format!("{name}_b"),
                    f.b(),
                    &reference(&format!("{name}_b")),
                    1e-12,
                );
                assert_close(
                    &format!("{name}_a"),
                    f.a(),
                    &reference(&format!("{name}_a")),
                    1e-12,
                );
            }
        }
    }
}

/// The notebooks' loop: 1st-order Butterworth high-pass at 2 Hz, a = 0.2,
/// ω = 10 Hz, K = 5, starting from u = 0.
fn notebook_run(j: fn(f64, f64) -> f64, freq: f64, t_final: f64) -> skeg_lab::mlc::EscRun {
    let dt = 1.0 / freq;
    let mut hpf = butter(1, 2.0 / (freq / 2.0), Band::Highpass).unwrap();
    hpf.settle(j(0.0, 0.0));
    let mut esc = Esc::new(0.2, TAU * 10.0, 0.0, hpf, Integrator::new(5.0, dt));
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Python's int(T/dt)"
    )]
    let steps = (t_final / dt) as usize;
    esc_static(j, &mut esc, dt, steps)
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn extremum_seeking_matches_notebooks() {
    let fixed = notebook_run(|u, _| 25.0 - (5.0 - u).powi(2), TAU * 10.0, 10.0);
    let moving = notebook_run(|u, t| 25.0 - (5.0 - u - t.sin()).powi(2), 100.0, 100.0);
    for (tag, run) in [("fixed", &fixed), ("sin", &moving)] {
        assert_close(
            &format!("{tag} J"),
            &run.j,
            &reference(&format!("ch10_esc_{tag}_j")),
            1e-10,
        );
        assert_close(
            &format!("{tag} uhat"),
            &run.uhat,
            &reference(&format!("ch10_esc_{tag}_uhat")),
            1e-10,
        );
        assert_close(
            &format!("{tag} u"),
            &run.u_next,
            &reference(&format!("ch10_esc_{tag}_u")),
            1e-10,
        );
    }
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn pid_cost_matches_python_control() {
    let gains = reference("ch10_pid_gains"); // 4 × 3, column-major
    let sets: Vec<[f64; 3]> = (0..4)
        .map(|i| [gains[i], gains[i + 4], gains[i + 8]])
        .collect();
    // The cost over the 20 s horizon, as Code 10.1 and python-control compute it,
    // finite even for the two unstable loops (sets 2 and 4).
    let got: Vec<f64> = sets
        .iter()
        .map(|g| pid_response(g).unwrap().total_cost())
        .collect();
    assert_close("PID costs", &got, &reference("ch10_pid_costs"), 1e-8);
    // `pid_cost`, used by the GA, rejects the unstable ones outright.
    let stable: Vec<bool> = sets.iter().map(|g| pid_is_stable(g)).collect();
    assert_eq!(stable, [true, false, true, false]);
    for (g, s) in sets.iter().zip(&stable) {
        assert_eq!(pid_cost(g).is_finite(), *s);
    }

    let opt = reference("ch10_pid_optimum");
    let j = pid_cost(&opt[..3]);
    println!(
        "cost at the Nelder-Mead optimum: {j:.6} (python {:.6})",
        opt[3]
    );
    assert!((j - opt[3]).abs() < 1e-8 * opt[3]);
}
