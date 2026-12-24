//! Compare the Chapter 11 (1st edition, ROMs) computations with NumPy/SciPy
//! (`py/ch11_rom_reference.py`). Run `pixi run test-ref` (exports the arrays, then
//! runs ignored tests).

use ch11_rom::{
    abs, fourier_truncate, harmonic_oscillator, periodic_grid, rom_prediction, soliton,
    soliton_times, spiral_snapshots, translating_wave,
};
use skeg_lab::Mat;
use skeg_lab::core::grid::linspace;
use skeg_lab::rom::{Pod, gauss_hermite};
use skeg_lab_examples::reference_array;

fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

/// `max |got − want| / max |want|`.
fn assert_close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0.0f64, |m, (g, w)| m.max((g - w).abs()))
        / scale;
    println!("{name}: max relative error {err:.2e}");
    assert!(err < tol, "{name}: error {err:e}");
}

fn entries(m: &Mat) -> Vec<f64> {
    (0..m.ncols())
        .flat_map(|j| (0..m.nrows()).map(move |i| m[(i, j)]))
        .collect()
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn fourier_truncation_errors() {
    let want = reference("ch11_fourier_err");
    let x = periodic_grid(20.0, 80);
    for (c, sigma) in [10.0, 0.1, 1.0].into_iter().enumerate() {
        let u: Vec<f64> = x.iter().map(|v| (-sigma * v * v).exp()).collect();
        let got: Vec<f64> = (1..=19)
            .map(|k| {
                fourier_truncate(&u, k)
                    .iter()
                    .zip(&u)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let w: Vec<f64> = (0..19).map(|i| want[(i, c)]).collect();
        // Errors span 1e-16 to 1; compare where they are above round-off.
        let (g, w): (Vec<f64>, Vec<f64>) = got.iter().zip(&w).filter(|(_, w)| **w > 1e-12).unzip();
        let rel: f64 = g
            .iter()
            .zip(&w)
            .map(|(g, w)| (g / w - 1.0).abs())
            .fold(0.0, f64::max);
        println!("Fig 11.1 sigma = {sigma}: max relative difference {rel:.2e}");
        assert!(rel < 1e-8, "sigma = {sigma}: {rel}");
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn harmonic_oscillator_matches_odeint() {
    for (x0, name) in [(0.0, "0"), (1.0, "1")] {
        let sim = harmonic_oscillator(x0);
        assert_close(
            &format!("HO x0={name} |u|"),
            &entries(&sim.magnitude()),
            &entries(&reference(&format!("ch11_ho_abs{name}"))),
            1e-7,
        );
        let pod = Pod::new(sim.u.as_ref()).unwrap();
        let want = reference_array(&format!("ch11_ho_s{name}")).1;
        assert_close(
            &format!("HO x0={name} sigma"),
            &pod.s[..20],
            &want[..20],
            1e-7,
        );
    }
    let x = periodic_grid(30.0, 512);
    assert_close(
        "Gauss-Hermite",
        &entries(&gauss_hermite(5, &x)),
        &entries(&reference("ch11_gauss_hermite")),
        1e-12,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn soliton_pod_and_rom_match_scipy() {
    let t = soliton_times();
    for n in [1, 2] {
        let sim = soliton(f64::from(n), &t);
        assert_close(
            &format!("NLS N={n} |u|"),
            &entries(&sim.magnitude()),
            &entries(&reference(&format!("ch11_nls_abs{n}"))),
            1e-7,
        );
        let pod = Pod::new(sim.u.as_ref()).unwrap();
        let want = reference_array(&format!("ch11_nls_s{n}")).1;
        // The trailing singular values are round-off; compare the leading ten.
        assert_close(&format!("NLS N={n} sigma"), &pod.s[..10], &want[..10], 1e-7);
        if n == 2 {
            let tf = linspace(0.0, 2.0 * std::f64::consts::PI, 101);
            let pred = rom_prediction(&sim, &pod, 2, &tf).unwrap();
            assert_close(
                "ROM N=2 r=2 |Psi a|",
                &entries(&abs(&pred)),
                &entries(&reference("ch11_rom2_abs")),
                1e-6,
            );
        }
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn invariance_singular_values() {
    let (_, _, data) = translating_wave();
    let pod = Pod::new(data.as_ref()).unwrap();
    let want = reference_array("ch11_translation_s").1;
    assert_close("translation sigma", &pod.s, &want, 1e-12);
    for (name, f) in [
        ("ch11_spiral_s", (|v: f64| v) as fn(f64) -> f64),
        ("ch11_spiral_abs_s", f64::abs),
        ("ch11_spiral_quintic_s", |v: f64| v.powi(5)),
    ] {
        let pod = Pod::new(spiral_snapshots(f).as_ref()).unwrap();
        let want = reference_array(name).1;
        assert_close(name, &pod.s, &want, 1e-12);
    }
}
