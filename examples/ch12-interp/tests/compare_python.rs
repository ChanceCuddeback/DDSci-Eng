//! Compare the Chapter 12 implementations with NumPy/SciPy
//! (`py/ch12_interp_reference.py`).
//! Run `pixi run test-ref` (exports the arrays, then runs ignored tests).
//!
//! Most checks feed NumPy's harmonic-oscillator modes to the Rust code, so they test
//! the algorithms rather than the FFT construction of the modes, which is checked
//! on its own.

use ch12_interp::{CMat, NlsSetup, deim_rom, hermite_modes, l2_error};
use skeg_lab::Mat;
use skeg_lab::core::C64;
use skeg_lab::core::stats::trapezoid_weights;
use skeg_lab::interp::{
    Criterion, candidate_scores, gappy_fit, gappy_matrix, greedy_placement, local_extrema,
    mask_to_indices, mode_maxima, qdeim,
};
use skeg_lab_examples::reference_array;

fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(name);
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(name).1
}

fn reference_indices(name: &str) -> Vec<usize> {
    reference_vec(name).iter().map(|&v| v as usize).collect()
}

fn reference_complex(name: &str) -> CMat {
    let re = reference(&format!("{name}_re"));
    let im = reference(&format!("{name}_im"));
    CMat::from_fn(re.nrows(), re.ncols(), |i, j| {
        C64::new(re[(i, j)], im[(i, j)])
    })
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
    assert!(
        err < tol,
        "{name}: error {err:e}\n got {got:?}\nwant {want:?}"
    );
}

fn entries(m: &Mat) -> Vec<f64> {
    skeg_lab::core::linalg::entries(m.as_ref()).collect()
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn hermite_modes_match_numpy() {
    let (x, psi) = hermite_modes();
    assert_close("x", &x, &reference_vec("ch12_x"), 1e-14);
    // Both build the modes from 9th-order FFT derivatives; pocketfft and rustfft round
    // differently and the e^{x²/2} factor amplifies it near |x| = 4.
    assert_close(
        "yharm",
        &entries(&psi),
        &entries(&reference("ch12_yharm")),
        5e-4,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn gappy_fits_match_numpy() {
    let x = reference_vec("ch12_x");
    let psi = reference("ch12_yharm");
    let f = reference_vec("ch12_f");
    let w = trapezoid_weights(&x);
    let masks = reference("ch12_masks");
    let recon = reference("ch12_gappy_recon");
    let ms = reference("ch12_gappy_M");
    let want_err = reference_vec("ch12_gappy_err");
    let want_cond = reference_vec("ch12_gappy_cond");
    for j in 0..4 {
        let mask: Vec<bool> = (0..x.len()).map(|i| masks[(i, j)] > 0.5).collect();
        let s = mask_to_indices(&mask);
        let y: Vec<f64> = s.iter().map(|&i| f[i]).collect();
        let fit = gappy_fit(psi.as_ref(), &s, &y, Some(&w)).unwrap();
        let m = gappy_matrix(psi.as_ref(), &s, Some(&w)).unwrap();
        let want_m = ms.as_ref().subcols(10 * j, 10).to_owned();
        assert_close(&format!("M{j}"), &entries(&m), &entries(&want_m), 1e-13);
        let want_r: Vec<f64> = recon.col(j).iter().copied().collect();
        assert_close(&format!("recon{j}"), &fit.reconstruction, &want_r, 1e-10);
        assert_close(
            &format!("err/cond{j}"),
            &[l2_error(&fit.reconstruction, &f), fit.condition],
            &[want_err[j], want_cond[j]],
            1e-10,
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn min_condition_steps_match_numpy_once_full_rank() {
    // The first nine choices are made on a singular M (κ is rounding noise), so start
    // from NumPy's first k sensors and check each later choice and its κ.
    let x = reference_vec("ch12_x");
    let psi = reference("ch12_yharm");
    let w = trapezoid_weights(&x);
    let sensors = reference_indices("ch12_cond_sensors");
    let scores = reference_vec("ch12_cond_scores");
    for k in 9..sensors.len() {
        let cand = candidate_scores(
            psi.as_ref(),
            &sensors[..k],
            Some(&w),
            Criterion::MinCondition,
        )
        .unwrap();
        let (best, val) = cand
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(best, sensors[k], "step {}", k + 1);
        assert_close(&format!("κ step {}", k + 1), &[*val], &[scores[k]], 1e-9);
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn proxy_placement_matches_numpy_and_book() {
    let x = reference_vec("ch12_x");
    let psi = reference("ch12_yharm");
    let w = trapezoid_weights(&x);
    let g = greedy_placement(psi.as_ref(), 60, Some(&w), Criterion::MaxDiagonal).unwrap();
    assert_eq!(g.sensors, reference_indices("ch12_proxy_sensors"));
    // The book: "The first sensor location is x37 followed by x38, x36 and x31".
    assert_eq!(&g.sensors[..4], &[36, 37, 35, 30]);
    assert_close(
        "proxy scores",
        &g.scores,
        &reference_vec("ch12_proxy_scores"),
        1e-12,
    );
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn variance_candidates_match_numpy() {
    let psi = reference("ch12_yharm");
    let x = reference_vec("ch12_x");
    let f = reference_vec("ch12_f");
    let w = trapezoid_weights(&x);
    // NumPy's argmax picks the left one of each mirror pair for the maxima.
    let ns_max = mode_maxima(psi.as_ref(), 1e-4);
    assert_eq!(ns_max, reference_indices("ch12_var_max"));
    let pool = local_extrema(psi.as_ref()).pooled();
    assert_eq!(pool.len(), 55, "the book's 55 extrema");
    assert_eq!(pool, reference_indices("ch12_var_pool"));
    let stats = reference_vec("ch12_var_stats");
    let mut distinct = pool;
    distinct.sort_unstable();
    distinct.dedup();
    for (k, s) in [(0, ns_max), (2, distinct)] {
        let y: Vec<f64> = s.iter().map(|&i| f[i]).collect();
        let fit = gappy_fit(psi.as_ref(), &s, &y, Some(&w)).unwrap();
        assert_close(
            &format!("variance stats {k}"),
            &[l2_error(&fit.reconstruction, &f), fit.condition],
            &stats[2 * k..2 * k + 2],
            1e-9,
        );
    }
}

#[test]
#[ignore = "needs output/reference from `pixi run export-ref`"]
fn nls_deim_rom_matches_scipy() {
    let setup = NlsSetup::book();
    let rom = deim_rom(&setup, 3, 100).unwrap();
    let x_ref = reference_complex("ch12_nls");
    let rel = (&rom.x_full - &x_ref).norm_l2() / x_ref.norm_l2();
    println!("NLS snapshots: relative error {rel:.2e}");
    assert!(rel < 5e-7, "NLS snapshots: {rel:e}");

    let sv: Vec<f64> = rom.x_full.singular_values().unwrap();
    assert_close(
        "singular values",
        &sv[..10],
        &reference_vec("ch12_nls_sv")[..10],
        1e-7,
    );

    assert_eq!(rom.deim, reference_indices("ch12_deim_idx"));
    assert_eq!(
        qdeim(rom.xi.as_ref(), 3).unwrap(),
        reference_indices("ch12_qdeim_xi_idx")
    );
    let nl = CMat::from_fn(rom.x_full.nrows(), rom.x_full.ncols(), |i, j| {
        let u = rom.x_full[(i, j)];
        C64::new(0.0, 1.0) * u.norm_sqr() * u
    });
    assert_eq!(
        qdeim(nl.as_ref(), 3).unwrap(),
        reference_indices("ch12_qdeim_nl_idx")
    );

    // The ROM state Ψ a(t) does not depend on the phases the two SVDs give Ψ.
    let rom_ref = reference_complex("ch12_rom");
    let rel = (&rom.x_rom - &rom_ref).norm_l2() / rom_ref.norm_l2();
    println!("DEIM ROM: relative error {rel:.2e}");
    assert!(rel < 1e-6, "DEIM ROM: {rel:e}");
}
