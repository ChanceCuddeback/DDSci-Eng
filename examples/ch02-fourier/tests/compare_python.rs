//! Compare `skeg_lab::spectral` against the book's notebooks, re-run with fixed seeds by
//! `py/ch02_fourier_reference.py`. Run `pixi run test-ref` (exports the arrays, then
//! runs ignored tests), or `pixi run export-ref` then
//! `cargo test -p ch02-fourier -- --ignored --nocapture`.

use ch02_fourier as ex;
use skeg_lab::Mat;
use skeg_lab::core::interp::{CubicSpline, SplineBoundary};
use skeg_lab::core::linalg::{max_abs, relative_error};
use skeg_lab::spectral::{
    FourierSeries, fft2, fft2_compress_spectrum, forward_difference, haar_wavedec2, lowpass_disk,
    psd_filter, spectral_derivative, spectrogram,
};
use skeg_lab_examples::reference_array;

/// Reference array as a matrix (vectors become one column).
fn reference(name: &str) -> Mat {
    let (shape, data) = reference_array(&format!("ch02_{name}"));
    let r = shape[0];
    let c = shape.get(1).copied().unwrap_or(1);
    Mat::from_fn(r, c, |i, j| data[i + j * r])
}

fn reference_vec(name: &str) -> Vec<f64> {
    reference_array(&format!("ch02_{name}")).1
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn check(name: &str, got: &Mat, want: &Mat, tol: f64) {
    assert_eq!(
        (got.nrows(), got.ncols()),
        (want.nrows(), want.ncols()),
        "{name}: shape"
    );
    let err = relative_error(want.as_ref(), got.as_ref());
    println!("{name:<28} relative error {err:.2e}");
    assert!(err <= tol, "{name}: relative error {err:e} exceeds {tol:e}");
}

fn check_vec(name: &str, got: &[f64], want: &[f64], tol: f64) {
    check(name, &column(got), &column(want), tol);
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn fourier_series() {
    let hat = ex::hat_function();
    let fs = FourierSeries::from_samples(&hat.x, &hat.f, hat.period, 99);
    check_vec("hat f", &hat.f, &reference_vec("hat_f"), 1e-15);
    // The notebook stores a_0/2 in A[0].
    let mut a = fs.a.clone();
    a[0] /= 2.0;
    check_vec("hat a_k", &a, &reference_vec("hat_a"), 1e-12);
    // b_k is zero up to rounding for this even function: compare absolutely.
    let b_ref = reference_vec("hat_b");
    let db =
        fs.b.iter()
            .zip(&b_ref)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
    println!("{:<28} max abs error {db:.2e}", "hat b_k");
    assert!(db < 1e-12);
    check_vec(
        "hat truncation error",
        &fs.truncation_errors(&hat.x, &hat.f),
        &reference_vec("hat_err"),
        1e-10,
    );

    let sq = ex::square_wave(std::f64::consts::TAU);
    let fs = FourierSeries::from_samples(&sq.x, &sq.f, sq.period, 100);
    check_vec(
        "gibbs partial sum K=100",
        &fs.partial_sum(&sq.x, 100),
        &reference_vec("gibbs_fs100"),
        1e-12,
    );

    // The movie's frames: the same series on [0, 10].
    let sq = ex::square_wave(10.0);
    let fs = FourierSeries::from_samples(&sq.x, &sq.f, sq.period, 100);
    let want = reference("gibbs_movie_frames");
    for (j, k) in [0, 1, 5, 20, 100].into_iter().enumerate() {
        let col: Vec<f64> = (0..want.nrows()).map(|i| want[(i, j)]).collect();
        check_vec(
            &format!("gibbs movie K={k}"),
            &fs.partial_sum(&sq.x, k),
            &col,
            1e-12,
        );
    }
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn cubic_splines() {
    let (x, f, g) = ex::inner_product_samples();
    let xf = ex::inner_product_fine_grid(&x);
    check_vec("spline fine grid", &xf, &reference_vec("spline_xf"), 0.0);
    let nak = |y: &[f64]| CubicSpline::new(&x, y, SplineBoundary::NotAKnot).unwrap();
    check_vec(
        "interp1d cubic f",
        &nak(&f).eval_many(&xf),
        &reference_vec("spline_f"),
        1e-13,
    );
    check_vec(
        "interp1d cubic g",
        &nak(&g).eval_many(&xf),
        &reference_vec("spline_g"),
        1e-13,
    );

    // CubicSpline, including extrapolation past both ends.
    let xe = reference_vec("spline_xe");
    check_vec(
        "CubicSpline not-a-knot",
        &nak(&f).eval_many(&xe),
        &reference_vec("spline_f_notaknot"),
        1e-13,
    );
    let nat = CubicSpline::new(&x, &f, SplineBoundary::Natural).unwrap();
    check_vec(
        "CubicSpline natural",
        &nat.eval_many(&xe),
        &reference_vec("spline_f_natural"),
        1e-13,
    );
    let d: Vec<f64> = xe.iter().map(|&t| nat.derivative(t)).collect();
    check_vec(
        "CubicSpline natural f'",
        &d,
        &reference_vec("spline_f_natural_deriv"),
        1e-12,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn denoise_and_derivative() {
    let noisy = reference_vec("denoise_noisy");
    let out = psd_filter(&noisy, 100.0);
    println!("PSD filter kept {} coefficients", out.kept);
    check_vec(
        "denoise psd",
        &out.psd,
        &reference_vec("denoise_psd"),
        1e-12,
    );
    check_vec(
        "denoise filtered",
        &out.filtered,
        &reference_vec("denoise_filtered"),
        1e-12,
    );

    let (x, f, _, l) = ex::gaussian_cosine();
    check_vec(
        "spectral derivative",
        &spectral_derivative(&f, l),
        &reference_vec("deriv_fft"),
        1e-12,
    );
    check_vec(
        "finite difference",
        &forward_difference(&f, x[1] - x[0]),
        &reference_vec("deriv_fd"),
        1e-12,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn spectral_pdes() {
    // The notebooks integrate with odeint (rtol ≈ 1.5e-8); the reference stores
    // times as rows.
    let heat = ex::heat_solution();
    check(
        "heat (exact vs odeint)",
        &heat.u.transpose().to_owned(),
        &reference("heat_u"),
        1e-6,
    );
    let wave = ex::wave_solution();
    check(
        "wave (exact vs odeint)",
        &wave.u.transpose().to_owned(),
        &reference("wave_u"),
        1e-6,
    );
    let burgers = ex::burgers_solution(20);
    let want = reference("burgers_u");
    check(
        "burgers (RK4 vs odeint)",
        &burgers.u.transpose().to_owned(),
        &want,
        1e-3,
    );
    // Before the shock steepens below the grid scale, agreement is much tighter.
    let early = |m: &Mat| m.as_ref().submatrix(0, 0, 40, m.ncols()).to_owned();
    check(
        "burgers, t < 1",
        &early(&burgers.u.transpose().to_owned()),
        &early(&want),
        1e-5,
    );
}

#[test]
#[ignore = "needs `pixi run export-ref`"]
fn spectrograms() {
    let (fs, x) = ex::quadratic_chirp();
    let s = spectrogram(&x, fs, 128, 120);
    check(
        "chirp spectrogram",
        &s.power,
        &reference("chirp_power"),
        1e-12,
    );
    check_vec(
        "chirp freqs",
        &s.freqs,
        &reference_vec("chirp_freqs"),
        1e-15,
    );
    check_vec(
        "chirp times",
        &s.times,
        &reference_vec("chirp_times"),
        1e-15,
    );

    let (fs, y) = ex::load_beethoven().unwrap();
    let s = spectrogram(&y, fs, 8192, 2048);
    check(
        "beethoven spectrogram",
        &s.power,
        &reference("beethoven_power"),
        1e-12,
    );
}

#[test]
#[ignore = "needs the submodule and `pixi run export-ref`"]
fn image_fft() {
    let b = ex::load_dog().unwrap();
    let spectrum = fft2(b.as_ref());
    // The coefficient at the threshold is one of a conjugate pair |X_k| = |X_-k| that
    // differ only by FFT rounding (~1e-16), and the book's strict `>` keeps whichever
    // rounds higher. rustfft and pocketfft round differently, so one coefficient of the
    // ~3 million may differ: tolerances allow for that, not for anything larger.
    let errs_ref = reference_vec("fft_compress_err");
    for (keep, e_ref) in [0.1, 0.05, 0.01, 0.002].into_iter().zip(errs_ref) {
        let c = fft2_compress_spectrum(&spectrum, keep);
        let e = relative_error(b.as_ref(), c.image.as_ref());
        println!(
            "FFT keep {keep:<5}: kept {}, error rust {e:.8}, numpy {e_ref:.8}",
            c.kept
        );
        assert!((e - e_ref).abs() < 1e-6);
        check(
            &format!("FFT compressed, keep {keep}"),
            &ex::strided(&c.image, 8),
            &reference(&format!("fft_compress_{keep}")),
            1e-4,
        );
    }
    let lp = lowpass_disk(b.as_ref(), 150.0);
    check(
        "low-pass disk r=150",
        &ex::strided(&lp, 8),
        &reference("lowpass"),
        1e-12,
    );
}

#[test]
#[ignore = "needs the submodule and `pixi run export-ref`"]
fn haar_wavelets() {
    // Layout and odd-size handling against pywt on a 13 x 10 matrix.
    let small = reference("haar_small_input");
    let c = haar_wavedec2(small.as_ref(), 3);
    check(
        "haar coeffs_to_array",
        &c.to_array(),
        &reference("haar_small_array"),
        1e-14,
    );
    check(
        "haar waverec2",
        &c.reconstruct(),
        &reference("haar_small_recon"),
        1e-14,
    );

    let b = ex::load_dog().unwrap();
    let mut c = haar_wavedec2(b.as_ref(), 2);
    for m in c.matrices_mut() {
        *m = &*m / max_abs(m.as_ref());
    }
    check(
        "dog 2-level array",
        &ex::strided(&c.to_array(), 8),
        &reference("wavelet_array"),
        1e-12,
    );

    let errs_ref = reference_vec("wavelet_compress_err");
    for (keep, e_ref) in [0.1, 0.05, 0.01, 0.005].into_iter().zip(errs_ref) {
        let mut coeffs = haar_wavedec2(b.as_ref(), 4);
        let kept = coeffs.compress(keep);
        let rec = coeffs.reconstruct();
        let e = relative_error(b.as_ref(), rec.as_ref());
        println!("Haar keep {keep:<5}: kept {kept}, error rust {e:.6}, pywt {e_ref:.6}");
        assert!((e - e_ref).abs() < 1e-9);
        check(
            &format!("Haar compressed, keep {keep}"),
            &ex::strided(&rec, 8),
            &reference(&format!("wavelet_compress_{keep}")),
            1e-9,
        );
    }
}
