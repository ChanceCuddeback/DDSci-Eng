//! Compare the Rust SVD pipeline against arrays exported by `py/ch01_svd_reference.py`.
//! Run `pixi run export-ref` first, then `cargo test -p ch01-svd -- --ignored`.

use std::path::PathBuf;

use dds::decomp::Svd;
use dds_examples::workspace_root;

fn load_npy(name: &str) -> Vec<f64> {
    let path: PathBuf = workspace_root().join("output").join("reference").join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}. Run `pixi run export-ref` first.", path.display()));
    npyz::NpyFile::new(&bytes[..])
        .unwrap()
        .into_vec::<f64>()
        .unwrap()
}

#[test]
#[ignore = "needs the submodule and `pixi run export-ref`"]
fn dog_svd_matches_numpy() {
    let x = ch01_svd::load_dog().unwrap();
    let svd = Svd::new(x.as_ref()).unwrap();

    let s_ref = load_npy("ch01_dog_singular_values.npy");
    assert_eq!(svd.s.len(), s_ref.len());
    // Leading singular values agree to near machine precision; tiny trailing ones
    // are dominated by rounding, so compare those relative to sigma_1.
    let worst = svd
        .s
        .iter()
        .zip(&s_ref)
        .map(|(a, b)| (a - b).abs() / s_ref[0])
        .fold(0.0, f64::max);
    println!("max |sigma_rust - sigma_numpy| / sigma_1 = {worst:.2e}");
    assert!(worst < 1e-10);

    let ranks = load_npy("ch01_dog_ranks.npy");
    let err_ref = load_npy("ch01_dog_rel_err.npy");
    for (r, e_ref) in ranks.iter().zip(&err_ref) {
        let xr = svd.reconstruct(*r as usize);
        let e = dds::core::linalg::relative_error(x.as_ref(), xr.as_ref());
        println!("r = {r}: rust {e:.6}, numpy {e_ref:.6}");
        assert!((e - e_ref).abs() < 1e-10);
    }
}
