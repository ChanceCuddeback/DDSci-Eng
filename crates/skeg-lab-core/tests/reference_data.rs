//! Tests against the book's datasets in the `reference/databook_python` submodule.
//! Ignored by default; run with `cargo test -- --ignored` (or `pixi run test-ref`).

use std::path::PathBuf;

use skeg_lab_core::matlab::load_mat;

fn reference_data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../reference/databook_python/DATA")
        .join(name)
}

#[test]
#[ignore = "needs the reference/databook_python submodule"]
fn reads_state_space_matrices() {
    let f = load_mat(reference_data("testSys_ABCD.mat")).unwrap();
    println!("variables: {:?}", f.names());
    let (a, b, c, d) = (
        f.matrix("A").unwrap(),
        f.matrix("B").unwrap(),
        f.matrix("C").unwrap(),
        f.matrix("D").unwrap(),
    );
    let n = a.nrows();
    println!(
        "A {n}x{}, B {}x{}, C {}x{}",
        a.ncols(),
        b.nrows(),
        b.ncols(),
        c.nrows(),
        c.ncols()
    );
    assert_eq!(a.ncols(), n);
    assert_eq!(b.nrows(), n);
    assert_eq!(c.ncols(), n);
    assert_eq!((d.nrows(), d.ncols()), (c.nrows(), b.ncols()));
}

#[test]
#[ignore = "needs the reference/databook_python submodule"]
fn reads_large_snapshot_matrix() {
    let f = load_mat(reference_data("VORTALL.mat")).unwrap();
    let x = f.matrix("VORTALL").unwrap();
    println!("VORTALL: {} x {}", x.nrows(), x.ncols());
    // 449 x 199 cylinder-wake grid, 151 snapshots.
    assert_eq!((x.nrows(), x.ncols()), (449 * 199, 151));
}
