//! Helpers for the chapter example binaries. Not part of the library.

use std::path::PathBuf;
use std::time::Instant;

/// The workspace root, independent of the directory `cargo run` was invoked from.
///
/// # Panics
///
/// If this crate has been moved out of `examples/<crate>`.
pub fn workspace_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .ancestors()
        .nth(2)
        .expect("examples/<crate> is two levels below the root")
        .to_path_buf()
}

/// Path to a dataset: the book's `reference/databook_python/DATA/<name>` (git submodule)
/// if present, otherwise `<root>/data/<name>` for anything you add yourself.
pub fn data_path(name: &str) -> PathBuf {
    let root = workspace_root();
    let reference = root
        .join("reference")
        .join("databook_python")
        .join("DATA")
        .join(name);
    if reference.exists() {
        reference
    } else {
        root.join("data").join(name)
    }
}

/// `<root>/output/<chapter>/<name>`, creating the directory if needed.
///
/// # Panics
///
/// If the output directory cannot be created.
pub fn output_path(chapter: &str, name: &str) -> PathBuf {
    let dir = workspace_root().join("output").join(chapter);
    std::fs::create_dir_all(&dir).expect("create output dir");
    dir.join(name)
}

/// Run `f`, print how long it took, and return its result.
pub fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let out = f();
    println!("{label}: {:.3} s", start.elapsed().as_secs_f64());
    out
}

/// Load `output/reference/<name>.npy` (written by `pixi run export-ref`) as
/// `(shape, data)` with the data in **column-major** order, ready for
/// `Mat::from_fn(r, c, |i, j| data[i + j * r])`.
///
/// # Panics
///
/// With a hint if the file is missing, or if it is not a valid `f64` `.npy` array.
pub fn reference_array(name: &str) -> (Vec<usize>, Vec<f64>) {
    let path = workspace_root()
        .join("output")
        .join("reference")
        .join(format!("{name}.npy"));
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("{}: {e}. Run `pixi run export-ref` first.", path.display()));
    let npy = npyz::NpyFile::new(&bytes[..]).expect("valid .npy");
    let shape: Vec<usize> = npy.shape().iter().map(|&s| s as usize).collect();
    let fortran = npy.order() == npyz::Order::Fortran;
    let data: Vec<f64> = npy.into_vec().expect("f64 array");
    if fortran || shape.len() < 2 {
        return (shape, data);
    }
    // C order: transpose the 2-D buffer into column-major.
    let (r, c) = (shape[0], shape[1..].iter().product::<usize>());
    let col_major = (0..r * c).map(|k| data[(k % r) * c + k / r]).collect();
    (shape, col_major)
}
