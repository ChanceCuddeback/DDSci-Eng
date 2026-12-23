//! Helpers for the chapter example binaries. Not part of the library.

use std::path::PathBuf;
use std::time::Instant;

use skeg_lab_core::Mat;
use skeg_lab_core::image_io;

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

/// Load `data/dog.jpg` as grayscale, or fall back to a synthetic test image
/// (with a notice) so the examples run before you download the book data.
pub fn load_dog() -> anyhow::Result<Mat> {
    let path = data_path("dog.jpg");
    if path.exists() {
        println!("Loading {}", path.display());
        // Same RGB-to-gray conversion as the book's notebook, so results are comparable.
        Ok(image_io::load_grayscale_with(
            &path,
            image_io::GrayMethod::Mean,
        )?)
    } else {
        println!(
            "NOTE: {} not found (run `git submodule update --init`); using a synthetic image.",
            path.display()
        );
        Ok(synthetic_image(600, 800))
    }
}

/// Smooth blobs, stripes, concentric rings, a disk and a fine texture: a mix of
/// low-rank and high-rank structure, so truncation artifacts are visible.
pub fn synthetic_image(rows: usize, cols: usize) -> Mat {
    Mat::from_fn(rows, cols, |i, j| {
        let (y, x) = (i as f64 / rows as f64, j as f64 / cols as f64);
        let r2 = |cx: f64, cy: f64| (x - cx).powi(2) + (y - cy).powi(2);
        let mut v = 0.15 + 0.5 * (-r2(0.3, 0.4) / 0.02).exp() + 0.3 * (-r2(0.7, 0.6) / 0.05).exp();
        v += 0.1 * (40.0 * (x + 0.6 * y)).sin();
        // Concentric rings and a hard-edged disk are far from low rank.
        v += 0.12 * (90.0 * r2(0.25, 0.75).sqrt()).cos();
        if r2(0.75, 0.25) < 0.015 {
            v += 0.35;
        }
        // Deterministic pseudo-random texture.
        let h = ((i * 7919 + j * 104_729) % 1000) as f64 / 1000.0;
        v += 0.05 * (h - 0.5);
        v.clamp(0.0, 1.0)
    })
}
