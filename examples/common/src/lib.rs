//! Helpers for the chapter example binaries. Not part of the library.

use std::path::PathBuf;
use std::time::Instant;

/// The workspace root, independent of the directory `cargo run` was invoked from.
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
