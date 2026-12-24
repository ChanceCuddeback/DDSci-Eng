//! Section 3.7: robust PCA separates faces from shadows and specularities (Fig. 3.20).
//!
//! The 64 images of one person under varying light are split into a low-rank part
//! `L` (the face) and a sparse part `S` (shadows, highlights, glasses glare) by
//! principal component pursuit.
//!
//! Run: `cargo run --release -p ch03-sparsity --bin rpca_faces`

use ch03_sparsity::{Faces, figure_path};
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::sparse::{RpcaOptions, rpca};
use skeg_lab_examples::timed;

fn main() -> anyhow::Result<()> {
    let f = Faces::load()?;
    let x = f.columns(0..f.nfaces[0]);
    let out = timed("RPCA", || rpca(x.as_ref(), &RpcaOptions::default()))?;
    println!(
        "{} iterations, converged {}; {} of {} entries of S are nonzero",
        out.iterations,
        out.converged,
        skeg_lab::core::linalg::entries(out.sparse.as_ref())
            .filter(|v| *v != 0.0)
            .count(),
        x.nrows() * x.ncols()
    );
    let col = |m: &skeg_lab::Mat, k: usize| m.col(k).iter().copied().collect::<Vec<_>>();
    let mut fig = Figure::new(4, 3).panel_size(280, 320);
    // Four of the notebook's examples (1-based image numbers 3, 4, 14, 17).
    for k in [2, 3, 13, 16] {
        fig = fig
            .panel(ImagePlot::new(f.image(&col(&x, k))).title(format!("X (image {})", k + 1)))
            .panel(ImagePlot::new(f.image(&col(&out.low_rank, k))).title("L"))
            .panel(ImagePlot::new(f.image(&col(&out.sparse, k))).title("S"));
    }
    let path = figure_path("rpca_faces.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
