//! Section 2.6: the 2-D FFT of an image as row FFTs followed by column FFTs (Fig. 2.24).
//!
//! Run: `cargo run -p ch02-fourier --bin fft2_image`

use ch02_fourier::{figure_path, load_dog};
use skeg_lab::Mat;
use skeg_lab::plot::{Figure, ImagePlot};
use skeg_lab::spectral::{fft, fft2, fftshift, fftshift2, log_magnitude};
use skeg_lab_examples::timed;

fn main() -> anyhow::Result<()> {
    let b = load_dog()?;
    let (r, c) = (b.nrows(), b.ncols());

    // Row-wise FFT (shifted so zero frequency sits in the middle column).
    let rows = timed("row FFTs", || {
        let mut m = Mat::zeros(r, c);
        for i in 0..r {
            let row: Vec<f64> = b.row(i).iter().copied().collect();
            for (j, z) in fftshift(&fft(&row)).iter().enumerate() {
                m[(i, j)] = (z.norm() + 1e-12).ln();
            }
        }
        m
    });
    // Columns of that, i.e. the full 2-D FFT.
    let full = timed("2-D FFT", || fft2(b.as_ref()));
    let spec = log_magnitude(&fftshift2(&full), 1e-12);
    println!(
        "{r} x {c} image; |X(0,0)| = {:.1} = sum of all pixels",
        full[(0, 0)].norm()
    );

    let path = figure_path("fft2_image.png");
    Figure::new(1, 3)
        .panel_size(450, 600)
        .panel(ImagePlot::new(b).title("Image").range(0.0, 1.0))
        .panel(ImagePlot::new(rows).title("log |FFT of each row|"))
        .panel(ImagePlot::new(spec).title("log |2-D FFT| (shifted)"))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
