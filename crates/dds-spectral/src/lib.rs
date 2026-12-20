//! Fourier, cosine and wavelet analysis (Brunton & Kutz, Ch. 2; the DCT of Ch. 3).
//!
//! FFT conventions follow `NumPy` and MATLAB: unnormalized forward transform,
//! `1/n`-normalized inverse, frequencies in FFT order.
//!
//! | Module | Book section | Contents |
//! |---|---|---|
//! | [`series`] | 2.1 | Fourier series coefficients, partial sums, truncation error |
//! | [`fft`](mod@fft) | 2.2, 2.6 | 1-D and 2-D FFT, `fftfreq`, `fftshift`, PSD, DFT matrix |
//! | [`dct`](mod@dct) | 3.3 | DCT-II/III and DCT basis matrices (SciPy conventions) |
//! | [`derivative`] | 2.2 | spectral derivatives, [`SpectralGrid`], finite differences |
//! | [`filter`] | 2.2, 2.6 | PSD denoising, FFT image compression, low-pass filter |
//! | [`pde`] | 2.3 | heat, advection and Burgers' equations, solved spectrally |
//! | [`schrodinger`] | 11.2, 11.3 | linear and nonlinear Schrödinger equations (harmonic oscillator, NLS) |
//! | [`stft`] | 2.4 | Hann window, spectrogram |
//! | [`wavelet`] | 2.5, 2.6 | Haar and Mexican hat wavelets, 2-D Haar transform, compression |

pub mod dct;
pub mod derivative;
pub mod fft;
pub mod filter;
pub mod pde;
pub mod schrodinger;
pub mod series;
pub mod stft;
pub mod wavelet;

pub use dct::{dct, dct_matrix, dct_matrix_rows, idct, idct_matrix};
pub use derivative::{SpectralGrid, forward_difference, spectral_derivative, wavenumbers};
pub use fft::{
    CMat, dft_matrix, fft, fft_in_place, fft2, fftfreq, fftshift, fftshift2, ifft, ifft_in_place,
    ifft2, ifft2_real, ifftshift, log_magnitude, psd,
};
pub use filter::{
    Compressed, PsdFilter, fft2_compress, fft2_compress_spectrum, keep_threshold, lowpass_disk,
    psd_filter,
};
pub use num_complex::Complex64;
pub use pde::{Advection, Burgers, Heat};
pub use schrodinger::Schrodinger;
pub use series::FourierSeries;
pub use stft::{Spectrogram, hann, spectrogram};
pub use wavelet::{
    Details2, HaarCoeffs2, haar, haar_compress, haar_wavedec2, haar_wavelet, mexican_hat,
};
