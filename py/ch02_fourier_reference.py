"""Export reference arrays for the Ch. 2 (Fourier and wavelet) examples.

Each block mirrors one notebook in reference/databook_python/CH02, with a fixed
seed where the notebook draws random numbers. Images are scaled to [0, 1] like the
Rust loader.

Run: pixi run export-ref
Writes output/reference/ch02_*.npy, which the ignored tests in
examples/ch02-fourier/tests/ compare against.
"""
from pathlib import Path

import numpy as np
import pywt
import scipy.io
from matplotlib import mlab
from matplotlib.image import imread
from scipy import interpolate
from scipy.integrate import odeint

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "reference" / "databook_python" / "DATA"
OUT = ROOT / "output" / "reference"
OUT.mkdir(parents=True, exist_ok=True)


def save(name, arr):
    np.save(OUT / f"ch02_{name}.npy", np.ascontiguousarray(np.asarray(arr, dtype=np.float64)))


# --- CH02_SEC01_0_InnerProduct: cubic-spline interpolation of two sampled functions ---
f = np.array([0, 0, .1, .2, .25, .2, .25, .3, .35, .43, .45, .5, .55, .5, .4, .425, .45, .425, .4, .35, .3, .25, .225, .2, .1, 0, 0])
g = np.array([0, 0, .025, .1, .2, .175, .2, .25, .25, .3, .32, .35, .375, .325, .3, .275, .275, .25, .225, .225, .2, .175, .15, .15, .05, 0, 0])
g = g - 0.025 * np.ones_like(g)
x = 0.1 * np.arange(1, len(f) + 1)
xf = np.arange(0.1, x[-1], 0.01)
save("spline_xf", xf)
save("spline_f", interpolate.interp1d(x, f, kind="cubic")(xf))
save("spline_g", interpolate.interp1d(x, g, kind="cubic")(xf))
# Same data through CubicSpline, with both end conditions and extrapolation.
xe = np.linspace(0.0, 2.9, 59)
save("spline_xe", xe)
save("spline_f_notaknot", interpolate.CubicSpline(x, f, bc_type="not-a-knot")(xe))
save("spline_f_natural", interpolate.CubicSpline(x, f, bc_type="natural")(xe))
save("spline_f_natural_deriv", interpolate.CubicSpline(x, f, bc_type="natural")(xe, 1))
print(f"spline: {len(xf)} fine points")

# --- CH02_SEC01_1_FourierSines: hat function, coefficients and truncation error ---
dx = 0.001
L = np.pi
x = L * np.arange(-1 + dx, 1 + dx, dx)
n = len(x)
nquart = int(np.floor(n / 4))
f = np.zeros_like(x)
f[nquart:2 * nquart] = (4 / n) * np.arange(1, nquart + 1)
f[2 * nquart:3 * nquart] = np.ones(nquart) - (4 / n) * np.arange(0, nquart)

A0 = np.sum(f * np.ones_like(x)) * dx
fFS = (A0 / 2) * np.ones_like(f)
kmax = 100
A = np.zeros(kmax)
B = np.zeros(kmax)
ERR = np.zeros(kmax)
A[0] = A0 / 2
ERR[0] = np.linalg.norm(f - fFS) / np.linalg.norm(f)
for k in range(1, kmax):
    A[k] = np.sum(f * np.cos(np.pi * k * x / L)) * dx
    B[k] = np.sum(f * np.sin(np.pi * k * x / L)) * dx
    fFS = fFS + A[k] * np.cos(k * np.pi * x / L) + B[k] * np.sin(k * np.pi * x / L)
    ERR[k] = np.linalg.norm(f - fFS) / np.linalg.norm(f)
save("hat_f", f)
save("hat_a", A)  # A[0] holds a_0 / 2, as in the notebook
save("hat_b", B)
save("hat_err", ERR)
print(f"hat: n = {n}, A[1] = {A[1]:.6f}, ERR[99] = {ERR[-1]:.3e}")

# --- CH02_SEC01_2_Gibbs: square wave, 100-term partial sum ---
dx = 0.01
L = 2 * np.pi
x = np.arange(0, L + dx, dx)
n = len(x)
nquart = int(np.floor(n / 4))
f = np.zeros_like(x)
f[nquart:3 * nquart] = 1
A0 = np.sum(f * np.ones_like(x)) * dx * 2 / L
fFS = A0 / 2 * np.ones_like(f)
for k in range(1, 101):
    Ak = np.sum(f * np.cos(2 * np.pi * k * x / L)) * dx * 2 / L
    Bk = np.sum(f * np.sin(2 * np.pi * k * x / L)) * dx * 2 / L
    fFS = fFS + Ak * np.cos(2 * k * np.pi * x / L) + Bk * np.sin(2 * k * np.pi * x / L)
save("gibbs_fs100", fFS)
print(f"gibbs: n = {n}, overshoot max = {fFS.max():.4f}")

# CH02_SEC01_2_Gibbs_Movie: the same construction on [0, 10]; keep a few frames.
dx = 0.01
L = 10
x = np.arange(0, L + dx, dx)
n = len(x)
nquart = int(np.floor(n / 4))
f = np.zeros_like(x)
f[nquart:3 * nquart] = 1
A0 = np.sum(f * np.ones_like(x)) * dx * 2 / L
fFS = A0 / 2 * np.ones_like(f)
all_fFS = np.zeros((len(fFS), 101))
all_fFS[:, 0] = fFS
for k in range(1, 101):
    Ak = np.sum(f * np.cos(2 * np.pi * k * x / L)) * dx * 2 / L
    Bk = np.sum(f * np.sin(2 * np.pi * k * x / L)) * dx * 2 / L
    fFS = fFS + Ak * np.cos(2 * k * np.pi * x / L) + Bk * np.sin(2 * k * np.pi * x / L)
    all_fFS[:, k] = fFS
GIBBS_FRAMES = [0, 1, 5, 20, 100]
save("gibbs_movie_frames", all_fFS[:, GIBBS_FRAMES])
print(f"gibbs movie: n = {n}, frames {GIBBS_FRAMES}")

# --- CH02_SEC02_2_Denoise: PSD threshold filter ---
rng = np.random.default_rng(0)
dt = 0.001
t = np.arange(0, 1, dt)
f = np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 120 * t)
f = f + 2.5 * rng.standard_normal(len(t))
n = len(t)
fhat = np.fft.fft(f, n)
PSD = (fhat * np.conj(fhat) / n).real
indices = PSD > 100
ffilt = np.fft.ifft(indices * fhat).real
save("denoise_noisy", f)
save("denoise_psd", PSD)
save("denoise_filtered", ffilt)
print(f"denoise: kept {indices.sum()} coefficients")

# --- CH02_SEC02_3_SpectralDerivative ---
n = 128
L = 30
dx = L / n
x = np.arange(-L / 2, L / 2, dx, dtype="complex128")
f = np.cos(x) * np.exp(-np.power(x, 2) / 25)
dfFD = np.zeros(len(f), dtype="complex128")
for kappa in range(len(f) - 1):
    dfFD[kappa] = (f[kappa + 1] - f[kappa]) / dx
dfFD[-1] = dfFD[-2]
fhat = np.fft.fft(f)
kappa = np.fft.fftshift((2 * np.pi / L) * np.arange(-n / 2, n / 2))
dfFFT = np.real(np.fft.ifft(kappa * fhat * 1j))
save("deriv_fd", dfFD.real)
save("deriv_fft", dfFFT)


# --- CH02_SEC03_*: spectral PDEs, integrated with odeint as in the notebooks ---
def ri(z):
    return np.concatenate((z.real, z.imag))


# Heat
a, L, N = 1, 100, 1000
dx = L / N
x = np.arange(-L / 2, L / 2, dx)
kappa = 2 * np.pi * np.fft.fftfreq(N, d=dx)
u0 = np.zeros_like(x)
u0[int((L / 2 - L / 10) / dx):int((L / 2 + L / 10) / dx)] = 1
t = np.arange(0, 10, 0.1)


def rhs_heat(uhat_ri, t, kappa, a):
    uhat = uhat_ri[:N] + 1j * uhat_ri[N:]
    return ri(-a**2 * np.power(kappa, 2) * uhat)


uhat_ri = odeint(rhs_heat, ri(np.fft.fft(u0)), t, args=(kappa, a))
uhat = uhat_ri[:, :N] + 1j * uhat_ri[:, N:]
u = np.fft.ifft(uhat, axis=1).real
save("heat_u", u)  # rows are times, as in the notebook
print(f"heat: u {u.shape}")

# Wave (one-way advection)
c, L, N = 2, 20, 1000
dx = L / N
x = np.arange(-L / 2, L / 2, dx)
kappa = 2 * np.pi * np.fft.fftfreq(N, d=dx)
u0 = 1 / np.cosh(x)
dt = 0.025
t = np.arange(0, 100 * dt, dt)


def rhs_wave(uhat_ri, t, kappa, c):
    uhat = uhat_ri[:N] + 1j * uhat_ri[N:]
    return ri(-c * 1j * kappa * uhat)


uhat_ri = odeint(rhs_wave, ri(np.fft.fft(u0)), t, args=(kappa, c))
uhat = uhat_ri[:, :N] + 1j * uhat_ri[:, N:]
u = np.fft.ifft(uhat, axis=1).real
save("wave_u", u)
print(f"wave: u {u.shape}")

# Burgers
nu, L, N = 0.001, 20, 1000
dx = L / N
x = np.arange(-L / 2, L / 2, dx)
kappa = 2 * np.pi * np.fft.fftfreq(N, d=dx)
u0 = 1 / np.cosh(x)
t = np.arange(0, 100 * dt, dt)


def rhs_burgers(u, t, kappa, nu):
    uhat = np.fft.fft(u)
    d_u = np.fft.ifft(1j * kappa * uhat)
    dd_u = np.fft.ifft(-np.power(kappa, 2) * uhat)
    return (-u * d_u + nu * dd_u).real


u = odeint(rhs_burgers, u0, t, args=(kappa, nu))
save("burgers_u", u)
print(f"burgers: u {u.shape}")

# --- CH02_SEC04_1_SpectrogramChirp ---
dt = 0.001
t = np.arange(0, 2, dt)
f0, f1, t1 = 50, 250, 2
x = np.cos(2 * np.pi * t * (f0 + (f1 - f0) * np.power(t, 2) / (3 * t1**2)))
Pxx, freqs, bins = mlab.specgram(x, NFFT=128, Fs=1 / dt, noverlap=120)
save("chirp_power", Pxx)
save("chirp_freqs", freqs)
save("chirp_times", bins)
print(f"chirp spectrogram: {Pxx.shape}")

# --- CH02_SEC04_2_SpectrogramBeethoven (the notebook's .mat alternative to the mp3) ---
mat = scipy.io.loadmat(DATA / "beethoven_40sec.mat")
y = mat["y"][0].astype(np.float64)
FS = int(mat["FS"][0][0])
Pxx, freqs, bins = mlab.specgram(y, NFFT=8192, Fs=FS, noverlap=2048)
save("beethoven_power", Pxx)
print(f"beethoven spectrogram: {Pxx.shape}")

# --- CH02_SEC06_*: dog image ---
B = np.mean(imread(DATA / "dog.jpg"), -1) / 255.0
STRIDE = 8  # full images are large; compare a strided subsample plus full-size errors
nrm = np.linalg.norm(B)

# FFT compression (CH02_SEC06_2_Compress)
Bt = np.fft.fft2(B)
Btsort = np.sort(np.abs(Bt.reshape(-1)))
keeps = (0.1, 0.05, 0.01, 0.002)
errs = []
for keep in keeps:
    thresh = Btsort[int(np.floor((1 - keep) * len(Btsort)))]
    Alow = np.fft.ifft2(Bt * (np.abs(Bt) > thresh)).real
    errs.append(np.linalg.norm(B - Alow) / nrm)
    save(f"fft_compress_{keep}", Alow[::STRIDE, ::STRIDE])
save("fft_compress_err", errs)
print(f"FFT compression errors at keep = {keeps}: {np.round(errs, 5)}")

# Low-pass disk (CH02_SEC06_3_Denoise), on the clean image so the result is
# deterministic. Centered on frequency 0; the notebook's meshgrid is one bin off.
nx, ny = B.shape
KX, KY = np.meshgrid(np.fft.fftfreq(ny, 1 / ny), np.fft.fftfreq(nx, 1 / nx))
Bfilt = np.fft.ifft2(Bt * (KX**2 + KY**2 < 150**2)).real
save("lowpass", Bfilt[::STRIDE, ::STRIDE])
save("lowpass_err", [np.linalg.norm(B - Bfilt) / nrm])
X, Y = np.meshgrid(np.arange(-ny / 2 + 1, ny / 2 + 1), np.arange(-nx / 2 + 1, nx / 2 + 1))
Bnb = np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(Bt) * (X**2 + Y**2 < 150**2))).real
print(f"low-pass: centered vs notebook mask differ by {np.linalg.norm(Bfilt - Bnb) / nrm:.2e} (relative)")

# Haar conventions on a small odd-shaped matrix: coefficient layout and reconstruction
small = np.random.default_rng(1).standard_normal((13, 10))
coeffs = pywt.wavedec2(small, wavelet="db1", level=3)
arr, _ = pywt.coeffs_to_array(coeffs)
save("haar_small_input", small)
save("haar_small_array", arr)
save("haar_small_recon", pywt.waverec2(coeffs, wavelet="db1")[:13, :10])

# 2-level decomposition image (CH02_SEC06_4_Wavelet)
coeffs = pywt.wavedec2(B, wavelet="db1", level=2)
coeffs[0] /= np.abs(coeffs[0]).max()
for lvl in range(2):
    coeffs[lvl + 1] = [d / np.abs(d).max() for d in coeffs[lvl + 1]]
arr, _ = pywt.coeffs_to_array(coeffs)
save("wavelet_array", arr[::STRIDE, ::STRIDE])

# Wavelet compression (CH02_SEC06_5_WaveletCompress). The threshold is taken over
# the coefficients themselves; the notebook sorts the zero-padded coeffs_to_array
# output, which is compared below.
coeffs = pywt.wavedec2(B, wavelet="db1", level=4)
coeff_arr, coeff_slices = pywt.coeffs_to_array(coeffs)
flat = np.concatenate([coeffs[0].ravel()] + [d.ravel() for lvl in coeffs[1:] for d in lvl])
Csort = np.sort(np.abs(flat))
Csort_nb = np.sort(np.abs(coeff_arr.reshape(-1)))
keeps = (0.1, 0.05, 0.01, 0.005)
errs = []
for keep in keeps:
    thresh = Csort[int(np.floor((1 - keep) * len(Csort)))]
    thresh_nb = Csort_nb[int(np.floor((1 - keep) * len(Csort_nb)))]
    Cfilt = coeff_arr * (np.abs(coeff_arr) > thresh)
    rec = pywt.waverec2(pywt.array_to_coeffs(Cfilt, coeff_slices, output_format="wavedec2"), wavelet="db1")
    errs.append(np.linalg.norm(B - rec) / nrm)
    save(f"wavelet_compress_{keep}", rec[::STRIDE, ::STRIDE])
    print(f"  keep {keep}: threshold {thresh:.6f} (notebook's padded sort: {thresh_nb:.6f})")
save("wavelet_compress_err", errs)
print(f"wavelet compression errors at keep = {keeps}: {np.round(errs, 5)}")
