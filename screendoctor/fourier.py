"""Remove the periodic pixel grid and moire with a 2-D Fourier notch filter.

A periodic pattern puts its energy in a few sharp peaks of the spectrum. A
crack or a dead pixel is not periodic, so its energy is spread everywhere.
Deleting just the peaks removes the grid and leaves the defects.
"""
import cv2
import numpy as np


def _frequencies(h, w):
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    return np.hypot(fy, fx)


def notch_mask(log_spectrum, r_min=0.15, threshold=0.55):
    """Gain in [0, 1] per frequency; 0 where an isolated peak was found.

    r_min protects low frequencies (cycles/pixel), where the image itself lives.
    threshold is how far (in natural-log units) a peak must rise above its
    surroundings. Peaks are compared with a *local* background because the
    spectrum of any photo falls off steeply away from the centre.
    """
    s = log_spectrum.astype(np.float32)
    excess = cv2.GaussianBlur(s, (0, 0), 4) - cv2.GaussianBlur(s, (0, 0), 50)
    peaks = (excess > threshold) & (_frequencies(*s.shape) > r_min)
    grown = cv2.dilate(peaks.astype(np.float32), np.ones((17, 17), np.uint8))
    # Soft edges: a hard-edged hole in frequency would ring in the image.
    return 1 - np.clip(cv2.GaussianBlur(grown, (0, 0), 6), 0, 1)


def remove_grid(image, r_min=0.15, threshold=0.55, return_spectra=False):
    """Return the image without its pixel grid (uint8, same shape)."""
    h, w = image.shape[:2]
    # Mirror padding hides the jump between opposite borders, which the DFT
    # (it assumes a periodic image) would turn into a bright cross.
    pad = 64
    H, W = cv2.getOptimalDFTSize(h + 2 * pad), cv2.getOptimalDFTSize(w + 2 * pad)
    a = cv2.copyMakeBorder(image, pad, H - h - pad, pad, W - w - pad,
                           cv2.BORDER_REFLECT_101).astype(np.float32)
    a = np.atleast_3d(a)
    spectra = [np.fft.fftshift(np.fft.fft2(a[..., c])) for c in range(a.shape[2])]
    log_mag = np.log1p(sum(np.abs(f) for f in spectra))
    gain = notch_mask(log_mag, r_min, threshold)
    out = np.stack([np.fft.ifft2(np.fft.ifftshift(f * gain)).real for f in spectra], -1)
    out = np.clip(np.rint(out[pad:pad + h, pad:pad + w]), 0, 255).astype(np.uint8)
    out = out.reshape(image.shape)
    return (out, log_mag, gain) if return_spectra else out


def draw_spectra(log_mag, gain, width=700):
    """Spectrum before and after filtering, side by side."""
    lo, hi = np.percentile(log_mag, (5, 99.95))
    size = (width, round(width * log_mag.shape[0] / log_mag.shape[1]))
    views = []
    for s in (log_mag, np.log1p(np.expm1(log_mag) * gain)):
        v = (np.clip((s - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        views.append(cv2.applyColorMap(cv2.resize(v, size, interpolation=cv2.INTER_AREA),
                                       cv2.COLORMAP_INFERNO))
    return np.hstack(views)
