"""
Signal preprocessing before the targets are computed.

Signals are (n_regions, n_times) or (n_epochs, n_regions, n_times); every
function works on the last axis and keeps the shape. ``tr`` is the sampling
interval in seconds (the TR for fMRI, 1 / sfreq for M/EEG).

The default chain, as in the lab's pipeline:

    band-pass (optional) -> detrend -> [orthogonalise] -> z-score -> [envelope]
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal import detrend as _detrend

BOLD_BAND = (0.008, 0.08)  # Hz, the usual resting-state fMRI band


def bandpass(x, tr, band, order=4):
    """Zero-phase Butterworth band-pass (Hz) along the last axis.

    ``sosfiltfilt`` runs the filter forward and backward, so the effective
    order is twice ``order``. The lab's fMRI pipeline uses order 2 for the
    BOLD band, M/EEG order 4 (MNE's default IIR)."""
    sos = butter(order, band, btype="bandpass", fs=1 / tr, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float), axis=-1)


def detrend(x):
    """Remove the linear trend of every signal."""
    return _detrend(np.asarray(x, dtype=float), axis=-1)


def zscore(x):
    """Zero mean, unit (population) standard deviation per signal."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)


def envelope(x):
    """Amplitude envelope |hilbert(x)| (band-limited M/EEG)."""
    return np.abs(hilbert(np.asarray(x, dtype=float), axis=-1))


def symmetric_orthogonalize(x):
    """Symmetric (Löwdin) orthogonalisation against source leakage
    (Colclough et al. 2015), from the covariance pooled over epochs. Each
    region keeps the sign of its original signal."""
    x = np.asarray(x, dtype=float)
    single = x.ndim == 2
    if single:
        x = x[None]
    n_regions = x.shape[1]
    pooled = x.transpose(1, 0, 2).reshape(n_regions, -1)
    pooled = pooled - pooled.mean(axis=1, keepdims=True)
    lam, V = np.linalg.eigh(pooled @ pooled.T / pooled.shape[1])
    # Cutoff relative to the largest eigenvalue: an absolute one depends on
    # the units of the data (EEG in volts has eigenvalues down to ~1e-16)
    threshold = lam[-1] * n_regions * np.finfo(float).eps
    inv_sqrt = np.where(lam > threshold, 1 / np.sqrt(np.abs(lam)), 0)
    y = np.einsum("ij,ejt->eit", (V * inv_sqrt) @ V.T, x)
    sign = np.sign(np.einsum("eit,eit->i", x, y))
    y = y * np.where(sign == 0, 1, sign)[None, :, None]
    return y[0] if single else y


def preprocess(
    x, tr, band=None, order=4, detrend=True, orthogonalize=False, envelope=False
):
    """The lab's preprocessing chain.

    x: (n_regions, n_times) or (n_epochs, n_regions, n_times); tr: sampling
    interval (s); band: (f_low, f_high) in Hz or None (use as stored, e.g.
    data already filtered by the fMRI pipeline)."""
    x = np.asarray(x, dtype=float)
    if band is not None:
        x = bandpass(x, tr, band, order)
    if detrend:
        x = _detrend(x, axis=-1)
    if orthogonalize:
        x = symmetric_orthogonalize(x)
    x = zscore(x)
    if envelope:
        x = np.abs(hilbert(x, axis=-1))
    return x
