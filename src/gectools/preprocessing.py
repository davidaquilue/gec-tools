"""
Signal preprocessing before the targets are computed.

Signals are (n_regions, n_times) or (n_epochs, n_regions, n_times); every
function works on the last axis and keeps the shape. ``tr`` is the sampling
interval in seconds (the TR for fMRI, 1 / sfreq for M/EEG).

The default chain, as neuronumba (tools/filters.py, BandPassFilter):

    detrend -> demean -> [clip artefacts -> band-pass] -> [orthogonalise]
    -> z-score -> [envelope]

Clipping is part of the band-pass step, as in BandPassFilter: data stored
already filtered (band=None) are not clipped.
"""

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.signal import detrend as _detrend

BOLD_BAND = (0.008, 0.08)  # Hz, the usual resting-state fMRI band


def bandpass(x, tr, band, order=2):
    """Zero-phase Butterworth band-pass (Hz) along the last axis.

    Runs the filter forward and backward, so the effective order is twice
    ``order``. Order 2 and the padding (3 x the filter order, as MATLAB's
    filtfilt) are neuronumba's BandPassFilter; for M/EEG bands order 4 is
    MNE's default IIR."""
    sos = butter(order, band, btype="bandpass", fs=1 / tr, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float), axis=-1, padlen=6 * order)


def detrend(x):
    """Remove the linear trend of every signal."""
    return _detrend(np.asarray(x, dtype=float), axis=-1)


def clip_artifacts(x, n_std=3.0):
    """Clip every signal at +-n_std of its (population) standard deviation.
    As neuronumba's BandPassFilter (remove_artifacts), the lower bound uses
    the standard deviation after clipping the upper tail."""
    x = np.array(x, dtype=float)
    hi = n_std * x.std(axis=-1, keepdims=True)
    x = np.minimum(x, hi)
    lo = -n_std * x.std(axis=-1, keepdims=True)
    return np.maximum(x, lo)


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
    x,
    tr,
    band=None,
    order=2,
    detrend=True,
    clip=3.0,
    orthogonalize=False,
    envelope=False,
):
    """The lab's preprocessing chain (see the module docstring).

    x: (n_regions, n_times) or (n_epochs, n_regions, n_times); tr: sampling
    interval (s); band: (f_low, f_high) in Hz or None (use as stored, e.g.
    data already filtered by the fMRI pipeline); clip: artefacts clipped at
    +-clip standard deviations before band-passing (None: no clipping)."""
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        raise ValueError("the signals contain NaN")
    if detrend:
        x = _detrend(x, axis=-1)
    x = x - x.mean(axis=-1, keepdims=True)
    if band is not None:
        if clip:
            x = clip_artifacts(x, clip)
        x = bandpass(x, tr, band, order)
    if orthogonalize:
        x = symmetric_orthogonalize(x)
    x = zscore(x)
    if envelope:
        x = np.abs(hilbert(x, axis=-1))
    return x
