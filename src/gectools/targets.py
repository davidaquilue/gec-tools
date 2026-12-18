"""
Empirical targets of the GEC fit: FC and the lagged covariance FS.

For signals x (z-scored, see ``preprocessing``):

    FC_ij = corr(x_i(t), x_j(t))
    FS_ij = <x_i(t + tau) x_j(t)> / sqrt(var_i var_j)     (zero-lag variances)

averaged over epochs. FS is stored in the model orientation (row = later
region), the same as the simulated ``expm(tau A) S``: FS_ii is the
autocorrelation at tau, and FS_A = (FS - FS') / 2 has the same sign convention
in data and model.

tau is set in samples. ``estimate_tau`` gives the lab's choice: the first lag
at which the autocorrelation, averaged over epochs, regions (and subjects),
drops to 1/e.
"""

from dataclasses import dataclass, fields, replace

import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d
from scipy.signal import periodogram

from .io import load_npz, save_npz
from .matrices import asym, edge_vectors, sym, target_matrices
from .preprocessing import preprocess

ACF_THRESHOLD = 1 / np.e
HALVES = ("odd", "even")
# peak_frequencies: how subjects are combined -> default smoothing (Hz), as
# neuronumba's filterps v2021 ("freqs") and v2015 ("psd")
PEAK_AVERAGES = {"freqs": 0.005, "psd": 0.01}


# ------------------------------------------------------------------ signals
def as_epochs(x):
    """Signals as (n_epochs, n_regions, n_times); a 2-D array is one
    epoch. The orientation is not checked: fine parcellations (e.g.
    Schaefer 400) can have more regions than samples."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError(
            f"signals must be (n_regions, n_times) or "
            f"(n_epochs, n_regions, n_times), got {x.shape}"
        )
    return x


def split_halves(x):
    """(odd, even) halves of the data: odd and even epochs, or, for a single
    epoch (fMRI), the first and second half in time."""
    x = as_epochs(x)
    if len(x) >= 2:
        return x[0::2], x[1::2]
    mid = x.shape[-1] // 2
    return x[..., :mid], x[..., mid:]


# ------------------------------------------------------------ FC, FS, ACF
def fc(x, average=True):
    """Pearson correlation: (N, N), or per epoch (n_epochs, N, N) with
    ``average=False``."""
    x = as_epochs(x)
    xc = x - x.mean(axis=-1, keepdims=True)
    xc = xc / np.linalg.norm(xc, axis=-1, keepdims=True)
    out = xc @ xc.transpose(0, 2, 1)
    return out.mean(axis=0) if average else out


def fs(x, tau, average=True):
    """Lagged covariance <x_i(t + tau) x_j(t)> divided by the zero-lag
    standard deviations, tau in samples: (N, N), or per epoch with
    ``average=False``. Rows are the later signal, as in the models' lagged
    covariance expm(tau A) S."""
    x = as_epochs(x)
    tau = int(tau)
    if not 0 < tau < x.shape[-1]:
        raise ValueError(f"tau = {tau} must be in [1, n_times)")
    later = x[..., tau:] - x[..., tau:].mean(axis=-1, keepdims=True)
    earlier = x[..., :-tau] - x[..., :-tau].mean(axis=-1, keepdims=True)
    cov = later @ earlier.transpose(0, 2, 1) / later.shape[-1]
    sd = x.std(axis=-1, ddof=1)
    out = cov / (sd[:, :, None] * sd[:, None, :])
    return out.mean(axis=0) if average else out


def acf(x, average_regions=True):
    """Autocorrelation at lags 0 .. n_times - 1, averaged over epochs and
    (by default) regions: (n_times,) or (n_regions, n_times)."""
    x = as_epochs(x)
    n = x.shape[-1]
    xc = x - x.mean(axis=-1, keepdims=True)
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(xc, n=nfft, axis=-1)
    out = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=-1)[..., :n]
    out = out / np.maximum(out[..., :1], np.finfo(float).eps)
    return out.mean(axis=(0, 1)) if average_regions else out.mean(axis=0)


def estimate_tau(x, threshold=ACF_THRESHOLD):
    """First lag (samples, >= 1) at which the mean autocorrelation drops to
    ``threshold`` (1/e).

    x: the signals of one subject, or a list of subjects, whose
    autocorrelations are averaged (over their common lags) as in the lab's
    pipeline, so that all subjects share one tau."""
    subjects = [x] if isinstance(x, np.ndarray) else list(x)
    acfs = [acf(s) for s in subjects]
    n = min(len(a) for a in acfs)
    mean = np.mean([a[:n] for a in acfs], axis=0)
    below = np.flatnonzero(mean <= threshold)
    if below.size == 0:
        raise RuntimeError(
            f"the mean autocorrelation never drops to "
            f"{threshold:.3g} within {n - 1} samples"
        )
    return max(1, int(below[0]))


def estimate_theta(targets, return_rates=False):
    """Mean decay rate (1/s) of the regions, the ``theta`` of the network
    model: -ln(acf_i(tau)) / tau_s, with acf_i(tau) = FS_ii averaged over
    the subjects. Regions with acf(tau) outside (0, 1) are left out.

    targets: a Targets or a list of them (same tau)."""
    ts = [targets] if isinstance(targets, Targets) else list(targets)
    _check_same_tau(ts)
    acf_tau = np.mean([np.diag(t.fs) for t in ts], axis=0)
    valid = (acf_tau > 0) & (acf_tau < 1)
    rates = np.full(acf_tau.shape, np.nan)
    rates[valid] = -np.log(acf_tau[valid]) / ts[0].tau_s
    theta = float(np.nanmean(rates))
    return (theta, rates) if return_rates else theta


# --------------------------------------------------------- node frequencies
def power_spectra(x, tr, n_grid=None):
    """PSD of every region: the periodogram (|FFT|^2, no window, as
    neuronumba's filterps), mean over epochs. On the FFT frequencies
    k / (n_times tr) up to Nyquist, or interpolated onto ``n_grid`` points
    0 .. Nyquist. Returns (grid, psd (N, n_freqs))."""
    x = as_epochs(x)
    f, p = periodogram(x, fs=1 / tr, axis=-1)
    p = p.mean(axis=0)
    if n_grid is None:
        return f, p
    grid = np.linspace(0, f[-1], n_grid)
    return grid, _on_grid(grid, f, p)


def _on_grid(grid, f, psd):
    """psd (N, len(f)) interpolated onto ``grid``."""
    if len(f) == len(grid) and np.allclose(f, grid):
        return psd
    return np.array([np.interp(grid, f, region) for region in psd])


def smooth_spectra(grid, psd, sigma):
    """PSDs smoothed along frequency by a Gaussian of standard deviation
    ``sigma`` (Hz), corrected at the edges (as the lab's gaussfilt: the
    kernel is cut where it falls below 1e-6 of its height)."""
    if not sigma:
        return psd
    kw = {
        "sigma": sigma / (grid[1] - grid[0]),
        "axis": -1,
        "mode": "constant",
        "truncate": np.sqrt(2 * np.log(1e6)),
    }
    return gaussian_filter1d(psd, **kw) / gaussian_filter1d(np.ones(len(grid)), **kw)


def _peaks(grid, psd, fmin, fmax):
    """Frequency of each region's maximum within [fmin, fmax]."""
    fmin = grid[1] if fmin is None else fmin
    fmax = grid[-1] if fmax is None else fmax
    inside = (grid >= fmin) & (grid <= fmax)
    if not inside.any():
        raise ValueError(
            f"no frequency in [{fmin}, {fmax}] Hz (Nyquist {grid[-1]:.4g} Hz)"
        )
    return grid[inside][np.argmax(psd[:, inside], axis=1)]


def peak_frequencies(
    x, tr, fmin=None, fmax=None, average="freqs", sigma=None, return_psd=False
):
    """Peak frequency (Hz) of every region, the node frequencies of the
    linear Hopf model, as neuronumba's filterps:

    average="freqs"  (default, filterps v2021, neuronumba's HFreq) each
                     subject's spectra are smoothed by a Gaussian of
                     ``sigma`` = 0.005 Hz and peaked; the peak frequencies
                     are averaged over subjects.
    average="psd"    (filterps v2015) the spectra are averaged over subjects,
                     smoothed (``sigma`` = 0.01 Hz) and peaked once.

    x: the (preprocessed) signals of one subject or a list of subjects;
    spectra from power_spectra. sigma: 0 for no smoothing. Peaks within
    [fmin, fmax] (default: up to Nyquist, without 0 Hz). With ``return_psd``
    returns (freqs, grid, psd): the smoothed spectra averaged over subjects,
    on the grid of the shortest recording."""
    if average not in PEAK_AVERAGES:
        raise ValueError(f"average '{average}' is not one of {list(PEAK_AVERAGES)}")
    sigma = PEAK_AVERAGES[average] if sigma is None else sigma
    subjects = [x] if isinstance(x, np.ndarray) else list(x)
    spectra = [power_spectra(s, tr) for s in subjects]
    grid = min((g for g, _ in spectra), key=len)
    if average == "psd":
        mean = np.mean([_on_grid(grid, g, p) for g, p in spectra], axis=0)
        psd = smooth_spectra(grid, mean, sigma)
        freqs = _peaks(grid, psd, fmin, fmax)
    else:
        smoothed = [(g, smooth_spectra(g, p, sigma)) for g, p in spectra]
        freqs = np.mean([_peaks(g, p, fmin, fmax) for g, p in smoothed], axis=0)
        psd = np.mean([_on_grid(grid, g, p) for g, p in smoothed], axis=0)
    return (freqs, grid, psd) if return_psd else freqs


# ------------------------------------------------------------------ Targets
@dataclass
class Targets:
    """The targets of one subject (or of a group): FC and FS at lag ``tau``
    (samples) of signals sampled every ``tr`` seconds.

    ``fc_odd`` ... ``fs_even``: the same from the two halves of the data
    (split-half checks and fits); ``fc_epochs`` / ``fs_epochs``: per epoch,
    (n_epochs, N, N), for the epoch-level SNR checks. All optional."""

    fc: np.ndarray
    fs: np.ndarray
    tau: int | str
    tr: float
    subject: str | None = None
    n_epochs: int = 1
    fc_odd: np.ndarray | None = None
    fs_odd: np.ndarray | None = None
    fc_even: np.ndarray | None = None
    fs_even: np.ndarray | None = None
    fc_epochs: np.ndarray | None = None
    fs_epochs: np.ndarray | None = None

    def __post_init__(self):
        self.fc = np.asarray(self.fc, dtype=float)
        self.fs = np.asarray(self.fs, dtype=float)
        self.tau, self.tr = int(self.tau), float(self.tr)
        if self.fc.shape != self.fs.shape or self.fc.ndim != 2:
            raise ValueError(
                f"fc {self.fc.shape} and fs {self.fs.shape} "
                f"must be the same (N, N) shape"
            )

    def __repr__(self):
        halves = ", halves" if self.has_halves else ""
        name = f"{self.subject!r}, " if self.subject else ""
        return (
            f"Targets({name}{self.n_regions} regions, tau={self.tau} "
            f"({self.tau_s:.4g} s){halves})"
        )

    @property
    def tau_s(self):
        """The lag in seconds, as the model needs it."""
        return self.tau * self.tr

    @property
    def n_regions(self):
        return len(self.fc)

    @property
    def fs_s(self):
        return sym(self.fs)

    @property
    def fs_a(self):
        return asym(self.fs)

    @property
    def has_halves(self):
        return all(
            getattr(self, f"{k}_{h}") is not None for k in ("fc", "fs") for h in HALVES
        )

    def matrices(self):
        """dict FC, FS, FS_S, FS_A."""
        return target_matrices(self.fc, self.fs)

    def edges(self):
        """dict FC, FS, FS_S, FS_A of edge vectors (see matrices)."""
        return edge_vectors(self.fc, self.fs)

    def half(self, which):
        """The targets of one half ("odd" or "even") as Targets."""
        if which not in HALVES:
            raise ValueError(f"half must be one of {HALVES}")
        if not self.has_halves:
            raise ValueError("these targets have no halves")
        return Targets(
            fc=getattr(self, f"fc_{which}"),
            fs=getattr(self, f"fs_{which}"),
            tau=self.tau,
            tr=self.tr,
            subject=self.subject,
        )

    def save(self, path):
        arrays = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }
        return save_npz(path, **arrays)

    @classmethod
    def load(cls, path):
        data = load_npz(path)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _check_same_tau(targets):
    if len({(t.tau, t.tr) for t in targets}) > 1:
        raise ValueError("the targets have different tau / tr")


def compute_targets(
    x, tr, tau="auto", subject=None, halves=True, keep_epochs=False, **prep
):
    """Targets of one subject.

    x: signals (n_regions, n_times) or (n_epochs, n_regions, n_times); tr:
    sampling interval (s); tau: lag in samples, or "auto" (estimate_tau on
    this subject; for a cohort use compute_cohort_targets, which shares one
    tau). ``prep``: options of preprocessing.preprocess (band, order,
    detrend, orthogonalize, envelope); with none given the data are used as
    passed, assumed preprocessed. keep_epochs: also keep the per-epoch
    matrices (multi-epoch data)."""
    x = as_epochs(x)
    if prep:
        x = preprocess(x, tr, **prep)
    if tau == "auto":
        tau = estimate_tau(x)
    fc_e, fs_e = fc(x, average=False), fs(x, tau, average=False)
    out = Targets(
        fc=fc_e.mean(axis=0),
        fs=fs_e.mean(axis=0),
        tau=tau,
        tr=tr,
        subject=subject,
        n_epochs=len(x),
    )
    if halves:
        for name, part in zip(HALVES, split_halves(x)):
            setattr(out, f"fc_{name}", fc(part))
            setattr(out, f"fs_{name}", fs(part, tau))
    if keep_epochs and len(x) > 1:
        out.fc_epochs, out.fs_epochs = fc_e, fs_e
    return out


def compute_cohort_targets(
    xs, tr, tau="auto", subjects=None, halves=True, keep_epochs=False, n_jobs=1, **prep
):
    """Targets of every subject of a cohort, with one shared tau.

    xs: list of signals (one array per subject; lengths may differ);
    tau: samples, or "auto": estimate_tau over all subjects (the mean
    autocorrelation drops to 1/e), as in the lab's pipeline. Other
    arguments as compute_targets; subjects are processed in parallel."""
    subjects = list(subjects) if subjects is not None else [None] * len(xs)
    if len(subjects) != len(xs):
        raise ValueError(f"{len(subjects)} subject names for {len(xs)} recordings")
    parallel = Parallel(n_jobs=n_jobs)
    if prep:
        xs = parallel(delayed(preprocess)(as_epochs(x), tr, **prep) for x in xs)
    if tau == "auto":
        tau = estimate_tau(xs)
    return parallel(
        delayed(compute_targets)(x, tr, tau, s, halves, keep_epochs)
        for x, s in zip(xs, subjects)
    )


def average_targets(targets, subject="group"):
    """Group-average targets (mean FC, FS and halves) for a group GEC. All
    targets must share tau and tr; per-epoch matrices are dropped."""
    targets = list(targets)
    _check_same_tau(targets)
    mean = lambda key: np.mean([getattr(t, key) for t in targets], axis=0)
    out = Targets(
        fc=mean("fc"),
        fs=mean("fs"),
        tau=targets[0].tau,
        tr=targets[0].tr,
        subject=subject,
        n_epochs=sum(t.n_epochs for t in targets),
    )
    if all(t.has_halves for t in targets):
        out = replace(
            out, **{f"{k}_{h}": mean(f"{k}_{h}") for k in ("fc", "fs") for h in HALVES}
        )
    return out


def stack_targets(targets, key="fc"):
    """(n_subjects, N, N) stack of one field (e.g. "fs_odd")."""
    return np.stack([getattr(t, key) for t in targets])
