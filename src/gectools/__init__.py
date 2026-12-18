"""
gectools: generative effective connectivity (GEC) from functional signals.

    preprocessing   band-pass, detrend, z-score, orthogonalise, envelope
    targets         FC, FS, autocorrelation and tau, node frequencies
    models          the lab's linear models, and wrappers for your own
    fit             fitting individual and group GECs, in parallel
    sweep           hyperparameter sweeps
    checks          reliability, SNR, fit quality, GEC similarity
    plotting        figures of all the above (imported on first use)
    matrices        FS_S / FS_A decomposition and edge vectors

Signals are (n_regions, n_times) or (n_epochs, n_regions, n_times), sampled
every ``tr`` seconds.
"""

import importlib
import importlib.metadata

from . import checks, matrices, models, preprocessing
from .fit import (
    FitResult,
    FitSettings,
    fit_gec,
    fit_group,
    fit_subject,
    fit_subjects,
    initial_matrices,
    stack_fits,
)
from .io import load_fits, save_fits
from .models import (
    CallableModel,
    Langevin,
    LinearHopf,
    NetworkMOU,
    SimulatorModel,
    get_model,
)
from .preprocessing import preprocess
from .sweep import SweepResult, make_grid, run_cell, run_sweep
from .targets import (
    Targets,
    acf,
    average_targets,
    compute_cohort_targets,
    compute_targets,
    estimate_tau,
    estimate_theta,
    peak_frequencies,
    power_spectra,
    split_halves,
    stack_targets,
)

try:
    # Set at install time from the git tag (setuptools-scm)
    __version__ = importlib.metadata.version("gec-tools")
except importlib.metadata.PackageNotFoundError:  # not installed, e.g. src/ on path
    __version__ = "0.0.0"


def __getattr__(name):
    # matplotlib is imported only when plotting is used (e.g. not on HPC)
    if name == "plotting":
        return importlib.import_module(".plotting", __name__)
    raise AttributeError(f"module 'gectools' has no attribute '{name}'")


__all__ = [
    "CallableModel",
    "FitResult",
    "FitSettings",
    "Langevin",
    "LinearHopf",
    "NetworkMOU",
    "SimulatorModel",
    "SweepResult",
    "Targets",
    "acf",
    "average_targets",
    "checks",
    "compute_cohort_targets",
    "compute_targets",
    "estimate_tau",
    "estimate_theta",
    "fit_gec",
    "fit_group",
    "fit_subject",
    "fit_subjects",
    "get_model",
    "initial_matrices",
    "load_fits",
    "make_grid",
    "matrices",
    "models",
    "peak_frequencies",
    "plotting",
    "power_spectra",
    "preprocess",
    "preprocessing",
    "run_cell",
    "run_sweep",
    "save_fits",
    "split_halves",
    "stack_fits",
    "stack_targets",
]
