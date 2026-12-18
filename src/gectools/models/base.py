"""
The model interface the fitter relies on.

A model maps a coupling matrix C (N x N) to the simulated targets:

    observables(C, tau_s) -> (FC, FS)      required

and may define

    prepare(C0)    initial coupling from the SC (or random) matrix;
                   default: |C0|, symmetrised, then normalize
    normalize(C)   constraint re-applied after every learning step;
                   default: none
    friction(C)    the matrix reported as the GEC; default: C
    jacobian(C)    drift A of the full state (linear models), stored with the
                   fit when defined

Anything with an ``observables`` method works; subclassing Model only adds
the defaults.
"""

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from ..matrices import cov2corr

FS_NORMS = ("zerolag", "lagged")


class Model:
    """Base class of the GEC models (see the module docstring)."""

    def prepare(self, C0):
        C = np.abs(np.asarray(C0, dtype=float))
        return self.normalize((C + C.T) / 2)

    def normalize(self, C):
        return C

    def friction(self, C):
        return C

    def observables(self, C, tau_s):
        raise NotImplementedError

    def params(self):
        """The model's parameters, stored with the fits."""
        return {
            k: v
            for k, v in vars(self).items()
            if not k.startswith("_") and not callable(v)
        }

    def __repr__(self):
        shown = ", ".join(
            f"{k}={v!r}" for k, v in self.params().items() if np.ndim(v) == 0
        )
        return f"{type(self).__name__}({shown})"


def stationary_cov(A, sigma):
    """Stationary covariance S of dx/dt = A x + sigma xi:
    A S + S A' = -sigma^2 I."""
    S = solve_continuous_lyapunov(A, -(sigma**2) * np.eye(len(A)))
    return (S + S.T) / 2


def lagged_cov(A, S, tau_s):
    """Lagged covariance <x(t + tau) x(t)'> = expm(tau A) S."""
    return expm(tau_s * A) @ S


class LinearSystem(Model):
    """dx/dt = A(C) x + sigma xi, with the targets computed analytically.

    Subclasses define ``jacobian(C)`` (and usually ``normalize``). The first
    N state variables are the observed regions. FS is divided by the
    zero-lag variances ("zerolag", the default, as the empirical FS and
    neuronumba) or by its own diagonal ("lagged", the original MATLAB
    choice, FS_ii = 1). ``use_abs``
    takes |S| before the targets (legacy behaviour)."""

    fs_norm = "zerolag"
    use_abs = False

    def __init__(self, sigma=0.05, fs_norm=None):
        self.sigma = sigma
        if fs_norm is not None:
            if fs_norm not in FS_NORMS:
                raise ValueError(f"fs_norm must be one of {FS_NORMS}")
            self.fs_norm = fs_norm

    def params(self):
        return {"fs_norm": self.fs_norm, "use_abs": self.use_abs, **super().params()}

    def jacobian(self, C):
        raise NotImplementedError

    def observables(self, C, tau_s):
        n = len(C)
        A = self.jacobian(C)
        S = stationary_cov(A, self.sigma)
        if self.use_abs:
            S = np.abs(S)
        FS = lagged_cov(A, S, tau_s)[:n, :n]
        S0 = S[:n, :n]
        d = np.diag(FS) if self.fs_norm == "lagged" else np.diag(S0)
        return cov2corr(S0), FS / np.sqrt(np.outer(d, d))
