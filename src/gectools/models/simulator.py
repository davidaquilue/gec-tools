"""
Models from your own code, so that the fitter works with any model.

CallableModel    wraps a function f(C, tau_s) -> (FC, FS) that already gives
                 the simulated targets (e.g. another analytic model).
SimulatorModel   wraps a simulator simulate(C, rng) -> signals (e.g. a
                 nonlinear Hopf model integrated in time). FC and FS are
                 computed from the simulated signals with the same
                 estimators as the empirical targets (targets.fc /
                 targets.fs), after the same preprocessing if given, so data
                 and model are compared like for like. Simulated targets are
                 noisy: average several runs (n_runs) and expect a noisier
                 convergence than with an analytic model.

simulate_linear: exact sampling of a linear model dx/dt = A x + sigma xi at
interval tr, for tests and examples.
"""

import numpy as np
from scipy.linalg import expm

from .base import Model, stationary_cov


class CallableModel(Model):
    """Model from a function ``observables(C, tau_s) -> (FC, FS)``;
    ``prepare``, ``normalize`` and ``friction`` optional callables."""

    def __init__(
        self, observables, prepare=None, normalize=None, friction=None, name=None
    ):
        self._observables = observables
        self._prepare, self._normalize = prepare, normalize
        self._friction = friction
        self.name = name or getattr(observables, "__name__", "callable")

    def prepare(self, C0):
        return self._prepare(C0) if self._prepare else super().prepare(C0)

    def normalize(self, C):
        return self._normalize(C) if self._normalize else C

    def friction(self, C):
        return self._friction(C) if self._friction else C

    def observables(self, C, tau_s):
        return self._observables(C, tau_s)


class SimulatorModel(CallableModel):
    """Model from a simulator ``simulate(C, rng) -> signals``, signals
    (n_regions, n_times) or (n_epochs, n_regions, n_times) sampled every
    ``tr`` seconds (the tr of the empirical targets).

    preprocess: dict of preprocessing.preprocess options (e.g. the band of
    the data) or a callable signals -> signals; None: z-score only.
    n_runs: simulations averaged per evaluation. seed: of the generator
    passed to ``simulate`` (each evaluation draws new noise)."""

    def __init__(
        self,
        simulate,
        tr,
        n_runs=1,
        preprocess=None,
        seed=None,
        prepare=None,
        normalize=None,
        friction=None,
        name=None,
    ):
        super().__init__(
            None,
            prepare,
            normalize,
            friction,
            name or getattr(simulate, "__name__", "simulator"),
        )
        self._simulate = simulate
        self.tr = float(tr)
        self.n_runs = int(n_runs)
        self._preprocess = preprocess
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def lag(self, tau_s):
        """tau in samples of the simulated signals."""
        tau = tau_s / self.tr
        if not np.isclose(tau, round(tau)) or round(tau) < 1:
            raise ValueError(
                f"tau_s = {tau_s} s is not a whole number of "
                f"samples at tr = {self.tr} s"
            )
        return int(round(tau))  # noqa: RUF046 (numpy < 2 returns float64)

    def signals(self, C):
        """One preprocessed simulation."""
        from ..preprocessing import preprocess, zscore

        x = np.asarray(self._simulate(C, self._rng), dtype=float)
        if self._preprocess is None:
            return zscore(x)
        if callable(self._preprocess):
            return self._preprocess(x)
        return preprocess(x, self.tr, **self._preprocess)

    def observables(self, C, tau_s):
        from ..targets import fc, fs

        tau = self.lag(tau_s)
        runs = [self.signals(C) for _ in range(self.n_runs)]
        return (
            np.mean([fc(x) for x in runs], axis=0),
            np.mean([fs(x, tau) for x in runs], axis=0),
        )


def simulate_linear(A, sigma, tr, n_times, n_observed=None, rng=None):
    """Signals (n_observed, n_times) of dx/dt = A x + sigma xi sampled every
    tr seconds, exactly (no integration error), from the stationary
    distribution. A must be stable."""
    rng = np.random.default_rng(rng)
    n = len(A)
    n_observed = n if n_observed is None else n_observed
    S = stationary_cov(A, sigma)
    F = expm(A * tr)
    Q = S - F @ S @ F.T
    L_S = np.linalg.cholesky(S)
    L_Q = np.linalg.cholesky((Q + Q.T) / 2 + 1e-12 * np.eye(n))
    x = np.empty((n_times, n))
    x[0] = L_S @ rng.standard_normal(n)
    noise = rng.standard_normal((n_times, n)) @ L_Q.T
    for t in range(1, n_times):
        x[t] = F @ x[t - 1] + noise[t]
    return x[:, :n_observed].T
