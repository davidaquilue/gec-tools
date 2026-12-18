import matplotlib
import numpy as np
import pytest

import gectools as gt
from gectools.models import simulate_linear

matplotlib.use("Agg")

N = 8
TR = 0.5


@pytest.fixture(scope="session")
def truth():
    """A sparse asymmetric network model, its coupling and SC support."""
    rng = np.random.default_rng(0)
    W = np.abs(rng.standard_normal((N, N))) * (rng.random((N, N)) < 0.5)
    np.fill_diagonal(W, 0)
    model = gt.NetworkMOU(theta=1.0, gamma=0.8)
    C = model.normalize(W)
    sc = ((W + W.T) > 0).astype(float)
    return {"model": model, "C": C, "sc": sc, "A": model.jacobian(C)}


@pytest.fixture(scope="session")
def analytic_targets(truth):
    """Exact targets of the true model at tau = 2 samples."""
    fc, fs = truth["model"].observables(truth["C"], 2 * TR)
    return gt.Targets(fc=fc, fs=fs, tau=2, tr=TR, subject="truth")


@pytest.fixture(scope="session")
def signals(truth):
    """Five subjects, two epochs each, simulated from the true model."""
    return [
        np.stack(
            [simulate_linear(truth["A"], 0.05, TR, 1500, rng=[s, e]) for e in range(2)]
        )
        for s in range(5)
    ]


@pytest.fixture(scope="session")
def cohort(signals):
    return gt.compute_cohort_targets(
        signals, tr=TR, tau=2, subjects=[f"sub-{i}" for i in range(5)], keep_epochs=True
    )
