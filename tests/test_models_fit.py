import copy
import warnings

import numpy as np
import pytest

import gectools as gt
from gectools.matrices import corr
from gectools.models import stationary_cov


def test_lyapunov(truth):
    A = truth["A"]
    S = stationary_cov(A, 0.05)
    assert np.allclose(A @ S + S @ A.T, -(0.05**2) * np.eye(len(A)))


@pytest.mark.parametrize(
    "model",
    [
        gt.Langevin(),
        gt.NetworkMOU(theta=1.0),
        gt.LinearHopf(freqs=np.full(8, 0.05)),
    ],
)
def test_observables(model, truth):
    C = model.prepare(truth["sc"])
    fc, fs = model.observables(C, 1.0)
    assert fc.shape == fs.shape == (8, 8)
    assert np.allclose(np.diag(fc), 1)
    # FS by the zero-lag variances, as the empirical FS: FS_ii is the
    # autocorrelation at tau, below 1
    assert model.fs_norm == "zerolag"
    assert (np.diag(fs) < 1).all()
    lagged = copy.copy(model)
    lagged.fs_norm = "lagged"
    assert np.allclose(np.diag(lagged.observables(C, 1.0)[1]), 1)


def test_get_model():
    m = gt.get_model("langevin", max_c=0.3, sigma=0.01)
    assert isinstance(m, gt.Langevin)
    assert m.max_c == 0.3
    assert isinstance(gt.get_model("network_mou"), gt.NetworkMOU)
    with pytest.raises(KeyError):
        gt.get_model("nope")


def test_settings_presets():
    s = gt.FitSettings.fs_a_focused(eps_fc=1e-3)
    assert s.step_norm == "rms"
    assert s.convergence == "fc_fs_a"
    assert s.replace(tol=1e-6).tol == 1e-6
    with pytest.raises(ValueError, match="convergence 'bad'"):
        gt.FitSettings(convergence="bad")


@pytest.mark.parametrize(
    ("settings", "min_r"),
    [
        (gt.FitSettings.original(eps_fc=1e-2, eps_fs=1e-1), 0.95),
        (gt.FitSettings.fs_a_focused(eps_fc=1e-2, eps_fs=1e-1), 0.99),
    ],
)
def test_ground_truth_recovery(truth, analytic_targets, settings, min_r):
    """Fitting the exact targets of a known model from its SC support
    recovers its coupling."""
    fit = gt.fit_subject(
        analytic_targets, truth["model"], sc=truth["sc"], settings=settings
    )
    assert fit.metrics["r_fc"] > 0.99
    assert fit.metrics["r_fs_a"] > 0.99
    assert corr(fit.C[fit.mask], truth["C"][fit.mask]) > min_r
    assert fit.stop in ("tol", "error_increase")
    assert fit.history["iter"][0] == 1


def test_fit_result_roundtrip(tmp_path, truth, analytic_targets):
    fit = gt.fit_subject(analytic_targets, truth["model"], sc=truth["sc"], max_iter=200)
    back = gt.FitResult.load(fit.save(tmp_path / "f.npz"))
    assert np.allclose(back.gec, fit.gec)
    assert back.metrics == pytest.approx(fit.metrics)
    assert back.settings == fit.settings
    assert back.model == "NetworkMOU"
    assert back.subject == "truth"
    assert np.allclose(back.history["r_fs_a"], fit.history["r_fs_a"])


def test_random_init_averaging(analytic_targets):
    fit = gt.fit_subject(
        analytic_targets, gt.NetworkMOU(), sc=None, n_init=3, max_iter=100
    )
    assert fit.n_init == 3
    assert fit.n_success == 3
    assert fit.mask.sum() == 8 * 7


def test_fit_subjects_parallel_and_factory(cohort, truth):
    calls = []

    def factory(t):
        calls.append(t.subject)
        return gt.NetworkMOU(theta=gt.estimate_theta(t))

    serial = gt.fit_subjects(cohort, factory, sc=truth["sc"], max_iter=300)
    parallel = gt.fit_subjects(cohort, factory, sc=truth["sc"], max_iter=300, n_jobs=2)
    assert len(calls) == len(cohort)  # the parallel calls are in workers
    for a, b in zip(serial, parallel):
        assert np.allclose(a.C, b.C)
    assert [f.subject for f in serial] == [t.subject for t in cohort]


def test_failed_fit_returns_none(analytic_targets):
    bad = gt.CallableModel(lambda C, tau: (C * np.nan, C * np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert gt.fit_subject(analytic_targets, bad, max_iter=10) is None


def test_fit_group(cohort, truth):
    fit = gt.fit_group(cohort, truth["model"], sc=truth["sc"], max_iter=300)
    assert fit.subject == "group"


def test_callable_model_matches(truth, analytic_targets):
    m = truth["model"]
    wrapped = gt.CallableModel(
        m.observables, normalize=m.normalize, friction=m.friction
    )
    a = gt.fit_subject(analytic_targets, m, sc=truth["sc"], max_iter=300)
    b = gt.fit_subject(analytic_targets, wrapped, sc=truth["sc"], max_iter=300)
    assert np.allclose(a.C, b.C)
    assert np.allclose(a.gec, b.gec)


def test_simulator_model(truth):
    """Simulated targets approach the analytic ones."""
    m = truth["model"]

    def simulate(C, rng):
        return gt.models.simulate_linear(m.jacobian(C), m.sigma, 0.5, 20000, rng=rng)

    sim = gt.SimulatorModel(simulate, tr=0.5, seed=0, normalize=m.normalize)
    fc_a, fs_a = m.observables(truth["C"], 1.0)
    fc_s, fs_s = sim.observables(truth["C"], 1.0)
    assert np.abs(fc_s - fc_a).max() < 0.1
    assert np.abs(fs_s - fs_a).max() < 0.1
    with pytest.raises(ValueError, match="not a whole number of samples"):
        sim.lag(0.7)
