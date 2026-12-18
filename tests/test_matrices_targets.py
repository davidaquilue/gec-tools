import numpy as np
import pytest

import gectools as gt
from gectools.matrices import asym, edge_vectors, offdiag, sym, triu
from gectools.preprocessing import preprocess, symmetric_orthogonalize


def test_decomposition():
    M = np.random.default_rng(0).standard_normal((5, 5))
    assert np.allclose(sym(M) + asym(M), M)
    assert np.allclose(asym(M), -asym(M).T)
    assert triu(M).shape == (10,)
    assert offdiag(M).shape == (20,)
    e = edge_vectors(sym(M), M)
    assert set(e) == {"FC", "FS", "FS_S", "FS_A"}


def test_fs_orientation():
    """Region 0 drives region 1 one sample later: FS[1, 0] (row = later
    region) is the large entry and FS_A[1, 0] > 0."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal(5000)
    b = np.roll(a, 1) + 0.5 * rng.standard_normal(5000)
    x = gt.preprocessing.zscore(np.stack([a, b]))
    fs = gt.targets.fs(x, 1)
    assert fs[1, 0] > 0.8
    assert abs(fs[0, 1]) < 0.1
    assert asym(fs)[1, 0] > 0


def test_estimate_tau_ar1():
    """AR(1) with phi: acf(k) = phi^k drops to 1/e at k = 1 / -ln(phi)."""
    rng = np.random.default_rng(2)
    phi = 0.8
    x = np.zeros((3, 20000))
    for t in range(1, x.shape[1]):
        x[:, t] = phi * x[:, t - 1] + rng.standard_normal(3)
    expected = int(np.ceil(np.log(1 / np.e) / np.log(phi)))
    assert abs(gt.estimate_tau(x) - expected) <= 1


def test_more_regions_than_samples(recwarn):
    """Fine parcellations can have more regions than samples: no warning."""
    gt.targets.fc(np.random.default_rng(0).standard_normal((100, 10)))
    assert not recwarn.list


def test_targets_roundtrip(tmp_path, cohort):
    t = cohort[0]
    assert t.has_halves
    assert t.fc_epochs.shape == (2, 8, 8)
    assert np.isclose(t.tau_s, 1.0)
    path = t.save(tmp_path / "t.npz")
    back = gt.Targets.load(path)
    assert back.subject == "sub-0"
    assert back.tau == 2
    assert np.allclose(back.fs_even, t.fs_even)
    half = t.half("odd")
    assert not half.has_halves
    assert np.allclose(half.fc, t.fc_odd)


def test_cohort_shares_tau(signals):
    targets = gt.compute_cohort_targets(signals, tr=0.5, tau="auto")
    assert len({t.tau for t in targets}) == 1
    assert targets[0].tau == gt.estimate_tau(signals)


def test_average_targets(cohort):
    group = gt.average_targets(cohort)
    assert np.allclose(group.fc, np.mean([t.fc for t in cohort], axis=0))
    assert group.has_halves
    assert group.fc_epochs is None
    with pytest.raises(ValueError, match="different tau"):
        gt.average_targets(
            [cohort[0], gt.Targets(cohort[1].fc, cohort[1].fs, tau=3, tr=0.5)]
        )


def test_theta_of_ou():
    """For independent OU regions dx = -theta x dt + noise, acf(tau) =
    exp(-theta tau_s): estimate_theta recovers theta."""
    model = gt.NetworkMOU(theta=0.7, gamma=0.0)
    fc, fs = model.observables(np.zeros((4, 4)), 1.5)
    t = gt.Targets(fc, fs, tau=3, tr=0.5)
    assert np.isclose(gt.estimate_theta(t), 0.7)


def test_peak_frequencies():
    tr, t = 0.1, np.arange(6000) * 0.1
    rng = np.random.default_rng(3)
    f = np.array([0.5, 1.0, 2.0])
    x = np.sin(2 * np.pi * f[:, None] * t) + 0.1 * rng.standard_normal((3, t.size))
    assert np.allclose(gt.peak_frequencies(x, tr), f, atol=0.01)


def test_peak_frequencies_smoothing():
    """Broadband power around 0.1 Hz and a weaker pure tone at 0.4 Hz: the
    tone is the highest bin of the raw spectrum, the band the peak of the
    smoothed one."""
    tr, n = 0.5, 8000
    rng = np.random.default_rng(5)
    band = gt.preprocessing.bandpass(rng.standard_normal((1, n)), tr, (0.08, 0.12))
    band /= band.std()
    x = band + 0.7 * np.sin(2 * np.pi * 0.4 * np.arange(n) * tr)
    assert gt.peak_frequencies(x, tr, sigma=0) == pytest.approx(0.4, abs=0.002)
    assert 0.08 < gt.peak_frequencies(x, tr, sigma=0.01)[0] < 0.12
    grid = np.linspace(0, 1, 101)
    flat = gt.targets.smooth_spectra(grid, np.ones((2, 101)), 0.05)
    assert np.allclose(flat, 1)  # no loss of power at the edges


def test_peak_frequencies_average():
    """Two subjects, one region at 0.05 Hz (weak) and 0.10 Hz (strong):
    "freqs" averages the subjects' peaks, "psd" peaks the mean spectrum."""
    tr, t = 0.5, np.arange(4000) * 0.5
    rng = np.random.default_rng(6)
    subjects = [
        a * np.sin(2 * np.pi * f * t)[None] + 0.1 * rng.standard_normal((1, t.size))
        for a, f in ((1, 0.05), (2, 0.10))
    ]
    assert gt.peak_frequencies(subjects, tr)[0] == pytest.approx(0.075, abs=0.002)
    assert gt.peak_frequencies(subjects, tr, average="psd")[0] == pytest.approx(
        0.10, abs=0.002
    )
    with pytest.raises(ValueError, match="average"):
        gt.peak_frequencies(subjects, tr, average="median")


def test_preprocess_clips_before_filtering():
    """An artefact is clipped at 3 SD before band-passing (as neuronumba's
    BandPassFilter); clip=None keeps it."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 1000))
    x[0, 500] = 50
    kw = {"tr": 0.5, "band": (0.01, 0.2)}
    clipped, kept = preprocess(x, **kw), preprocess(x, clip=None, **kw)
    assert np.abs(clipped[0, 480:520]).max() < np.abs(kept[0, 480:520]).max()
    clip = gt.preprocessing.clip_artifacts(x)
    assert clip.max() == pytest.approx(3 * x.std())
    with pytest.raises(ValueError, match="NaN"):
        preprocess(np.full((2, 100), np.nan), 0.5)


def test_preprocess_shapes():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3, 5, 400))
    y = preprocess(x, 0.01, band=(1, 10), orthogonalize=True, envelope=True)
    assert y.shape == x.shape
    assert np.all(y >= 0)
    z = symmetric_orthogonalize(x[0])
    cov = np.cov(z)
    assert np.allclose(cov - np.diag(np.diag(cov)), 0, atol=1e-8)
