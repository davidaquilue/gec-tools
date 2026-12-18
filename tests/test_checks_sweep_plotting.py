import matplotlib.pyplot as plt
import numpy as np
import pytest

import gectools as gt
from gectools import checks


def test_split_half_perfect():
    X = np.random.default_rng(0).standard_normal((6, 40))
    rel = checks.split_half_reliability(X, X)
    assert rel["accuracy"] == 1
    assert np.isclose(rel["i_self"], 1)


def test_snr_split_half():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(10000)
    odd = signal + rng.standard_normal(10000)
    even = signal + rng.standard_normal(10000)
    # noise of the mean of the halves: var 1/2, signal power 1 -> snr 2
    assert checks.snr_split_half(odd, even)["snr"] == pytest.approx(2, 0.1)


def test_split_group_corr():
    """A pattern shared by every subject under independent noise: the group
    mean is more reliable than half of it, and Spearman-Brown says so. Pure
    noise has no reliable group mean."""
    rng = np.random.default_rng(4)
    pattern = rng.standard_normal(200)
    shared = pattern + 2 * rng.standard_normal((21, 200))  # odd: halves 10, 11
    res = checks.split_group_corr(shared, n_perm=200)
    assert res["r"].shape == (200,)
    assert res["r_half"] == pytest.approx(res["r"].mean())
    assert res["r_full"] == pytest.approx(2 * res["r_half"] / (1 + res["r_half"]))
    assert 0.5 < res["r_half"] < res["r_full"] < 1
    # Expected for a mean of m subjects with SNR 1/4: r = (m/4) / (1 + m/4)
    assert res["r_half"] == pytest.approx(2.6 / 3.6, abs=0.05)
    noise = checks.split_group_corr(rng.standard_normal((20, 200)), n_perm=200)
    assert abs(noise["r_half"]) < 0.1
    # Same seed, same splits
    again = checks.split_group_corr(shared, n_perm=200)
    assert np.array_equal(again["r"], res["r"])
    with pytest.raises(ValueError, match=">= 2 subjects"):
        checks.split_group_corr(shared[:1])


def test_target_reliability(cohort):
    table = checks.target_reliability(cohort, n_perm=50)
    assert list(table.index) == ["FC", "FS", "FS_S", "FS_A"]
    # Same model for every subject: FC is shared and reliable
    assert table.loc["FC", "within_r"] > 0.8
    assert table.loc["FC", "group_r_full"] > table.loc["FC", "group_r"] > 0.8
    raw = checks.target_reliability(
        cohort, metrics=["group_r"], n_perm=30, summarize=False
    )
    assert raw["FS_A"]["group_r"].shape == (30,)
    assert np.isnan(table.loc["FC", "signflip_z"])
    epochs = checks.target_reliability(cohort, metrics=checks.EPOCH_METRICS, n_perm=50)
    assert np.isfinite(epochs.loc["FS_A", "snr_epochs"])


def test_tau_scan(signals):
    table = checks.tau_scan(
        signals, [1, 2, 3], tr=0.5, metrics=("within_r", "snr"), n_perm=10
    )
    assert set(table["tau"]) == {1, 2, 3}
    assert set(table["target"]) == {"FS", "FS_S", "FS_A"}


def test_fit_quality_and_convergence(cohort, truth):
    fits = gt.fit_subjects(
        cohort, truth["model"], sc=truth["sc"], eps_fc=1e-2, eps_fs=1e-1, max_iter=2000
    )
    table = checks.fit_quality(cohort, fits)
    assert len(table) == len(cohort)
    assert (table["r_fc"] > 0.8).all()
    neg = checks.fit_quality(cohort, fits, edges=lambda t: t.fc < 0, min_edges=10**6)
    assert neg["r_fc"].isna().all()
    diag = checks.convergence_diagnostics(fits[0])
    assert set(diag) == {"stop_iter", "rule", "fc", "fs", "fs_s", "fs_a"}
    if fits[0].stop == "tol":
        assert diag["rule"] < 1


def test_gec_reliability(cohort, truth):
    out = checks.split_half_gec(cohort, truth["model"], sc=truth["sc"], max_iter=300)
    rel = out["reliability"]
    assert {"between_r", "r_to_sc", "i_diff", "accuracy"} <= set(rel)
    assert len(out["fits_odd"]) == len(cohort)


def test_sweep(cohort, truth):
    res = gt.run_sweep(
        cohort,
        lambda gamma: gt.NetworkMOU(gamma=gamma),
        grid={"gamma": [0.7, 0.8], "eps_fc": [1e-3, 1e-2], "eps_fs": [1e-2, 1e-1]},
        sc=truth["sc"],
        settings=gt.FitSettings(max_iter=300),
        n_jobs=2,
    )
    assert len(res.table) == 8 * len(cohort)
    summary = res.summary()
    assert len(summary) == 8
    assert (summary["n_fitted"] == len(cohort)).all()
    best = res.best("r_fs_a")
    assert set(best) == {"gamma", "eps_fc", "eps_fs"}
    grid = res.pivot("r_fs_a", gamma=0.8)
    assert grid.shape == (2, 2)
    with pytest.raises(ValueError, match="fix the other"):
        res.pivot("r_fs_a")
    with pytest.raises(TypeError, match="factory"):
        gt.run_sweep(cohort, truth["model"], {"gamma": [0.5]})
    # Per-subject lists must have one entry per subject
    with pytest.raises(ValueError, match="1 models for 5 subjects"):
        gt.run_sweep(cohort, [truth["model"]], {"eps_fc": [1e-2]})
    with pytest.raises(ValueError, match="1 SC matrices for 5 subjects"):
        gt.run_sweep(cohort, truth["model"], {"eps_fc": [1e-2]}, sc=[truth["sc"]])


def test_run_cell_matches_sweep(cohort, truth):
    cells = gt.make_grid(eps_fc=[1e-2], eps_fs=[1e-1])
    a = gt.run_cell(
        cohort,
        truth["model"],
        cells[0],
        sc=truth["sc"],
        settings=gt.FitSettings(max_iter=200),
    )
    res = gt.SweepResult(cells, [a])
    assert res.table["fitted"].all()


def test_plots(tmp_path, cohort, truth, signals):
    plotting = gt.plotting
    fits = gt.fit_subjects(cohort, truth["model"], sc=truth["sc"], max_iter=300)
    res = gt.run_sweep(
        cohort,
        truth["model"],
        {"eps_fc": [1e-3, 1e-2], "eps_fs": [1e-2, 1e-1]},
        sc=truth["sc"],
        settings=gt.FitSettings(max_iter=100),
    )
    grid, psd = gt.power_spectra(signals[0], 0.5)
    figs = [
        plotting.plot_targets(cohort[0]),
        plotting.plot_fit(cohort[0], fits[0]),
        plotting.plot_history(fits),
        plotting.plot_sweep(res, "r_fs_a"),
        plotting.plot_sweep(res, "mse_fc"),
        plotting.plot_split_half(
            checks.split_half_reliability(
                gt.stack_targets(cohort, "fc_odd").reshape(5, -1),
                gt.stack_targets(cohort, "fc_even").reshape(5, -1),
            )
        ),
        plotting.plot_target_reliability(checks.target_reliability(cohort, n_perm=10)),
        plotting.plot_split_group(
            {
                k: v["group_r"]
                for k, v in checks.target_reliability(
                    cohort, metrics=["group_r"], n_perm=20, summarize=False
                ).items()
            }
        ),
        plotting.plot_split_group(
            checks.split_group_corr(gt.stack_targets(cohort, "fc").reshape(5, -1))
        ),
        plotting.plot_acf(gt.acf(signals[0]), tr=0.5, tau=2, max_lag=40),
        plotting.plot_spectra(grid, psd, gt.peak_frequencies(signals[0], 0.5)),
    ]
    for i, fig in enumerate(figs):
        plotting.save(fig, tmp_path / f"{i}.png")
    assert len(list(tmp_path.glob("*.png"))) == len(figs)
    assert plt.rcParams["axes.spines.top"]  # global style untouched


def test_sweep_from_saved_fits(tmp_path, cohort, truth):
    """The cluster path: fits saved per cell and reloaded, with one failed
    fit (no file), keep their subject labels."""
    cells = gt.make_grid(eps_fc=[1e-2, 1e-3], eps_fs=[1e-1])
    for i, cell in enumerate(cells):
        fits = gt.run_cell(
            cohort,
            truth["model"],
            cell,
            sc=truth["sc"],
            settings=gt.FitSettings(max_iter=100),
        )
        if i == 0:
            fits[1] = None
        gt.save_fits(fits, tmp_path / f"cell-{i}")
    res = gt.SweepResult(
        cells, [gt.load_fits(tmp_path / f"cell-{i}") for i in range(len(cells))]
    )
    assert sorted(res.subjects) == [t.subject for t in cohort]
    assert list(res.summary()["n_fitted"]) == [4, 5]
    first = res.table[res.table["cell"] == 0]
    assert "sub-1" not in set(first["subject"])
