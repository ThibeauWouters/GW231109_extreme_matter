"""Check the loading and weighting in plot_eos_posteriors.py against independent expectations."""

import os

import h5py
import numpy as np

from check_paper_tables import load, median_and_hdi, parse_table, TABLE_RUNS
from plot_eos_posteriors import CS2_GRID, RUN_DIR, RUNS, load_run, weighted_quantile


def test_weighted_quantile_known_values():
    values = np.array([[3.0, 30.0], [1.0, 10.0], [2.0, 20.0]])
    # Uniform weights: the median is the middle value
    assert np.allclose(weighted_quantile(values, [0.5], np.ones(3)), [[2.0, 20.0]])
    # Nearly all weight on one sample
    assert np.allclose(weighted_quantile(values, [0.05, 0.5, 0.95], np.array([1e-12, 1.0, 1e-12])),
                       [[1.0, 10.0]] * 3, atol=1e-6)


def test_weighted_quantile_recovers_reweighted_gaussian():
    # N(0, 1) reweighted by exp(x) is N(1, 1)
    x = np.random.default_rng(0).normal(size=400_000)
    got = weighted_quantile(x[:, None], [0.025, 0.5, 0.975], np.exp(x))[:, 0]
    assert np.allclose(got, [1 - 1.96, 1.0, 1 + 1.96], atol=0.03)


def test_all_runs_load_within_prior_and_normalized():
    for run in ["prior", *RUNS]:
        data = load_run(run)
        assert np.isclose(data["weights"].sum(), 1.0) and len(data["weights"]) == len(data["cs2"]) == 5000, run
        assert data["cs2"].shape[1] == len(CS2_GRID)
        assert np.all((data["cs2"] > 0) & (data["cs2"] <= 1)), run
        for key, (low, high) in {"E_sym": (28, 45), "L_sym": (10, 200), "K_sat": (150, 300), "K_sym": (-400, 200),
                                 "nbreak": (1, 2)}.items():
            assert data[key].min() >= low - 1e-9 and data[key].max() <= high + 1e-9, (run, key)


def test_cs2_matches_file_and_density_units():
    run = "GW231109_gaussian"
    data = load_run(run, use_weights=True)
    with h5py.File(os.path.join(RUN_DIR, run, "outdir", "results.h5")) as f:
        n, cs2 = f["posterior/derived_eos/n"][()], f["posterior/derived_eos/cs2"][()]
        nbreak, log_prob = f["posterior/parameters/nbreak"][()], f["posterior/log_prob"][()]
    # The metamodel part of the grid (200 points) ends at nbreak: this fixes the unit conversion (1 fm^-3 = 1e45 m^-3)
    assert np.allclose(n[:, 199] / 1e45, nbreak)
    assert np.allclose(data["nbreak"], nbreak / 0.16)
    for i in (0, 2500, 4999):
        assert np.allclose(data["cs2"][i], np.interp(CS2_GRID * 0.16e45, n[i], cs2[i]))
    # The weights carry the last tempering increment, so they must increase with the posterior density
    assert np.corrcoef(np.log(data["weights"]), log_prob)[0, 1] > 0.999


def test_default_is_unweighted_and_matches_paper_table():
    assert np.ptp(load_run("GW170817")["weights"]) == 0
    printed = parse_table("eos_parameters_table.tex")
    assert len(printed) == 15
    for label, values in printed.items():
        data, weights, _ = load(TABLE_RUNS[label])
        for key, paper, tolerance in zip(["MTOV", "R14", "p3"], values, [0.0051, 0.0051, 0.51]):
            assert abs(median_and_hdi(data[key], np.ones(len(weights)))[0] - paper[0]) < tolerance, (label, key)
