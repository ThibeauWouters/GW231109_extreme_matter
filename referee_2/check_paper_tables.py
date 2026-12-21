"""
Recompute the EOS tables of the paper (../../overleaf/{eos_parameters_table,3G_lambdas}.tex) from the results.h5 files,
with and without the SMC weights, and compare both to the printed values. Intervals are 90% highest-density intervals,
as in referee/jester_reruns/collect_table.py.
"""

import os
import re

import h5py
import numpy as np

from plot_eos_posteriors import HERE, NSAT, FM3_TO_M3, RUN_DIR

OVERLEAF = os.path.join(HERE, "..", "..", "overleaf")
TABLE_RUNS = {  # label in the table: run
    "Prior": "prior", "Heavy PSRs": "radio", "GW231109 (default)": "GW231109",
    "GW231109 (Gaussian)": "GW231109_gaussian", "GW231109 (double Gaussian)": "GW231109_double_gaussian",
    "GW231109 (uniform)": "GW231109_uniform", "GW231109 (QUR)": "GW231109_lquniv",
    r"GW231109 ($a_i \leq 0.4$)": "GW231109_highspin", r"GW231109 (\texttt{XAS})": "GW231109_XAS",
    "GW170817": "GW170817", "GW190425": "GW190425", "GW170817+GW190425": "GW170817_GW190425",
    "GW170817+GW231109": "GW170817_GW231109", "GW190425+GW231109": "GW190425_GW231109",
    "GW170817+GW190425+GW231109": "GW170817_GW190425_GW231109",
}


def median_and_hdi(x: np.ndarray, w: np.ndarray, prob: float = 0.90) -> np.ndarray:
    """Weighted median, upper and lower errors from the shortest interval with probability prob."""
    order = np.argsort(x)
    x, w = x[order], w[order] / w.sum()
    cumulative = np.cumsum(w)
    start = np.concatenate([[0], cumulative[:-1]])
    stop = np.searchsorted(cumulative, start + prob - 1e-12)
    valid = stop < len(x)
    i = np.argmin(x[stop[valid]] - x[valid])
    median = x[np.searchsorted(cumulative, 0.5)]
    return np.array([median, x[stop[i]] - median, median - x[i]])


def load(run: str) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    from jesterTOV.utils import MeV_fm_inv3_to_geometric
    with h5py.File(os.path.join(RUN_DIR, run, "outdir", "results.h5"), "r") as f:
        eos, sampler = f["posterior/derived_eos"], f["posterior/sampler_specific"]
        m, r, lam = (eos[k][()] for k in ("masses_EOS", "radii_EOS", "Lambdas_EOS"))
        n, p = eos["n"][()] / FM3_TO_M3 / NSAT, eos["p"][()] / MeV_fm_inv3_to_geometric
        w = sampler["weights"][()] if "weights" in sampler else np.ones(len(m))
        # Weights are L^(1 - lambda_previous) if they are those of the last tempering step
        slope = np.nan
        if np.ptp(w) > 1e-10:
            tempering = f["histories/tempering_param_history"][()]
            slope = np.polyfit(f["posterior/log_prob"][()], np.log(w), 1)[0] / (1 - tempering[-2])
    interp = lambda x, a, b: np.array([np.interp(x, ai, bi) for ai, bi in zip(a, b)])
    return {"MTOV": m.max(axis=1), "R14": interp(1.4, m, r), "p3": interp(3.0, n, p),
            "L14": interp(1.4, m, lam)}, w, slope


def parse_table(name: str) -> dict[str, list[np.ndarray]]:
    rows = {}
    with open(os.path.join(OVERLEAF, name)) as f:
        for line in f:
            cells = re.findall(r"(-?[\d.]+)\s*\^\{\+([\d.]+)\}_\{-([\d.]+)\}", line)
            if cells:
                rows[line.split(" & ")[0].strip().replace("$+$", "+")] = [np.array(c, dtype=float) for c in cells]
    return rows


def main():
    fmt = lambda v: f"{v[0]:8.2f} +{v[1]:.2f} -{v[2]:.2f}"
    tables = [("eos_parameters_table.tex", TABLE_RUNS, ["MTOV", "R14", "p3"]),
              ("3G_lambdas.tex", None, ["L14"])]
    for name, runs, keys in tables:
        printed = parse_table(name)
        print(f"\n{name}: rows {list(printed)}")
        if runs is None:
            runs = dict(zip(printed, ["3G/et", "3G/et_2l", "3G/et_ce", "3G/et_2l_ce"]))
        for label, values in printed.items():
            data, w, slope = load(runs[label])
            print(f"{label} [{runs[label]}]  slope/(1-lambda_prev) = {slope:.4f}")
            for key, paper in zip(keys, values):
                plain, weighted = median_and_hdi(data[key], np.ones(len(w))), median_and_hdi(data[key], w)
                print(f"   {key:5s} paper {fmt(paper)} | unweighted {fmt(plain)} | weighted {fmt(weighted)}")


if __name__ == "__main__":
    main()
