"""
For each jester rerun, plot the posterior on
  (i) the nuclear empirical parameters (NEPs) and nbreak, as a cornerplot with 68% and 95% contours
      (figures/eos/<run>_corner.pdf);
  (ii) the 95% credible band of the speed-of-sound profile, together with the distribution of nbreak, against the prior (figures/eos/<run>_cs2.pdf).

By default all samples get equal weight, to match the tables in the paper (see check_paper_tables.py). Strictly, the
samples of the SMC runs have to be weighted: blackjax reweights the particles after the last MCMC move, so that the saved
particles by themselves follow the tempered posterior of the second-to-last step. Use --weighted to apply these weights.

Usage:
    python plot_eos_posteriors.py [--weighted] [run ...]     (default: all runs)
"""

import os
import sys

import corner
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(HERE, "..", "referee", "jester_reruns")
FIGURE_DIR = os.path.join(HERE, "figures", "eos")

RUNS = {
    "radio": "Heavy PSRs",
    "GW170817": "GW170817",
    "GW190425": "GW190425",
    "GW231109": "GW231109",
    "GW231109_XAS": r"GW231109 (\texttt{XAS})",
    "GW231109_highspin": r"GW231109 ($a_i \leq 0.4$)",
    "GW231109_lquniv": "GW231109 (QUR)",
    "GW231109_uniform": "GW231109 (uniform)",
    "GW231109_gaussian": "GW231109 (Gaussian)",
    "GW231109_double_gaussian": "GW231109 (double Gaussian)",
    "GW170817_GW190425": "GW170817+GW190425",
    "GW170817_GW231109": "GW170817+GW231109",
    "GW190425_GW231109": "GW190425+GW231109",
    "GW170817_GW190425_GW231109": "GW170817+GW190425\n+GW231109",
    "3G/et": r"ET-$\Delta$",
    "3G/et_ns": r"ET-$\Delta$ (nested sampling)",
    "3G/et_ce": r"ET-$\Delta$+CE",
    "3G/et_ce_ns": r"ET-$\Delta$+CE (nested sampling)",
    "3G/et_2l": "ET-2L",
    "3G/et_2l_ce": "ET-2L+CE",
}

NSAT = 0.16  # fm^-3
FM3_TO_M3 = 1e45  # number densities are saved in m^-3
CS2_GRID = np.linspace(0.5, 6.0, 400)  # nsat

# Label and prior range (prior.prior, identical for all runs)
PARAMETERS = {
    "E_sym": (r"$E_{\rm sym}$ [MeV]", (28.0, 45.0)),
    "L_sym": (r"$L_{\rm sym}$ [MeV]", (10.0, 200.0)),
    "K_sym": (r"$K_{\rm sym}$ [MeV]", (-400.0, 200.0)),
    "K_sat": (r"$K_{\rm sat}$ [MeV]", (150.0, 300.0)),
    "nbreak": (r"$n_{\rm break}$ [$n_{\rm sat}$]", (1.0, 2.0)),
}

# All sampled NEPs, i.e., also the third and fourth order ones
FULL_PARAMETERS = {
    "E_sym": PARAMETERS["E_sym"],
    "L_sym": PARAMETERS["L_sym"],
    "K_sym": PARAMETERS["K_sym"],
    "Q_sym": (r"$Q_{\rm sym}$ [MeV]", (-1000.0, 1500.0)),
    "Z_sym": (r"$Z_{\rm sym}$ [MeV]", (-2000.0, 1500.0)),
    "K_sat": PARAMETERS["K_sat"],
    "Q_sat": (r"$Q_{\rm sat}$ [MeV]", (-500.0, 1100.0)),
    "Z_sat": (r"$Z_{\rm sat}$ [MeV]", (-2500.0, 1500.0)),
    "nbreak": PARAMETERS["nbreak"],
}

PRIOR_COLOR = "lightgray"
POSTERIOR_COLOR = "#0173b2"
LEVELS = [0.68, 0.95]
BINS = 20

plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}",
    "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "font.size": 16, "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
})


def load_run(run: str, use_weights: bool = False) -> dict[str, np.ndarray]:
    """NEPs, nbreak [nsat], cs2 interpolated on CS2_GRID, and normalized sample weights of a run."""
    with h5py.File(os.path.join(RUN_DIR, run, "outdir", "results.h5"), "r") as f:
        posterior = f["posterior"]
        data = {key: posterior["parameters"][key][()] for key in FULL_PARAMETERS}
        density = posterior["derived_eos/n"][()] / FM3_TO_M3 / NSAT
        cs2 = posterior["derived_eos/cs2"][()]
        # The nested sampling runs have no weights, as they were already resampled
        sampler = posterior["sampler_specific"]
        weights = sampler["weights"][()] if use_weights and "weights" in sampler else np.ones(len(cs2))
    data["nbreak"] = data["nbreak"] / NSAT
    data["cs2"] = np.array([np.interp(CS2_GRID, n, c) for n, c in zip(density, cs2)])
    data["weights"] = weights / weights.sum()
    return data


def weighted_quantile(values: np.ndarray, quantiles: list[float], weights: np.ndarray) -> np.ndarray:
    """Weighted quantiles along the first axis of a 2D array; shape (number of quantiles, number of columns)."""
    order = np.argsort(values, axis=0)
    ordered = np.take_along_axis(values, order, axis=0)
    cumulative = np.cumsum(weights[order], axis=0) / weights.sum()
    # First sample at which the cumulative weight reaches the quantile
    index = [np.minimum(np.sum(cumulative < q, axis=0), len(values) - 1) for q in quantiles]
    return np.take_along_axis(ordered, np.array(index), axis=0)


def plot_corner(posterior: dict, label: str, save_name: str) -> None:
    labels, ranges = zip(*PARAMETERS.values())
    fig = plt.figure(figsize=(12, 12))
    corner.corner(
        np.column_stack([posterior[key] for key in PARAMETERS]), weights=posterior["weights"], fig=fig, bins=BINS,
        range=ranges, labels=labels, color=POSTERIOR_COLOR, smooth=1.5, levels=LEVELS, plot_datapoints=False,
        plot_density=False, fill_contours=True, max_n_ticks=3, labelpad=0.02,
        contour_kwargs=dict(linewidths=1.2), hist_kwargs=dict(density=True, lw=2), label_kwargs=dict(fontsize=22),
    )
    for ax in fig.axes:
        ax.tick_params(labelsize=17)
    fig.text(0.95, 0.95, label, ha="right", va="top", fontsize=28, color=POSTERIOR_COLOR)
    fig.savefig(save_name, bbox_inches="tight")
    plt.close(fig)


def plot_cs2(prior: dict, posterior: dict, label: str, save_name: str) -> None:
    fig, (ax_top, ax) = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 4], hspace=0.05))
    bins = np.linspace(*PARAMETERS["nbreak"][1], 21)
    ax_top.hist(prior["nbreak"], bins=bins, weights=prior["weights"], density=True, color=PRIOR_COLOR)
    ax_top.hist(posterior["nbreak"], bins=bins, weights=posterior["weights"], density=True, histtype="step", lw=2,
                color=POSTERIOR_COLOR)
    ax_top.set_yticks([])
    ax_top.set_ylabel(r"$p(n_{\rm break})$", fontsize=15)

    low, high = weighted_quantile(prior["cs2"], [0.025, 0.975], prior["weights"])
    ax.fill_between(CS2_GRID, low, high, color=PRIOR_COLOR, lw=0)
    low, high = weighted_quantile(posterior["cs2"], [0.025, 0.975], posterior["weights"])
    ax.fill_between(CS2_GRID, low, high, color=POSTERIOR_COLOR, alpha=0.3, lw=0)
    for edge in (low, high):
        ax.plot(CS2_GRID, edge, color=POSTERIOR_COLOR, lw=1.5)

    nbreak = weighted_quantile(posterior["nbreak"][:, None], [0.5], posterior["weights"])[0, 0]
    for axis in (ax_top, ax):
        axis.axvline(nbreak, color="k", ls="--", lw=1.5)
    ax.text(nbreak - 0.08, 0.97, r"median $n_{\rm break}$", rotation=90, ha="right", va="top", fontsize=14)
    ax.set_xlim(CS2_GRID[0], CS2_GRID[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$n$ [$n_{\rm sat}$]")
    ax.set_ylabel(r"$c_s^2$ [$c^2$]")
    ax_top.legend(handles=[Patch(color=PRIOR_COLOR, label="Prior"),
                           Line2D([], [], color=POSTERIOR_COLOR, lw=2, label=label)],
                  loc="center right", frameon=False, fontsize=13)
    fig.savefig(save_name, bbox_inches="tight")
    plt.close(fig)


def main(runs: list[str], use_weights: bool = False) -> None:
    unknown = set(runs) - set(RUNS)
    if unknown:
        sys.exit(f"Unknown runs {sorted(unknown)}, choose from {list(RUNS)}")
    figure_dir = FIGURE_DIR + "_weighted" if use_weights else FIGURE_DIR
    os.makedirs(figure_dir, exist_ok=True)
    prior = load_run("prior", use_weights)
    for run in runs:
        posterior = load_run(run, use_weights)
        name = os.path.join(figure_dir, run.replace("/", "_"))
        plot_corner(posterior, RUNS[run], f"{name}_corner.pdf")
        plot_cs2(prior, posterior, RUNS[run], f"{name}_cs2.pdf")
        summary = [f"{key} = {q50:.4g} [{q05:.4g}, {q95:.4g}]" for key in PARAMETERS
                   for q05, q50, q95 in weighted_quantile(posterior[key][:, None], [0.05, 0.5, 0.95],
                                                          posterior["weights"]).T]
        print(f"{run}: " + ", ".join(summary))


if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if arg != "--weighted"]
    main(args or list(RUNS), use_weights="--weighted" in sys.argv)
