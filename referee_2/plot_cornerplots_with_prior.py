"""
Remake the cornerplots of Fig. 2 with the prior in the background (referee comment).

Left panel: Lambda_i uniform in [0, 5000]. Right panel: Lambda_i from the EOS sampled on-the-fly. For the latter, the
EOS set and its weights are read from data/eos_sampling (not on git), copied from Jarvis:
/work/puecher/S231109/eos_sampling/{MRL_sorted,eos_pos_setA_sorted.txt}

Priors are those of the online.prior files of the runs. As for the posterior, prior samples for which a component
exceeds the TOV mass (Lambda_i = 0) are discarded.
"""

import os
import sys

import numpy as np
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter
from bilby.core.prior import Interped
from bilby.gw.conversion import (chirp_mass_and_mass_ratio_to_component_masses, lambda_1_lambda_2_to_lambda_tilde,
                                 luminosity_distance_to_redshift)
from bilby.gw.prior import UniformInComponentsChirpMass, UniformInComponentsMassRatio, UniformSourceFrame

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "money_plots"))
from final_GW_PE_figures import BLUE, DEFAULT_RANGES, ORANGE, RED, create_comparison_cornerplot  # noqa: E402

EOS_DIR = os.path.join(HERE, "data", "eos_sampling")
EOS_CACHE = os.path.join(EOS_DIR, "eos_setA_mass_lambda.npz")
POSTERIOR_DIR = os.path.join(HERE, "..", "posteriors", "data")
FIGURE_DIR = os.path.join(HERE, "figures")

CHIRP_MASS_PRIOR = (1.29, 1.32)
LEVELS = [0.68, 0.95]
FILL_DARK, FILL_LIGHT = "#bdbdbd", "#e3e3e3"
LINE_COLOR = "dimgray"
N_PRIOR = 2_000_000
# Bin edges for the prior, spanning (nearly) its full support so that credible levels are not set by the plot window.
# The chirp mass is independent of the other parameters, so for it we only sample just around the plot window.
PRIOR_EXTENT = {"chirp_mass": (1.3050, 1.3085), "mass_ratio": (0.125, 1.0), "chi_eff": (-0.4, 0.4)}


def load_eos_set() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Masses and Lambdas of each EOS, and the EOS weights. Packs the .dat files into one .npz at first use."""
    if not os.path.exists(EOS_CACHE):
        weights = np.loadtxt(os.path.join(EOS_DIR, "eos_pos_setA_sorted.txt"))
        curves = [np.loadtxt(os.path.join(EOS_DIR, "MRL_sorted", f"{i + 1}.dat"), usecols=[1, 2]).T
                  for i in range(len(weights))]
        np.savez_compressed(EOS_CACHE, mass=np.concatenate([c[0] for c in curves]),
                            Lambda=np.concatenate([c[1] for c in curves]),
                            offsets=np.cumsum([0] + [c.shape[1] for c in curves]), weights=weights)
    data = np.load(EOS_CACHE)
    splits = data["offsets"][1:-1]
    return np.split(data["mass"], splits), np.split(data["Lambda"], splits), data["weights"]


def lambdas_from_eos(eos_index: np.ndarray, m1: np.ndarray, m2: np.ndarray, masses: list[np.ndarray],
                     Lambdas: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the Lambdas on the EOS of each sample, zero outside the mass range (as in marginalize_posterior.py)."""
    lambda_1, lambda_2 = np.zeros_like(m1), np.zeros_like(m2)
    order = np.argsort(eos_index, kind="stable")
    unique, start = np.unique(eos_index[order], return_index=True)
    for i, idx in zip(unique, np.split(order, start[1:])):
        lambda_1[idx] = np.interp(m1[idx], masses[i], Lambdas[i], left=0, right=0)
        lambda_2[idx] = np.interp(m2[idx], masses[i], Lambdas[i], left=0, right=0)
    return lambda_1, lambda_2


def fast_redshift(distance: np.ndarray) -> np.ndarray:
    """Redshift interpolated on a grid of distances, since the exact inversion takes ~1 ms per sample."""
    grid = np.linspace(1.0, 1000.0, 500)
    return np.interp(distance, grid, luminosity_distance_to_redshift(grid))


def sample_prior(a_max: float, eos: bool, n: int = N_PRIOR, seed: int = 1,
                 chirp_mass_range: tuple[float, float] = CHIRP_MASS_PRIOR) -> dict[str, np.ndarray]:
    """Sample the prior of the default-mass runs. chirp_mass_range restricts the chirp mass prior."""
    rng = np.random.default_rng(seed)
    chirp_mass = UniformInComponentsChirpMass(*chirp_mass_range).rescale(rng.uniform(size=n))
    q = UniformInComponentsMassRatio(0.125, 1.0).rescale(rng.uniform(size=n))
    a_1, a_2 = rng.uniform(0, a_max, size=(2, n))
    cos_1, cos_2 = rng.uniform(-1, 1, size=(2, n))
    distance = UniformSourceFrame(1.0, 1000.0, name="luminosity_distance").rescale(rng.uniform(size=n))

    m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(chirp_mass, q)
    redshift = fast_redshift(distance)
    m1, m2 = m1 / (1 + redshift), m2 / (1 + redshift)

    if eos:
        masses, Lambdas, weights = load_eos_set()
        n_eos = len(weights)
        # Same construction as in the bilby likelihood used for the runs
        prior = Interped(np.arange(n_eos + 1), np.append(weights, weights[-1]), minimum=0, maximum=n_eos)
        index = np.minimum(prior.rescale(rng.uniform(size=n)).astype(int), n_eos - 1)
        lambda_1, lambda_2 = lambdas_from_eos(index, m1, m2, masses, Lambdas)
        keep = (lambda_1 != 0) & (lambda_2 != 0)
        print(f"Prior: discarded {100 * np.mean(~keep):.1f}% of the samples with a component above the TOV mass")
    else:
        lambda_1, lambda_2 = rng.uniform(0, 5000, size=(2, n))
        keep = np.ones(n, dtype=bool)

    samples = {
        "chirp_mass": chirp_mass,
        "mass_ratio": q,
        "chi_eff": (a_1 * cos_1 + q * a_2 * cos_2) / (1 + q),
        "mass_1_source": m1, "mass_2_source": m2, "lambda_1": lambda_1, "lambda_2": lambda_2,
        "lambda_tilde": lambda_1_lambda_2_to_lambda_tilde(lambda_1, lambda_2, m1, m2),
    }
    return {key: value[keep] for key, value in samples.items()}


def bin_edges(param: str, samples: np.ndarray, window: tuple[float, float], bins: int = 40) -> np.ndarray:
    """Bins as wide as those of the posterior in the plot window, but covering the full extent of the prior."""
    low, high = PRIOR_EXTENT.get(param, (0.0, np.max(samples)))
    width = (window[1] - window[0]) / bins
    n_low, n_high = np.ceil((window[0] - low) / width - 1e-9), np.ceil((high - window[1]) / width - 1e-9)
    return window[0] + width * np.arange(-n_low, bins + n_high + 1)


def prior_density_2d(x: np.ndarray, y: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray):
    """Smoothed 2D histogram, extended by half a bin to the outer edges, and the density thresholds of LEVELS."""
    hist = gaussian_filter(np.histogram2d(x, y, bins=[x_edges, y_edges])[0], 0.9)
    flat = np.sort(hist.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    thresholds = [flat[np.searchsorted(cumulative, level)] for level in LEVELS]
    centers = [np.concatenate([e[:1], 0.5 * (e[1:] + e[:-1]), e[-1:]]) for e in (x_edges, y_edges)]
    return centers[0], centers[1], np.pad(hist, 1, mode="edge"), thresholds


def make_background(prior_low: dict, prior_high: dict):
    """The priors differ only in the spins: low-spin prior filled, high-spin prior dashed where it differs (chi_eff)."""

    def draw_background(fig, parameters):
        n = len(parameters)
        axes = np.array(fig.axes).reshape(n, n)
        for row in range(n):
            for col in range(row + 1):
                ax = axes[row, col]
                xlim, ylim = ax.get_xlim(), ax.get_ylim()
                px, py = parameters[col], parameters[row]
                for prior, filled in [(prior_low, True), (prior_high, False)]:
                    if not filled and "chi_eff" not in (px, py):
                        continue
                    x_edges = bin_edges(px, prior[px], xlim)
                    if row == col:
                        # Normalized over the full prior, so that heights compare to those of the posterior
                        density = np.histogram(prior[px], bins=x_edges)[0] / (len(prior[px]) * np.diff(x_edges))
                        if px == "chirp_mass":
                            sampled, full = PRIOR_EXTENT[px], CHIRP_MASS_PRIOR
                            density *= (sampled[1]**2 - sampled[0]**2) / (full[1]**2 - full[0]**2)
                        ax.stairs(density, x_edges, fill=filled, zorder=-10, lw=1.5, ls="-" if filled else "--",
                                  color=FILL_DARK if filled else LINE_COLOR)
                    else:
                        y_edges = bin_edges(py, prior[py], ylim)
                        x, y, hist, (t68, t95) = prior_density_2d(prior[px], prior[py], x_edges, y_edges)
                        if filled:
                            ax.contourf(x, y, hist.T, levels=[t95, t68, 1.01 * hist.max()],
                                        colors=[FILL_LIGHT, FILL_DARK], zorder=-10)
                        else:
                            ax.contour(x, y, hist.T, levels=[t95, t68], colors=LINE_COLOR, linestyles="--",
                                       linewidths=1.2, zorder=-5)
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
        return [mpatches.Patch(facecolor=FILL_DARK, edgecolor="k", label=r"Prior, $a_i \leq 0.05$"),
                Line2D([], [], color=LINE_COLOR, ls="--", lw=2, label=r"Prior, $a_i \leq 0.4$")]

    return draw_background


def main():
    parameters = ["chirp_mass", "mass_ratio", "chi_eff", "lambda_tilde"]
    ranges = {param: DEFAULT_RANGES[param] for param in parameters}
    configs = {
        "l5000": dict(colors=[BLUE, ORANGE], ranges=ranges, dummy=[1, 1, 1, 1], suffix="", recompute=False),
        "leos": dict(colors=["#2596be", RED], ranges=ranges | {"lambda_tilde": (0, 1000)}, dummy=[1, 1, 1, 0],
                     suffix="_no_zeros", recompute=True),
    }
    for name, cfg in configs.items():
        priors = [sample_prior(a_max, eos=name == "leos", chirp_mass_range=PRIOR_EXTENT["chirp_mass"])
                  for a_max in (0.05, 0.4)]
        for key in ("mass_ratio", "lambda_tilde"):
            q05, q50, q95 = np.percentile(priors[0][key], [5, 50, 95])
            print(f"{name} prior {key}: median {q50:.3f}, 90% interval [{q05:.3f}, {q95:.3f}]")
        success = create_comparison_cornerplot(
            filepaths=[os.path.join(POSTERIOR_DIR, f"prod_BW_XP_{s}_{name}_default{cfg['suffix']}.npz")
                       for s in ("s040", "s005")],
            parameters=parameters,
            labels=[r"$a_i \leq 0.4$", r"$a_i \leq 0.05$"],
            colors=cfg["colors"],
            ranges=cfg["ranges"],
            zorders=[0, 1],
            save_name=os.path.join(FIGURE_DIR, f"comparison_{name}_spin_with_prior.pdf"),
            overwrite=True,
            dummy_normalization_indices=cfg["dummy"],
            recompute_lambda_tilde=cfg["recompute"],
            draw_background=make_background(*priors),
        )
        if not success:
            sys.exit(f"Failed to create the {name} figure")


if __name__ == "__main__":
    main()
