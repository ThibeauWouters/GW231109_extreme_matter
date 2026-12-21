"""
Compare the posteriors of GW170817, GW231109 and their combination. All of these include the constraint from the heavy
pulsars, so that the posterior from the heavy pulsars alone (run `radio`) is shown in gray as the baseline:
  (i) cornerplot of the nuclear empirical parameters and nbreak, with the baseline only in the 1D panels. Dark (light) fill
      and solid (dashed) lines denote the 68% (95%) credible area. The
      numbers above the 1D panels are the JSD between posterior and baseline in bits (figures/eos/combined_corner.pdf);
      The versions with suffix _full also show the third and fourth order parameters (Q and Z);
  (ii) 95% credible bands of the speed-of-sound profile and the distribution of nbreak (figures/eos/combined_cs2.pdf).

  (iii) both in a single figure, with all parameters in the cornerplot (figures/eos/master_plot_NEPs.pdf).

By default all samples get equal weight, to match the tables in the paper; see plot_eos_posteriors.py for --weighted.

The same figures are made for each of the 3G injection runs separately (figures/eos/3g/<network>_{corner,cs2,...}.pdf),
with the injected EOS in black (see verify_injection_eos.py).

Usage:
    python plot_eos_comparison.py [--weighted]
"""

import os
import sys
from collections.abc import Iterable
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import jensenshannon

from plot_eos_posteriors import (CS2_GRID, FIGURE_DIR, FM3_TO_M3, FULL_PARAMETERS, HERE, LEVELS, NSAT, PARAMETERS, RUN_DIR, RUNS,
                                 load_run, weighted_quantile)

COLORBLIND = sns.color_palette("colorblind").as_hex()
# Name of the figure: runs, in the order of drawing and of the legend (blue, orange, green)
COMPARISONS = {
    "combined": ["GW170817", "GW231109", "GW170817_GW231109"],
    "3g/et": ["3G/et"],
    "3g/et_2l": ["3G/et_2l"],
    "3g/et_ce": ["3G/et_ce"],
    "3g/et_2l_ce": ["3G/et_2l_ce"],
}
FILL_DARK, FILL_LIGHT = "#bdbdbd", "#e3e3e3"  # same grays as the prior in Fig. 2
BASELINE = "radio"
# The EOS used for the 3G injections: despite its name, the maximum posterior EOS of the original heavy PSRs run
INJECTION_FILE = os.path.join(RUN_DIR, "3G", "jester_GW170817_maxL_EOS.npz")
BINS = 20
SMOOTH = 2.0  # bins


# Parameters of the injected EOS, recovered from this table by verify_injection_eos.py
INJECTION_PARAMETERS_FILE = os.path.join(HERE, "verify_injection_eos.npz")


def sound_speed(n: np.ndarray, p: np.ndarray, e: np.ndarray) -> np.ndarray:
    """cs2 = dp/de on CS2_GRID, for densities n in nsat and p, e in the same units."""
    # Skip the (nearly) duplicate point where the metamodel is joined to the speed-of-sound extension
    keep = np.concatenate([[True], np.diff(e) > 1e-6 * e[1:]])
    n, p, e = n[keep], p[keep], e[keep]
    return np.interp(CS2_GRID, 0.5 * (n[1:] + n[:-1]), np.diff(p) / np.diff(e))


def load_injection() -> np.ndarray:
    data = np.load(INJECTION_FILE)
    return sound_speed(data["n"] / FM3_TO_M3 / NSAT, data["p"], data["e"])


def jsd_bits(x: np.ndarray, x_weights: np.ndarray, y: np.ndarray, y_weights: np.ndarray, limits: tuple,
             bins: int = BINS) -> float:
    """Jensen-Shannon divergence in bits, from histograms since a KDE is biased at the sharp prior edges."""
    p = np.histogram(x, bins=bins, range=limits, weights=x_weights)[0]
    q = np.histogram(y, bins=bins, range=limits, weights=y_weights)[0]
    return float(jensenshannon(p, q, base=2) ** 2)  # scipy returns the square root of the divergence


def density_2d(x: np.ndarray, y: np.ndarray, weights: np.ndarray, xlim: tuple, ylim: tuple):
    """Smoothed 2D histogram, extended to the prior edges, and the density thresholds of LEVELS."""
    hist, x_edges, y_edges = np.histogram2d(x, y, bins=BINS, range=[xlim, ylim], weights=weights)
    hist = gaussian_filter(hist, SMOOTH)
    flat = np.sort(hist.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    thresholds = [flat[np.searchsorted(cumulative, level)] for level in LEVELS]
    centers = [np.concatenate([e[:1], 0.5 * (e[1:] + e[:-1]), e[-1:]]) for e in (x_edges, y_edges)]
    return centers[0], centers[1], np.pad(hist, 1, mode="edge").T, thresholds


def legend_handles(runs: Iterable[str]) -> list:
    return [Patch(color=FILL_DARK, label=RUNS[BASELINE])] + [Line2D([], [], color=color, lw=2.5, label=RUNS[run])
                                                             for run, color in zip(runs, COLORBLIND)]


def load_injection_parameters() -> dict[str, float]:
    with np.load(INJECTION_PARAMETERS_FILE) as data:
        return {key: float(data[key]) for key in FULL_PARAMETERS}


def draw_corner(baseline: dict, posteriors: dict[str, dict], parameters: dict, injection: dict[str, float] | None,
                large_jsd: bool = False):
    """If large_jsd, three JSD values are placed in a triangle (first two on top, third below) to allow a larger font."""
    n = len(parameters)
    fig, axes = plt.subplots(n, n, figsize=(2.4 * n, 2.4 * n), gridspec_kw=dict(wspace=0.06, hspace=0.06))
    for row, (py, (ylabel, ylim)) in enumerate(parameters.items()):
        for col, (px, (xlabel, xlim)) in enumerate(parameters.items()):
            ax = axes[row, col]
            if col > row:
                ax.axis("off")
                continue
            if row == col:
                histogram = dict(bins=BINS, range=xlim, density=True)
                heights = [ax.hist(baseline[px], weights=baseline["weights"], color=FILL_DARK, **histogram)[0]]
                for data, color in zip(posteriors.values(), COLORBLIND):
                    heights.append(ax.hist(data[px], weights=data["weights"], histtype="step", lw=2, color=color,
                                           **histogram)[0])
                ax.set_ylim(0, 1.15 * np.max(heights))
                jsds = [jsd_bits(data[px], data["weights"], baseline[px], baseline["weights"], xlim)
                        for data in posteriors.values()]
                print(f"JSD with {BASELINE} [bits], {px}: "
                      + ", ".join(f"{run} {jsd:.4f}" for run, jsd in zip(posteriors, jsds)))
                for i, (jsd, color) in enumerate(zip(jsds, COLORBLIND)):
                    x, y, fontsize = (i + 0.5) / len(jsds), 1.03, 16
                    if large_jsd:
                        x, y = [(0.24, 1.2), (0.76, 1.2), (0.5, 1.03)][i] if len(jsds) == 3 else (x, y)
                        fontsize = 24
                    ax.text(x, y, f"${jsd:.3f}$", color=color, fontsize=fontsize, ha="center", va="bottom",
                            transform=ax.transAxes)
                ax.set_yticks([])
            else:
                # The baseline is nearly flat in these parameters, so that it is only shown in the 1D panels
                for data, color in zip(posteriors.values(), COLORBLIND):
                    x, y, hist, (t68, t95) = density_2d(data[px], data[py], data["weights"], xlim, ylim)
                    # Only fill the first run, since overlapping fills mix into colors that are not in the legend
                    if color == COLORBLIND[0]:
                        ax.contourf(x, y, hist, levels=[t95, t68, 1.01 * hist.max()],
                                    colors=[to_rgba(color, 0.2), to_rgba(color, 0.5)])
                    else:
                        ax.contour(x, y, hist, levels=[t95, t68], colors=color, linewidths=2.2, linestyles=["--", "-"])
                ax.set_ylim(ylim)
                ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            if injection is not None:
                ax.axvline(injection[px], color="black", lw=1.5)
                if row != col:
                    ax.axhline(injection[py], color="black", lw=1.5)
                    ax.plot(injection[px], injection[py], "o", color="black", ms=8)
            ax.set_xlim(xlim)
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.tick_params(labelsize=17, labelbottom=row == n - 1, labelleft=col == 0 and row > 0)
            if row == n - 1:
                ax.set_xlabel(xlabel, fontsize=22)
            if col == 0 and row > 0:
                ax.set_ylabel(ylabel, fontsize=22)
    fig.align_labels()
    return fig, axes


def plot_corner(baseline: dict, posteriors: dict[str, dict], save_name: str, parameters: dict = PARAMETERS,
                injection: dict[str, float] | None = None) -> None:
    fig, _ = draw_corner(baseline, posteriors, parameters, injection)
    handles = legend_handles(posteriors)
    if injection is not None:
        handles.append(Line2D([], [], color="black", lw=1.5, marker="o", ms=8, label="Injection"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, 0.88), fontsize=4.8 * len(parameters),
               frameon=False)
    fig.savefig(save_name, bbox_inches="tight")
    plt.close(fig)


def draw_cs2(ax, baseline: dict, posteriors: dict[str, dict], injection: np.ndarray | None, injection_style: str = "--",
             scale: float = 1.0) -> None:
    """Credible bands of cs2, with the medians of nbreak. All line widths and font sizes scale with `scale`."""
    low, high = weighted_quantile(baseline["cs2"], [0.025, 0.975], baseline["weights"])
    ax.fill_between(CS2_GRID, low, high, color=FILL_LIGHT, lw=0)
    for data, color in zip(posteriors.values(), COLORBLIND):
        low, high = weighted_quantile(data["cs2"], [0.025, 0.975], data["weights"])
        ax.fill_between(CS2_GRID, low, high, color=color, alpha=0.3 if len(posteriors) == 1 else 0.1, lw=0)
        for edge in (low, high):
            ax.plot(CS2_GRID, edge, color=color, lw=1.8 * scale)
        ax.axvline(median_nbreak(data), color=color, ls="--", lw=1.2 * scale)
    ax.text(1.46, 0.97, r"median $n_{\rm break}$", rotation=90, ha="right", va="top", fontsize=14 * scale)
    if injection is not None:
        ax.plot(CS2_GRID, injection, color="black", ls=injection_style, lw=2 * scale)
    ax.set_xlim(CS2_GRID[0], CS2_GRID[-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$n$ [$n_{\rm sat}$]", fontsize=18 * scale)
    ax.set_ylabel(r"$c_s^2$ [$c^2$]", fontsize=18 * scale)
    ax.tick_params(labelsize=15 * scale)


def median_nbreak(data: dict) -> float:
    return weighted_quantile(data["nbreak"][:, None], [0.5], data["weights"])[0, 0]


def plot_cs2(baseline: dict, posteriors: dict[str, dict], save_name: str, injection: np.ndarray | None = None) -> None:
    fig, (ax_top, ax) = plt.subplots(2, 1, figsize=(6.2, 6.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1, 4], hspace=0.05))
    draw_cs2(ax, baseline, posteriors, injection)
    histogram = dict(bins=BINS, range=PARAMETERS["nbreak"][1], density=True)
    ax_top.hist(baseline["nbreak"], weights=baseline["weights"], color=FILL_DARK, **histogram)
    for data, color in zip(posteriors.values(), COLORBLIND):
        ax_top.hist(data["nbreak"], weights=data["weights"], histtype="step", lw=1.5, color=color, **histogram)
        ax_top.axvline(median_nbreak(data), color=color, ls="--", lw=1.2)
    ax_top.set_yticks([])
    ax_top.set_ylabel(r"$p(n_{\rm break})$", fontsize=15)
    handles = legend_handles(posteriors)
    if injection is not None:
        handles.append(Line2D([], [], color="black", ls="--", lw=2, label="Injection"))
        ax_top.axvline(load_injection_parameters()["nbreak"], color="black", ls="--", lw=1.5)
    ax_top.legend(handles=handles, loc="center right", frameon=False, fontsize=11, labelspacing=0.2)
    fig.savefig(save_name, bbox_inches="tight")
    plt.close(fig)


def plot_master(baseline: dict, posteriors: dict[str, dict], save_name: str, is_injection: bool) -> None:
    """Cornerplot of all parameters, with cs2 in the empty top right corner and the legend below it."""
    fig, axes = draw_corner(baseline, posteriors, FULL_PARAMETERS, load_injection_parameters() if is_injection else None,
                            large_jsd=True)
    # The panels in rows 0-2 and columns 5-8 are empty, as well as row 3, which is used for the labels
    left, bottom = axes[2, 5].get_position().min
    right, top = axes[0, 8].get_position().max
    cell = axes[0, 0].get_position()
    ax = fig.add_axes((left, bottom, right - left, top - bottom))
    # Solid black line for the injection, as in the cornerplot
    draw_cs2(ax, baseline, posteriors, load_injection() if is_injection else None, injection_style="-", scale=1.9)
    handles = legend_handles(posteriors)
    for handle in handles:
        handle.set_label(str(handle.get_label()).replace("GW170817+GW231109", "GW170817+\nGW231109"))
    if is_injection:
        handles.append(Line2D([], [], color="black", lw=2.5, marker="o", ms=10, label="Injection"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(right, bottom - 0.72 * cell.height), fontsize=36,
               frameon=False, labelspacing=0.25, borderpad=0, borderaxespad=0)
    fig.savefig(save_name, bbox_inches="tight")
    plt.close(fig)


def main(use_weights: bool = False) -> None:
    figure_dir = FIGURE_DIR + "_weighted" if use_weights else FIGURE_DIR
    baseline = load_run(BASELINE, use_weights)
    for name, runs in COMPARISONS.items():
        posteriors = {run: load_run(run, use_weights) for run in runs}
        os.makedirs(os.path.dirname(os.path.join(figure_dir, name)), exist_ok=True)
        is_injection = name.startswith("3g/")
        corner = partial(plot_corner, injection=load_injection_parameters() if is_injection else None)
        for kind, plot in [("corner", corner), ("corner_full", partial(corner, parameters=FULL_PARAMETERS)),
                           ("cs2", partial(plot_cs2, injection=load_injection() if is_injection else None))]:
            save_name = os.path.join(figure_dir, f"{name}_{kind}.pdf")
            plot(baseline, posteriors, save_name)
            print(f"Saved {save_name}")
        prefix, network = os.path.split(name)
        save_name = os.path.join(figure_dir, prefix, f"{network}_master_plot_NEPs.pdf" if is_injection else "master_plot_NEPs.pdf")
        plot_master(baseline, posteriors, save_name, is_injection)
        print(f"Saved {save_name}")


if __name__ == "__main__":
    main(use_weights="--weighted" in sys.argv)
