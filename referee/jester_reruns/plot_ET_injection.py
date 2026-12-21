"""Remake ET injection KDE histograms for arbitrary EOS-derived quantities.

Supported keys (pass via QUANTITIES list or CLI):
  - "R_1.4"      → R_{1.4} interpolated from masses_EOS / radii_EOS
  - "Lambda_1.4" → Λ_{1.4} interpolated from masses_EOS / Lambdas_EOS

Adding a new quantity requires an entry in QUANTITY_CONFIG below.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import arviz
import h5py
from scipy.stats import gaussian_kde
from dataclasses import dataclass
from typing import Callable

# ---------------------------------------------------------------------------
# Matplotlib style
# ---------------------------------------------------------------------------

mpl_params = {
    "axes.grid": False,
    "text.usetex": True,
    "font.family": "serif",
    "ytick.color": "black",
    "xtick.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "font.serif": ["Computer Modern Serif"],
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 12,
    "legend.title_fontsize": 12,
    "figure.titlesize": 12,
}
plt.rcParams.update(mpl_params)

# ---------------------------------------------------------------------------
# Paths (relative to this script's directory)
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, "money_plots")

PATH_ET        = os.path.join(SCRIPT_DIR, "3G", "et",       "outdir", "results.h5")
PATH_ET_2L     = os.path.join(SCRIPT_DIR, "3G", "et_2l",    "outdir", "results.h5")
PATH_ET_CE     = os.path.join(SCRIPT_DIR, "3G", "et_ce",    "outdir", "results.h5")
PATH_ET_2L_CE  = os.path.join(SCRIPT_DIR, "3G", "et_2l_ce", "outdir", "results.h5")
PATH_RADIO     = os.path.join(SCRIPT_DIR, "radio", "outdir", "results.h5")
PATH_TARGET_EOS = os.path.join(SCRIPT_DIR, "3G", "jester_GW170817_maxL_EOS.npz")

ET_COLOR    = "#de8f05"
ET_CE_COLOR = "mediumslateblue"
RADIO_COLOR = "dimgray"

# Plot x-limits for each quantity (edit here to adjust all figures at once)
R14_LIMITS    = (11.0, 14.0)
L14_LIMITS    = (300, 550)

# ---------------------------------------------------------------------------
# Quantity config
# ---------------------------------------------------------------------------

@dataclass
class QuantityConfig:
    hdf5_y_key: str          # HDF5 dataset under posterior/derived_eos/
    eos_y_key: str           # key in the injection NPZ file
    xlabel: str              # x-axis LaTeX label
    xlim: tuple              # (xmin, xmax) for plot
    kde_pad: float           # absolute padding beyond xlim for KDE evaluation grid
    fmt: str = ".2f"         # number format for annotation text

    @property
    def kde_xrange(self) -> tuple:
        return (self.xlim[0] - self.kde_pad, self.xlim[1] + self.kde_pad)


QUANTITY_CONFIG: dict[str, QuantityConfig] = {
    "R_1.4": QuantityConfig(
        hdf5_y_key="radii_EOS",
        eos_y_key="radii_EOS",
        xlabel=r"$R_{1.4}$ [km]",
        xlim=R14_LIMITS,
        kde_pad=2.0,
    ),
    "Lambda_1.4": QuantityConfig(
        hdf5_y_key="Lambdas_EOS",
        eos_y_key="Lambdas_EOS",
        xlabel=r"$\Lambda_{1.4}$",
        xlim=L14_LIMITS,
        kde_pad=100.0,
        fmt=".0f",
    ),
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_quantity(h5_path: str, cfg: QuantityConfig) -> np.ndarray:
    """Interpolate quantity at 1.4 solar masses for each posterior sample."""
    with h5py.File(h5_path, "r") as f:
        masses = f["posterior/derived_eos/masses_EOS"][:]
        y_vals = f[f"posterior/derived_eos/{cfg.hdf5_y_key}"][:]
    return np.array([np.interp(1.4, m, y) for m, y in zip(masses, y_vals)])


def injection_value(eos: np.lib.npyio.NpzFile, cfg: QuantityConfig) -> float:
    """Interpolate the injection truth value at 1.4 solar masses."""
    return float(np.interp(1.4, eos["masses_EOS"], eos[cfg.eos_y_key]))


def credible_interval(values: np.ndarray, hdi_prob: float = 0.90):
    """Return (low_err, median, high_err) for a 1-D array."""
    med = np.median(values)
    lo, hi = arviz.hdi(values, hdi_prob=hdi_prob)
    return med - lo, med, hi - med


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------

def make_figure(vals_et, vals_et_ce, vals_radio, target_val,
                cfg: QuantityConfig,
                et_label: str, et_ce_label: str,
                plot_text: bool = False):
    x = np.linspace(*cfg.kde_xrange, 1000)
    y_radio  = gaussian_kde(vals_radio)(x)
    y_et     = gaussian_kde(vals_et)(x)
    y_et_ce  = gaussian_kde(vals_et_ce)(x)

    low_et,    med_et,    high_et    = credible_interval(vals_et)
    low_et_ce, med_et_ce, high_et_ce = credible_interval(vals_et_ce)

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.plot(x, y_radio, color=RADIO_COLOR, lw=3.0, label="Heavy PSRs")
    ax.fill_between(x, y_radio, alpha=0.3, color=RADIO_COLOR)

    ax.plot(x, y_et, color=ET_COLOR, lw=3.0, label=et_label)
    ax.fill_between(x, y_et, alpha=0.3, color=ET_COLOR)

    ax.plot(x, y_et_ce, color=ET_CE_COLOR, lw=3.0, label=et_ce_label)
    ax.fill_between(x, y_et_ce, alpha=0.3, color=ET_CE_COLOR)

    ax.axvline(x=target_val, color="black", ls="--", lw=2.0, label="Injection")

    if plot_text:
        fmt = cfg.fmt
        textstr_et    = (f"${med_et:{fmt}}"
                         f"^{{+{high_et:{fmt}}}}_{{-{low_et:{fmt}}}}$")
        textstr_et_ce = (f"${med_et_ce:{fmt}}"
                         f"^{{+{high_et_ce:{fmt}}}}_{{-{low_et_ce:{fmt}}}}$")
        ax.text(0.95, 0.95, textstr_et,
                transform=ax.transAxes,
                va="top", ha="right", color=ET_COLOR, fontsize=12)
        ax.text(0.95, 0.80, textstr_et_ce,
                transform=ax.transAxes,
                va="top", ha="right", color=ET_CE_COLOR, fontsize=12)

    ax.set_xlabel(cfg.xlabel, fontsize=12)
    ax.set_ylabel("Probability density", fontsize=12)
    ax.set_xlim(*cfg.xlim)
    ax.set_ylim(bottom=0.0)
    ax.legend(fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

QUANTITIES = ["R_1.4", "Lambda_1.4"]

# Output filename stems per quantity key
FILE_STEMS = {
    "R_1.4":      "R14",
    "Lambda_1.4": "Lambda14",
}


def run_quantity(key: str, eos, plot_text: bool = False):
    cfg = QUANTITY_CONFIG[key]
    stem = FILE_STEMS[key]

    target = injection_value(eos, cfg)

    vals_et       = load_quantity(PATH_ET,       cfg)
    vals_et_2l    = load_quantity(PATH_ET_2L,    cfg)
    vals_et_ce    = load_quantity(PATH_ET_CE,    cfg)
    vals_et_2l_ce = load_quantity(PATH_ET_2L_CE, cfg)
    vals_radio    = load_quantity(PATH_RADIO,    cfg)

    fig = make_figure(vals_et, vals_et_ce, vals_radio, target, cfg,
                      et_label=r"ET-$\Delta$", et_ce_label=r"ET-$\Delta$$+$CE",
                      plot_text=plot_text)
    fig.savefig(os.path.join(OUT_DIR, f"ET_full_injection_{stem}_histogram.pdf"),
                bbox_inches="tight")
    plt.close(fig)

    fig = make_figure(vals_et_2l, vals_et_2l_ce, vals_radio, target, cfg,
                      et_label="ET-2L", et_ce_label="ET-2L$+$CE",
                      plot_text=plot_text)
    fig.savefig(os.path.join(OUT_DIR, f"ET_2L_full_injection_{stem}_histogram.pdf"),
                bbox_inches="tight")
    plt.close(fig)


def main(plot_text: bool = False):
    eos = np.load(PATH_TARGET_EOS)
    os.makedirs(OUT_DIR, exist_ok=True)

    for key in QUANTITIES:
        run_quantity(key, eos, plot_text=plot_text)


if __name__ == "__main__":
    main()
