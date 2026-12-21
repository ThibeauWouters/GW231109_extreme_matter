"""Build a LaTeX table of 90% credible intervals for ET injection quantities.

Reads HDF5 results for each network configuration and the radio run, computes
the requested quantities at 1.4 M_sun via interpolation, and writes a booktabs-
style .tex table to money_plots/.

Currently active quantities: Lambda_1.4
Extend by adding entries to QUANTITY_CONFIG and QUANTITIES below.
"""

import os
import numpy as np
import h5py
import arviz

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR    = os.path.join(SCRIPT_DIR, "money_plots")

PATH_ET        = os.path.join(SCRIPT_DIR, "3G", "et",       "outdir", "results.h5")
PATH_ET_2L     = os.path.join(SCRIPT_DIR, "3G", "et_2l",    "outdir", "results.h5")
PATH_ET_CE     = os.path.join(SCRIPT_DIR, "3G", "et_ce",    "outdir", "results.h5")
PATH_ET_2L_CE  = os.path.join(SCRIPT_DIR, "3G", "et_2l_ce", "outdir", "results.h5")
PATH_RADIO     = os.path.join(SCRIPT_DIR, "radio", "outdir", "results.h5")
PATH_TARGET_EOS = os.path.join(SCRIPT_DIR, "3G", "jester_GW170817_maxL_EOS.npz")

# Network configurations in display order
NETWORKS = [
    (r"ET-$\Delta$",         PATH_ET),
    ("ET-2L",                PATH_ET_2L),
    (r"ET-$\Delta$$+$CE",    PATH_ET_CE),
    ("ET-2L$+$CE",           PATH_ET_2L_CE),
]

# ---------------------------------------------------------------------------
# Quantity config
# ---------------------------------------------------------------------------

from dataclasses import dataclass

@dataclass
class QuantityConfig:
    hdf5_y_key: str   # dataset under posterior/derived_eos/
    eos_y_key: str    # key in the injection NPZ
    header: str       # LaTeX column header
    fmt: str = ".0f"  # number format for table entries


QUANTITY_CONFIG: dict[str, QuantityConfig] = {
    "Lambda_1.4": QuantityConfig(
        hdf5_y_key="Lambdas_EOS",
        eos_y_key="Lambdas_EOS",
        header=r"$\Lambda_{1.4}$",
        fmt=".0f",
    ),
    # Example – uncomment to add R_1.4:
    # "R_1.4": QuantityConfig(
    #     hdf5_y_key="radii_EOS",
    #     eos_y_key="radii_EOS",
    #     header=r"$R_{1.4}$ [km]",
    #     fmt=".2f",
    # ),
}

# Quantities to include in this run (controls column order)
QUANTITIES = ["Lambda_1.4"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_quantity(h5_path: str, cfg: QuantityConfig) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        masses = f["posterior/derived_eos/masses_EOS"][:]
        y_vals = f[f"posterior/derived_eos/{cfg.hdf5_y_key}"][:]
    return np.array([np.interp(1.4, m, y) for m, y in zip(masses, y_vals)])


def injection_value(eos: np.lib.npyio.NpzFile, cfg: QuantityConfig) -> float:
    return float(np.interp(1.4, eos["masses_EOS"], eos[cfg.eos_y_key]))


def ci_string(values: np.ndarray, fmt: str, hdi_prob: float = 0.90) -> str:
    med = np.median(values)
    lo, hi = arviz.hdi(values, hdi_prob=hdi_prob)
    return f"${med:{fmt}}^{{+{hi - med:{fmt}}}}_{{-{med - lo:{fmt}}}}$"


# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------

def build_table(quantities: list[str], hdi_prob: float = 0.90) -> str:
    cfgs = {q: QUANTITY_CONFIG[q] for q in quantities}
    eos  = np.load(PATH_TARGET_EOS)

    # Print injection truth values
    for q, cfg in cfgs.items():
        inj = injection_value(eos, cfg)
        print(f"Injection {q}: {inj:{cfg.fmt}}")

    # Load posteriors: {quantity: {label: array}}
    posteriors: dict[str, dict[str, np.ndarray]] = {q: {} for q in quantities}
    for label, path in NETWORKS:
        for q, cfg in cfgs.items():
            posteriors[q][label] = load_quantity(path, cfg)

    # Build LaTeX
    # tabular* fixes the table to TABLE_WIDTH and uses \extracolsep{\fill}
    # to distribute whitespace — no font scaling unlike \resizebox.
    TABLE_WIDTH = "0.75\\columnwidth"
    col_spec = "@{\\extracolsep{\\fill}}l" + "c" * len(quantities)
    headers  = " & ".join(cfg.header for cfg in cfgs.values())

    tab = []
    tab.append(f"\\begin{{tabular*}}{{{TABLE_WIDTH}}}{{{col_spec}}}")
    tab.append("\\toprule\\toprule")
    tab.append(f"Network & {headers} \\\\")
    tab.append("\\midrule")

    for label, _ in NETWORKS:
        cells = []
        for q, cfg in cfgs.items():
            cells.append(ci_string(posteriors[q][label], cfg.fmt, hdi_prob))
        tab.append(f"{label} & {' & '.join(cells)} \\\\")
        tab.append("\\addlinespace")

    tab.append("\\bottomrule\\bottomrule")
    tab.append("\\end{tabular*}")

    lines = tab

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    table = build_table(QUANTITIES)

    out_path = os.path.join(OUT_DIR, "ET_injection_table.tex")
    with open(out_path, "w") as f:
        f.write(table)


if __name__ == "__main__":
    main()
