#!/usr/bin/env python3
"""
Final GW PE figures script for GW231109 extreme matter investigations.
Creates comparison corner plots from .npz posterior files with customizable datasets,
parameters, colors, and ranges.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import corner
import arviz

from bilby.gw.conversion import component_masses_to_chirp_mass, component_masses_to_mass_ratio
from bilby.gw.conversion import lambda_1_lambda_2_to_lambda_tilde, lambda_1_lambda_2_to_delta_lambda_tilde
from bilby.gw.conversion import convert_to_lal_binary_neutron_star_parameters
from bilby.gw.conversion import generate_spin_parameters, generate_component_spins
from bilby.gw.conversion import luminosity_distance_to_redshift

# Configuration flag: recompute lambda_tilde from lambda_1, lambda_2 and source-frame masses
RECOMPUTE_LAMBDA_TILDE = True

# If running on Mac, so we can use TeX (not on Jarvis), change some rc params
if "Woute029" in os.getcwd():
    print(f"Updating plotting parameters for TeX")
    fs = 18
    ticks_fs = 20
    label_fs = 24  # Bigger labels
    legend_fs = 24  # Smaller legend
    labelpad = 18  # Bigger labelpad
    rc_params = {"axes.grid": False,
            "text.usetex" : True,
            "font.family" : "serif",
            "font.serif" : ["Computer Modern Serif"],
            "xtick.labelsize": ticks_fs,
            "ytick.labelsize": ticks_fs,
            "axes.labelsize": label_fs,
            "legend.fontsize": legend_fs,
            "legend.title_fontsize": legend_fs,
            "figure.titlesize": fs}
    plt.rcParams.update(rc_params)
    

# Parameter translation dictionary for LaTeX symbols
PARAMETER_LABELS = {
    "chirp_mass": r"$\mathcal{M}_c$ [M$_\odot$]",
    "mass_ratio": r"$q$",
    "lambda_1": r"$\Lambda_1$",
    "lambda_2": r"$\Lambda_2$",
    "chi_eff": r"$\chi_{\rm eff}$",
    "lambda_tilde": r"$\tilde{\Lambda}$",
    "chi_1": r"$\chi_1$",
    "chi_2": r"$\chi_2$",
    "mass_1": r"$m_1$ [M$_\odot$]",
    "mass_2": r"$m_2$ [M$_\odot$]",
    "mass_1_source": r"$m_1^{\rm src}$ [M$_\odot$]",
    "mass_2_source": r"$m_2^{\rm src}$ [M$_\odot$]",
    "luminosity_distance": r"$d_L$ [Mpc]",
    "theta_jn": r"$\theta_{JN}$",
    "psi": r"$\psi$",
    "phase": r"$\phi$",
    "geocent_time": r"$t_c$",
    "ra": r"$\alpha$",
    "dec": r"$\delta$",
    "a_1": r"$a_1$",
    "a_2": r"$a_2$",
    "tilt_1": r"$\theta_1$",
    "tilt_2": r"$\theta_2$",
    "phi_12": r"$\Delta\phi$",
    "phi_jl": r"$\phi_{JL}$",
    "EOS": r"EOS"
}

# Default corner plot settings
DEFAULT_CORNER_KWARGS = {
    "bins": 40,
    "smooth": 0.9,
    "plot_datapoints": False,
    "plot_density": False,
    "fill_contours": True,
    "show_titles": False,
    "title_fmt": ".3f",
    "levels": [0.68, 0.95],
    "labelpad": 0.10,
    "max_n_ticks": 3,
    "min_n_ticks": 2,
}

# Default colors
ORANGE = "#de8f07"
BLUE = "#0472b1"
GREEN = "#019e72"
RED = "palevioletred"

# Default parameter ranges for plots
DEFAULT_RANGES = {
    "chirp_mass": (1.3055, 1.3080),
    "mass_ratio": (0.3, 1.0),
    "chi_eff": (-0.02, 0.15),
    "lambda_1": (0, 5000),
    "lambda_2": (0, 5000),
    "lambda_tilde": (0, 5000),
    "luminosity_distance": (100, 300),
    "mass_1_source": (1.0, 3.0),
    "mass_2_source": (1.0, 3.0),
}


def ensure_directory_exists(filepath: str):
    """
    Ensure the directory for a filepath exists.

    Args:
        filepath (str): Full file path
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)


def load_npz_data(filepath: str, parameters: list[str],
                   allow_missing: list[str] = None) -> np.ndarray:
    """
    Load posterior samples from .npz file.

    Args:
        filepath (str): Path to .npz file
        parameters (list[str]): Parameters to extract
        allow_missing (list[str]): Parameters allowed to be missing from the file;
            they are filled with zeros and should be overwritten by the caller.

    Returns:
        np.ndarray: Samples array with shape (n_samples, n_parameters)
    """
    data = np.load(filepath)
    allow_missing = allow_missing or []

    available_params = list(data.keys())
    truly_missing = [p for p in parameters if p not in available_params and p not in allow_missing]

    if truly_missing:
        raise ValueError(f"Parameters {truly_missing} not found in {filepath}. "
                        f"Available: {available_params}")

    # Use first available param to determine sample count for placeholder columns
    n_samples = len(data[available_params[0]])

    samples = []
    for param in parameters:
        if param in data:
            samples.append(data[param])
        else:
            samples.append(np.zeros(n_samples))

    samples_array = np.column_stack(samples)

    print(f"Loaded {len(samples_array)} samples from {filepath}")
    print(f"  Parameters: {parameters}")

    return samples_array


def create_comparison_cornerplot(
    filepaths: list[str],
    parameters: list[str],
    labels: list[str],
    colors: list[str] = None,
    ranges: dict = None,
    zorders: list[int] = None,
    save_name: str = "./figures/GW_PE/comparison_cornerplot.pdf",
    overwrite: bool = False,
    dummy_normalization_indices: list[int] = None,
    truths: list[float] = None,
    reverse_legend: bool = True,
    show_credible_intervals: bool = True,
    credible_interval_formats: dict = None,
    recompute_lambda_tilde: bool = False,
    recompute_chi_eff: bool = False
) -> bool:
    """
    Create a comparison corner plot with multiple datasets overlaid.

    Args:
        filepaths (list[str]): List of paths to .npz files
        parameters (list[str]): Parameters to include in the corner plot
        labels (list[str]): Labels for each dataset
        colors (list[str]): Colors for each dataset (optional, uses defaults)
        ranges (dict): Parameter ranges as {param: (min, max)} (optional)
        zorders (list[int]): Z-order for each dataset (higher values appear on top, optional)
        save_name (str): Output filename
        overwrite (bool): Whether to overwrite existing plots
        dummy_normalization_indices (list[int]): Indices of datasets to use for each parameter
            to create a dummy normalization dataset (optional)
        truths (list[float]): True values for each parameter to plot as reference lines (optional)
        reverse_legend (bool): Whether to reverse legend order (default True shows highest z-order first)
        show_credible_intervals (bool): Whether to show 90% credible intervals on 1D panels (default True)
        credible_interval_formats (dict): Custom format strings for credible intervals as {param: format_string}
            (e.g., {"chirp_mass": ".5f"}). If not provided, format is auto-determined from parameter range (optional)
        recompute_lambda_tilde (bool): Whether to recompute lambda_tilde from lambda_1, lambda_2, and source-frame masses
            using bilby.gw.conversion.lambda_1_lambda_2_to_lambda_tilde (default False)
        recompute_chi_eff (bool): Whether to recompute chi_eff from a_1, a_2, tilt_1, tilt_2, mass_ratio
            (useful for aligned-spin bilby runs that don't store chi_eff directly, default False)

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        if os.path.exists(save_name) and not overwrite:
            print(f"File {save_name} already exists, skipping...")
            return True

        print(f"Creating comparison corner plot for {len(filepaths)} datasets")
        print(f"Parameters: {parameters}")

        # Set default colors if not provided
        if colors is None:
            default_colors = [ORANGE, BLUE, GREEN, RED]
            colors = default_colors[:len(filepaths)]

        # Set default z-orders if not provided
        if zorders is None:
            zorders = list(range(len(filepaths)))

        # Validate inputs
        if len(labels) != len(filepaths):
            raise ValueError(f"Number of labels ({len(labels)}) must match number of filepaths ({len(filepaths)})")

        if len(colors) != len(filepaths):
            raise ValueError(f"Number of colors ({len(colors)}) must match number of filepaths ({len(filepaths)})")

        # Determine which parameters may be absent and will be computed
        derivable = []
        if recompute_lambda_tilde:
            derivable.append("lambda_tilde")
        if recompute_chi_eff:
            derivable.append("chi_eff")

        # Load all datasets
        all_samples = []
        for i, filepath in enumerate(filepaths):
            print(f"\nLoading dataset {i+1}/{len(filepaths)}: {filepath}")
            print(f"  Label: {labels[i]}, Color: {colors[i]}, Z-order: {zorders[i]}")

            samples = load_npz_data(filepath, parameters, allow_missing=derivable)

            # Recompute lambda_tilde if requested
            if recompute_lambda_tilde and "lambda_tilde" in parameters:
                print(f"  Recomputing lambda_tilde from lambda_1, lambda_2, and source-frame masses...")
                lt_idx = parameters.index("lambda_tilde")

                # Load the required data for recomputation
                data = np.load(filepath)
                lambda_1 = data['lambda_1']
                lambda_2 = data['lambda_2']
                mass_1_source = data['mass_1_source']
                mass_2_source = data['mass_2_source']

                # Recompute lambda_tilde using bilby with source-frame masses
                lambda_tilde_new = lambda_1_lambda_2_to_lambda_tilde(
                    lambda_1, lambda_2, mass_1_source, mass_2_source
                )

                # Replace in samples array
                samples[:, lt_idx] = lambda_tilde_new
                print(f"  Lambda_tilde recomputed: mean={np.mean(lambda_tilde_new):.2f}, "
                      f"median={np.median(lambda_tilde_new):.2f}")

            # Recompute chi_eff if requested (for aligned-spin runs: chi_eff = (a1*cos(t1) + q*a2*cos(t2))/(1+q))
            if recompute_chi_eff and "chi_eff" in parameters:
                print(f"  Recomputing chi_eff from a_1, a_2, tilt_1, tilt_2, mass_ratio...")
                ce_idx = parameters.index("chi_eff")
                data = np.load(filepath)
                a_1 = data['a_1']
                a_2 = data['a_2']
                tilt_1 = data['tilt_1']
                tilt_2 = data['tilt_2']
                q = data['mass_ratio']
                chi_eff_new = (a_1 * np.cos(tilt_1) + q * a_2 * np.cos(tilt_2)) / (1 + q)
                samples[:, ce_idx] = chi_eff_new
                print(f"  chi_eff recomputed: mean={np.mean(chi_eff_new):.4f}, "
                      f"median={np.median(chi_eff_new):.4f}")

            all_samples.append(samples)

        if not all_samples:
            print("No valid samples loaded!")
            return False

        # Sort all datasets by z-order for proper plotting (lower z-order first)
        sorted_data = sorted(zip(zorders, all_samples, labels, colors), key=lambda x: x[0])
        zorders_sorted, all_samples, labels, colors = zip(*sorted_data)
        zorders = list(zorders_sorted)
        all_samples = list(all_samples)
        labels = list(labels)
        colors = list(colors)

        # Create dummy normalization dataset if requested
        dummy_dataset = None
        if dummy_normalization_indices is not None:
            # Validate dummy_normalization_indices
            n_params = len(parameters)
            if len(dummy_normalization_indices) != n_params:
                raise ValueError(f"dummy_normalization_indices must have length {n_params} "
                               f"(number of parameters), got {len(dummy_normalization_indices)}")

            # Check that all indices are valid dataset indices
            n_datasets = len(all_samples)
            for i, idx in enumerate(dummy_normalization_indices):
                if not (0 <= idx < n_datasets):
                    raise ValueError(f"dummy_normalization_indices[{i}] = {idx} is not a valid "
                                   f"dataset index (0 to {n_datasets-1})")

            # Find minimum number of samples across all datasets
            min_samples = min(len(samples) for samples in all_samples)
            print(f"\nCreating dummy normalization dataset using dataset indices: {dummy_normalization_indices}")
            print(f"Using minimum sample count: {min_samples}")

            # Create dummy dataset by selecting specified dataset for each parameter
            dummy_columns = []
            for param_idx, dataset_idx in enumerate(dummy_normalization_indices):
                samples = all_samples[dataset_idx]
                # Downsample to min_samples by taking first min_samples rows
                downsampled_samples = samples[:min_samples]
                dummy_columns.append(downsampled_samples[:, param_idx])

            dummy_dataset = np.column_stack(dummy_columns)
            print(f"Created dummy dataset with shape: {dummy_dataset.shape}")

        # Create the corner plot with the first dataset
        print("\nCreating corner plot...")

        # Set up corner kwargs
        corner_kwargs = DEFAULT_CORNER_KWARGS.copy()
        corner_kwargs["color"] = colors[0]
        corner_kwargs["density"] = True  # Use density normalization for all histograms
        corner_kwargs["hist_kwargs"] = {"density": True}

        # Apply parameter ranges if provided
        if ranges:
            range_list = []
            for param in parameters:
                if param in ranges:
                    range_list.append(ranges[param])
                else:
                    range_list.append(None)
            corner_kwargs["range"] = range_list

        # Create parameter labels using translation dictionary
        parameter_labels = [PARAMETER_LABELS.get(param, param) for param in parameters]

        # Add truths if provided
        if truths is not None:
            corner_kwargs["truths"] = truths
            corner_kwargs["truth_color"] = "black"

        # Create initial plot
        corner_kwargs["labels"] = parameter_labels
        fig = corner.corner(all_samples[0], **corner_kwargs)

        # Overlay additional datasets
        for i in range(1, len(all_samples)):
            corner_kwargs_overlay = corner_kwargs.copy()
            # Deep copy the range to avoid modification issues
            if "range" in corner_kwargs_overlay:
                corner_kwargs_overlay["range"] = corner_kwargs_overlay["range"].copy()
            corner_kwargs_overlay["color"] = colors[i]
            corner_kwargs_overlay["hist_kwargs"] = {"color": colors[i], "density": True}
            corner_kwargs_overlay["density"] = True
            corner_kwargs_overlay["fig"] = fig
            corner_kwargs_overlay["labels"] = parameter_labels
            # Keep truths in overlay plots
            if truths is not None:
                corner_kwargs_overlay["truths"] = truths
                corner_kwargs_overlay["truth_color"] = "black"

            corner.corner(all_samples[i], **corner_kwargs_overlay)

        # Plot dummy normalization dataset last (invisible, for normalization)
        if dummy_dataset is not None:
            print("Adding dummy normalization dataset...")
            invisible_kwargs = DEFAULT_CORNER_KWARGS.copy()
            invisible_kwargs.update({
                'labels': parameter_labels,
                'hist_kwargs': {'alpha': 0, "density": True},  # Invisible histograms
                'plot_density': False,     # Disable 2D density plots
                'plot_contours': False,    # Disable 2D contours
                'plot_datapoints': False,  # Disable scatter points
                'no_fill_contours': True,  # Disable filled contours
                'color': 'black',
                'density': True,           # Use density normalization
                'fig': fig
            })

            # Apply parameter ranges if provided
            if ranges:
                range_list = []
                for param in parameters:
                    if param in ranges:
                        range_list.append(ranges[param])
                    else:
                        range_list.append(None)
                invisible_kwargs["range"] = range_list

            # Keep truths in dummy plot
            if truths is not None:
                invisible_kwargs["truths"] = truths
                invisible_kwargs["truth_color"] = "black"

            corner.corner(dummy_dataset, **invisible_kwargs)

        # Add credible interval annotations as titles on 1D panels
        if show_credible_intervals:
            print("Adding 90% credible interval annotations as titles...")

            # Get the axes from the figure (corner plot creates a grid of axes)
            axes = np.array(fig.axes).reshape((len(parameters), len(parameters)))

            # For each parameter (diagonal), compute credible intervals for all datasets
            for param_idx, param in enumerate(parameters):
                ax = axes[param_idx, param_idx]  # Get diagonal axis

                # Font size for credible intervals
                fontsize = 18

                # Add credible interval text for each dataset with matching colors
                for dataset_idx in range(len(all_samples)):
                    # Get samples for this parameter from this dataset
                    param_samples = all_samples[dataset_idx][:, param_idx]

                    # Compute 90% HDI credible interval using arviz
                    low, high = arviz.hdi(param_samples, hdi_prob=0.90)
                    med = np.median(param_samples)

                    # Format credible interval string
                    # Check if custom format is provided for this parameter
                    if credible_interval_formats is not None and param in credible_interval_formats:
                        fmt = credible_interval_formats[param]
                    else:
                        # Determine number of decimal places based on parameter range
                        param_range = np.ptp([low, high])
                        if param_range < 0.1:
                            fmt = ".4f"
                        elif param_range < 1:
                            fmt = ".3f"
                        elif param_range < 10:
                            fmt = ".2f"
                        else:
                            fmt = ".1f"

                    textstr = f"${med:{fmt}}^{{+{high - med:{fmt}}}}_{{-{med - low:{fmt}}}}$"

                    # Position text above the plot (stacked vertically for multiple datasets)
                    # Start from y=1.05 and stack downward with spacing
                    y_pos = 1.05 + (len(all_samples) - 1 - dataset_idx) * 0.20

                    # Add colored text
                    ax.text(0.5, y_pos, textstr,
                           transform=ax.transAxes,
                           verticalalignment='bottom',
                           horizontalalignment='center',
                           color=colors[dataset_idx],
                           fontsize=fontsize)

        # Add legend
        legend_elements = []
        for i, (label, color) in enumerate(zip(labels, colors)):
            legend_elements.append(
                mpatches.Patch(facecolor=color, edgecolor='k', label=label)
            )

        # Reverse to show highest z-order (on top) at top of legend if requested
        if reverse_legend:
            legend_elements = legend_elements[::-1]

        fig.legend(handles=legend_elements, loc='upper right',
                  bbox_to_anchor=(0.98, 0.98), frameon=True)

        # Save plot
        ensure_directory_exists(save_name)
        print(f"\nSaving comparison corner plot to {save_name}")
        plt.savefig(save_name, bbox_inches='tight', dpi=300)
        plt.close()

        return True

    except Exception as e:
        print(f"Failed to create comparison corner plot: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    Main function for creating comparison corner plots.
    """

    # Base path for data
    base_path = "../posteriors/data/"

    # ====== COMPARISON 1: l5000 with different spin priors ======
    print("=" * 60)
    print("COMPARISON 1: l5000 with different spin priors")
    print("=" * 60)

    # Parameters to include in comparison 1
    parameters_1 = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_tilde"
    ]

    filepaths_1 = [
        os.path.join(base_path, "prod_BW_XP_s040_l5000_default.npz"),
        os.path.join(base_path, "prod_BW_XP_s005_l5000_default.npz"),
    ]

    labels_1 = [
        r"$a_i \leq 0.4$",
        r"$a_i \leq 0.05$",
    ]

    colors_1 = [BLUE, ORANGE]

    zorders_1 = [0, 1]  # Low spin prior (chi<0.05) on top

    # Use default ranges
    ranges_1 = {param: DEFAULT_RANGES[param] for param in parameters_1}

    # Use chi<0.05 dataset (index 1) for normalization on all parameters
    dummy_indices_1 = [1] * len(parameters_1)

    success_1 = create_comparison_cornerplot(
        filepaths=filepaths_1,
        parameters=parameters_1,
        labels=labels_1,
        colors=colors_1,
        ranges=ranges_1,
        zorders=zorders_1,
        save_name="./figures/GW_PE/comparison_l5000_spin.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_1
    )

    if success_1:
        print(" Successfully created comparison 1: comparison_l5000_spin.pdf")
    else:
        print(" Failed to create comparison 1")

    # ====== COMPARISON 2: leos with different spin priors ======
    print("\n" + "=" * 60)
    print("COMPARISON 2: leos with different spin priors")
    print("=" * 60)

    # Parameters to include in comparison 2
    parameters_2 = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_tilde"
    ]

    filepaths_2 = [
        os.path.join(base_path, "prod_BW_XP_s040_leos_default_no_zeros.npz"),
        os.path.join(base_path, "prod_BW_XP_s005_leos_default_no_zeros.npz"),
    ]

    labels_2 = [
        r"$a_i \leq 0.4$",
        r"$a_i \leq 0.05$",
    ]

    colors_2 = ["#2596be", RED]

    zorders_2 = [0, 1]  # Low spin prior (chi<0.05) on top

    # Use default ranges but override lambda_tilde for EOS plot
    ranges_2 = {param: DEFAULT_RANGES[param] for param in parameters_2}
    ranges_2["lambda_tilde"] = (0, 1000)  # Tighter range for EOS plot

    # Print Lambda statistics for EOS runs
    print("\nLambda parameter statistics for EOS runs:")
    for i, (filepath, label) in enumerate(zip(filepaths_2, labels_2)):
        data = np.load(filepath)
        print(f"\n  {label}:")

        # Lambda_1
        lambda_1 = data['lambda_1']
        print(f"    Lambda_1:")
        print(f"      Mean: {np.mean(lambda_1):.2f}, Median: {np.median(lambda_1):.2f}, Std: {np.std(lambda_1):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_1, 5):.2f} - {np.percentile(lambda_1, 95):.2f}")

        # Lambda_2
        lambda_2 = data['lambda_2']
        print(f"    Lambda_2:")
        print(f"      Mean: {np.mean(lambda_2):.2f}, Median: {np.median(lambda_2):.2f}, Std: {np.std(lambda_2):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_2, 5):.2f} - {np.percentile(lambda_2, 95):.2f}")

        # Lambda_tilde
        lambda_tilde = data['lambda_tilde']
        print(f"    Lambda_tilde:")
        print(f"      Mean: {np.mean(lambda_tilde):.2f}, Median: {np.median(lambda_tilde):.2f}, Std: {np.std(lambda_tilde):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_tilde, 5):.2f} - {np.percentile(lambda_tilde, 95):.2f}")

    # Use chi<0.05 EOS dataset (index 1) for most parameters, but chi<0.4 (index 0) for lambda_tilde
    # Parameters order: chirp_mass, mass_ratio, chi_eff, lambda_tilde
    dummy_indices_2 = [1, 1, 1, 0]  # Use high spin (chi<0.4) for lambda_tilde normalization

    success_2 = create_comparison_cornerplot(
        filepaths=filepaths_2,
        parameters=parameters_2,
        labels=labels_2,
        colors=colors_2,
        ranges=ranges_2,
        zorders=zorders_2,
        save_name="./figures/GW_PE/comparison_leos_spin.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_2,
        recompute_lambda_tilde=RECOMPUTE_LAMBDA_TILDE
    )

    if success_2:
        print(" Successfully created comparison 2: comparison_leos_spin.pdf")
    else:
        print(" Failed to create comparison 2")

    # ====== COMPARISON 2 DEBUG: leos with component masses and Lambdas ======
    print("\n" + "=" * 60)
    print("COMPARISON 2 DEBUG: leos with component masses and Lambdas")
    print("=" * 60)

    # Parameters to include in comparison 2 debug (component masses and Lambdas only)
    parameters_2_debug = [
        "mass_1_source",
        "mass_2_source",
        "lambda_1",
        "lambda_2"
    ]

    # Use same filepaths and labels as comparison 2
    filepaths_2_debug = filepaths_2
    labels_2_debug = labels_2
    colors_2_debug = colors_2
    zorders_2_debug = zorders_2

    # Use custom ranges based on data (slightly wider than credible intervals)
    ranges_2_debug = {
        "mass_1_source": (1.3, 2.2),
        "mass_2_source": (1.0, 1.6),
        "lambda_1": (0, 700),
        "lambda_2": (0, 2200)
    }

    # Use chi<0.05 EOS dataset (index 1) for mass parameters, but chi<0.4 (index 0) for lambda parameters
    # Parameters order: mass_1_source, mass_2_source, lambda_1, lambda_2
    dummy_indices_2_debug = [1, 1, 0, 0]  # Use high spin for lambda params

    success_2_debug = create_comparison_cornerplot(
        filepaths=filepaths_2_debug,
        parameters=parameters_2_debug,
        labels=labels_2_debug,
        colors=colors_2_debug,
        ranges=ranges_2_debug,
        zorders=zorders_2_debug,
        save_name="./figures/GW_PE/comparison_leos_spin_debug.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_2_debug
    )

    if success_2_debug:
        print("✓ Successfully created comparison 2 debug: comparison_leos_spin_debug.pdf")
    else:
        print("✗ Failed to create comparison 2 debug")

    # ====== COMPARISON 2 DEBUG WITH EOS: leos with EOS parameter ======
    print("\n" + "=" * 60)
    print("COMPARISON 2 DEBUG WITH EOS: leos with EOS parameter")
    print("=" * 60)

    # Parameters to include in comparison 2 debug with EOS (extended version)
    parameters_2_debug_eos = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_tilde",
        "EOS"
    ]

    # Use same filepaths and labels as comparison 2
    filepaths_2_debug_eos = filepaths_2
    labels_2_debug_eos = labels_2
    colors_2_debug_eos = colors_2
    zorders_2_debug_eos = zorders_2

    # Use default ranges but override EOS parameter
    ranges_2_debug_eos = {param: DEFAULT_RANGES.get(param) for param in parameters_2_debug_eos}
    ranges_2_debug_eos["lambda_tilde"] = (0, 1000)  # Same as comparison 2
    ranges_2_debug_eos["EOS"] = (0, 5000)

    # Use chi<0.05 EOS dataset (index 1) for most parameters, but chi<0.4 (index 0) for lambda_tilde and EOS
    # Parameters order: chirp_mass, mass_ratio, chi_eff, lambda_tilde, EOS
    dummy_indices_2_debug_eos = [1, 1, 1, 0, 0]  # Use high spin for lambda_tilde and EOS

    success_2_debug_eos = create_comparison_cornerplot(
        filepaths=filepaths_2_debug_eos,
        parameters=parameters_2_debug_eos,
        labels=labels_2_debug_eos,
        colors=colors_2_debug_eos,
        ranges=ranges_2_debug_eos,
        zorders=zorders_2_debug_eos,
        save_name="./figures/GW_PE/comparison_leos_spin_debug_eos.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_2_debug_eos,
        recompute_lambda_tilde=RECOMPUTE_LAMBDA_TILDE
    )

    if success_2_debug_eos:
        print("✓ Successfully created comparison 2 debug EOS: comparison_leos_spin_debug_eos.pdf")
    else:
        print("✗ Failed to create comparison 2 debug EOS")

    # ====== COMPARISON 2 WITH ZEROS: leos with different spin priors (including zero Lambdas) ======
    print("\n" + "=" * 60)
    print("COMPARISON 2 WITH ZEROS: leos with different spin priors (including zero Lambdas)")
    print("=" * 60)

    # Parameters to include in comparison 2 with zeros
    parameters_2_zeros = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_tilde"
    ]

    filepaths_2_zeros = [
        os.path.join(base_path, "prod_BW_XP_s040_leos_default.npz"),
        os.path.join(base_path, "prod_BW_XP_s005_leos_default.npz"),
    ]

    labels_2_zeros = [
        r"$a_i \leq 0.4$",
        r"$a_i \leq 0.05$",
    ]

    colors_2_zeros = ["#2596be", "#ff642c"]

    zorders_2_zeros = [0, 1]  # Low spin prior (chi<0.05) on top

    # Use default ranges but override lambda_tilde for EOS plot
    ranges_2_zeros = {param: DEFAULT_RANGES[param] for param in parameters_2_zeros}
    ranges_2_zeros["lambda_tilde"] = (0, 1000)  # Tighter range for EOS plot

    # Print Lambda statistics for EOS runs with zeros
    print("\nLambda parameter statistics for EOS runs (with zeros):")
    for i, (filepath, label) in enumerate(zip(filepaths_2_zeros, labels_2_zeros)):
        data = np.load(filepath)
        print(f"\n  {label}:")

        # Lambda_1
        lambda_1 = data['lambda_1']
        print(f"    Lambda_1:")
        print(f"      Mean: {np.mean(lambda_1):.2f}, Median: {np.median(lambda_1):.2f}, Std: {np.std(lambda_1):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_1, 5):.2f} - {np.percentile(lambda_1, 95):.2f}")
        print(f"      Number of zeros: {np.sum(lambda_1 == 0)}")

        # Lambda_2
        lambda_2 = data['lambda_2']
        print(f"    Lambda_2:")
        print(f"      Mean: {np.mean(lambda_2):.2f}, Median: {np.median(lambda_2):.2f}, Std: {np.std(lambda_2):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_2, 5):.2f} - {np.percentile(lambda_2, 95):.2f}")
        print(f"      Number of zeros: {np.sum(lambda_2 == 0)}")

        # Lambda_tilde
        lambda_tilde = data['lambda_tilde']
        print(f"    Lambda_tilde:")
        print(f"      Mean: {np.mean(lambda_tilde):.2f}, Median: {np.median(lambda_tilde):.2f}, Std: {np.std(lambda_tilde):.2f}")
        print(f"      5th-95th percentile: {np.percentile(lambda_tilde, 5):.2f} - {np.percentile(lambda_tilde, 95):.2f}")
        print(f"      Number of zeros: {np.sum(lambda_tilde == 0)}")

    # Use chi<0.05 EOS dataset (index 1) for most parameters, but chi<0.4 (index 0) for lambda_tilde
    # Parameters order: chirp_mass, mass_ratio, chi_eff, lambda_tilde
    dummy_indices_2_zeros = [1, 1, 1, 0]  # Use high spin (chi<0.4) for lambda_tilde normalization

    success_2_zeros = create_comparison_cornerplot(
        filepaths=filepaths_2_zeros,
        parameters=parameters_2_zeros,
        labels=labels_2_zeros,
        colors=colors_2_zeros,
        ranges=ranges_2_zeros,
        zorders=zorders_2_zeros,
        save_name="./figures/GW_PE/comparison_leos_spin_with_zeros.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_2_zeros,
        recompute_lambda_tilde=RECOMPUTE_LAMBDA_TILDE
    )

    if success_2_zeros:
        print("✓ Successfully created comparison 2 with zeros: comparison_leos_spin_with_zeros.pdf")
    else:
        print("✗ Failed to create comparison 2 with zeros")

    # ====== COMPARISON 2 WITH ZEROS DEBUG WITH EOS: leos with EOS parameter (including zeros) ======
    print("\n" + "=" * 60)
    print("COMPARISON 2 WITH ZEROS DEBUG WITH EOS: leos with EOS parameter (including zeros)")
    print("=" * 60)

    # Parameters to include in comparison 2 with zeros debug with EOS
    parameters_2_zeros_debug_eos = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_tilde",
        "EOS"
    ]

    # Use same filepaths and labels as comparison 2 with zeros
    filepaths_2_zeros_debug_eos = filepaths_2_zeros
    labels_2_zeros_debug_eos = labels_2_zeros
    colors_2_zeros_debug_eos = colors_2_zeros
    zorders_2_zeros_debug_eos = zorders_2_zeros

    # Use default ranges but override EOS parameter
    ranges_2_zeros_debug_eos = {param: DEFAULT_RANGES.get(param) for param in parameters_2_zeros_debug_eos}
    ranges_2_zeros_debug_eos["lambda_tilde"] = (0, 1000)  # Same as comparison 2
    ranges_2_zeros_debug_eos["EOS"] = (0, 5000)

    # Use chi<0.05 EOS dataset (index 1) for most parameters, but chi<0.4 (index 0) for lambda_tilde and EOS
    # Parameters order: chirp_mass, mass_ratio, chi_eff, lambda_tilde, EOS
    dummy_indices_2_zeros_debug_eos = [1, 1, 1, 0, 0]  # Use high spin for lambda_tilde and EOS

    success_2_zeros_debug_eos = create_comparison_cornerplot(
        filepaths=filepaths_2_zeros_debug_eos,
        parameters=parameters_2_zeros_debug_eos,
        labels=labels_2_zeros_debug_eos,
        colors=colors_2_zeros_debug_eos,
        ranges=ranges_2_zeros_debug_eos,
        zorders=zorders_2_zeros_debug_eos,
        save_name="./figures/GW_PE/comparison_leos_spin_with_zeros_debug_eos.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_2_zeros_debug_eos,
        recompute_lambda_tilde=RECOMPUTE_LAMBDA_TILDE
    )

    if success_2_zeros_debug_eos:
        print("✓ Successfully created comparison 2 with zeros debug EOS: comparison_leos_spin_with_zeros_debug_eos.pdf")
    else:
        print("✗ Failed to create comparison 2 with zeros debug EOS")


    # ====== COMPARISON 3/4: ET-Triangle or ET-2L vs ET+CE ======
    # Compute injection truth parameters (shared for both ET-Δ and ET-2L comparisons)
    injection_parameters = {"mass_1": 1.5879187040159342,
                            "mass_2": 1.4188967691574992,
                            "geocent_time": 1383609314.0505133,
                            "a_1": 0.0305182034770227,
                            "a_2": 0.028570123024914268,
                            "phi_12": 0.0,
                            "phi_jl": 0.0,
                            "psi": 1.5591681494817768,
                            "theta_jn": 2.5287713998365304,
                            "ra": 0.1778415509774547,
                            "dec": -0.602827165369817,
                            "tilt_1": 0.0,
                            "tilt_2": 0.0,
                            "phase": 3.139490467696903,
                            "luminosity_distance": 168.3222418883087,
                            'lambda_1': 271.02342967819004,
                            'lambda_2': 553.1640516248044
                            }

    chirp_mass = component_masses_to_chirp_mass(injection_parameters['mass_1'], injection_parameters['mass_2'])
    mass_ratio = component_masses_to_mass_ratio(injection_parameters['mass_1'], injection_parameters['mass_2'])
    lambda_tilde = lambda_1_lambda_2_to_lambda_tilde(injection_parameters['lambda_1'], injection_parameters['lambda_2'],
                                                  injection_parameters['mass_1'], injection_parameters['mass_2'])
    injection_parameters['chirp_mass'] = chirp_mass
    injection_parameters['mass_ratio'] = mass_ratio
    injection_parameters['lambda_tilde'] = lambda_tilde
    injection_parameters["reference_frequency"] = 5.0
    injection_parameters = generate_spin_parameters(injection_parameters)
    z = luminosity_distance_to_redshift(injection_parameters['luminosity_distance'])
    injection_parameters['mass_1_source'] = injection_parameters['mass_1'] / (1 + z)
    injection_parameters['mass_2_source'] = injection_parameters['mass_2'] / (1 + z)

    filename = "../figures/EOS_data/jester_GW170817_maxL_EOS.npz"
    eos_data = np.load(filename)
    print(list(eos_data.keys()))
    lambda_1_interp = np.interp(injection_parameters['mass_1_source'], eos_data['masses'], eos_data['Lambdas'])
    lambda_2_interp = np.interp(injection_parameters['mass_2_source'], eos_data['masses'], eos_data['Lambdas'])
    injection_parameters['lambda_1'] = lambda_1_interp
    injection_parameters['lambda_2'] = lambda_2_interp
    injection_parameters['lambda_tilde'] = lambda_1_lambda_2_to_lambda_tilde(lambda_1_interp, lambda_2_interp,
                                                  injection_parameters['mass_1'], injection_parameters['mass_2'])

    # Colors
    ET_COLOR = "#de8f05"
    ET_CE_COLOR = "mediumslateblue"

    # Parameters and ranges (shared)
    parameters_3 = ["chirp_mass", "mass_ratio", "chi_eff", "lambda_tilde"]
    truths_3 = [injection_parameters[param] for param in parameters_3]
    ranges_3 = {
        "chirp_mass": (1.3063+0.1e-5, 1.3063+2.2e-5),
        "mass_ratio": (0.78, 1.0),
        "chi_eff": (0.027, 0.035),
        "lambda_tilde": (250, 450)
    }
    def make_et_comparison(et_npz: str, et_label: str, et_ce_npz: str, et_ce_label: str,
                           save_name: str, dummy_normalization_indices: list,
                           parameters=None, truths=None, ranges=None):
        """Run the ET vs ET+CE comparison corner plot for a given ET/ET+CE pair."""
        if parameters is None:
            parameters = parameters_3
        if truths is None:
            truths = truths_3
        if ranges is None:
            ranges = ranges_3
        print("\n" + "=" * 60)
        print(f"COMPARISON: {et_label} vs {et_ce_label}")
        print("=" * 60)
        success = create_comparison_cornerplot(
            filepaths=[et_npz, et_ce_npz],
            parameters=parameters,
            labels=[et_label, et_ce_label],
            colors=[ET_COLOR, ET_CE_COLOR],
            ranges=ranges,
            zorders=[0, 1],
            save_name=save_name,
            overwrite=True,
            dummy_normalization_indices=dummy_normalization_indices,
            truths=truths,
            reverse_legend=False,
            show_credible_intervals=True,
            credible_interval_formats={"chirp_mass": ".6f"},
            recompute_lambda_tilde=True,
            recompute_chi_eff=True,
        )
        if success:
            print(f" Successfully created: {save_name}")
        else:
            print(f" Failed to create: {save_name}")
        return success

    # Parameters order: chirp_mass, mass_ratio, chi_eff, lambda_tilde
    # Index 0 = ET (no CE), index 1 = ET+CE
    # ET-Triangle vs ET-Triangle+CE:
    #   chirp_mass → ET-Δ (0, broader), mass_ratio → ET-Δ+CE (1), chi_eff → ET-Δ (0), lambda_tilde → ET-Δ+CE (1)
    make_et_comparison(
        et_npz="../referee/3G_reruns/et/outdir/ET_gw231109_injection_alignedspin_result_posterior.npz",
        et_label=r"ET-$\Delta$",
        et_ce_npz="../referee/3G_reruns/et_ce/outdir/ETCE_gw231109_injection_alignedspin_result_posterior.npz",
        et_ce_label=r"ET-$\Delta$+CE",
        save_name="./figures/GW_PE/comparison_new_ET_vs_ET_CE.pdf",
        dummy_normalization_indices=[0, 1, 0, 1],
    )
    # ET-2L vs ET-2L+CE:
    #   chirp_mass → ET-2L (0), mass_ratio → ET-2L+CE (1), chi_eff → ET-2L (0), lambda_tilde → ET-2L+CE (1)
    make_et_comparison(
        et_npz="../referee/3G_reruns/et_2l/outdir/ET2L_gw231109_injection_alignedspin_result_posterior.npz",
        et_label="ET-2L",
        et_ce_npz="../referee/3G_reruns/et_2l_ce/outdir/ET2LCE_gw231109_injection_alignedspin_result_posterior.npz",
        et_ce_label="ET-2L+CE",
        save_name="./figures/GW_PE/comparison_new_ET2L_vs_ET2L_CE.pdf",
        dummy_normalization_indices=[0, 1, 0, 1],
    )

    # Source-frame mass + component Lambda parameters (shared for src comparisons)
    parameters_src = ["mass_1_source", "mass_2_source", "lambda_1", "lambda_2"]
    truths_src = [injection_parameters[p] for p in parameters_src]
    ranges_src = {
        "mass_1_source": (1.4, 1.7),
        "mass_2_source": (1.2, 1.55),
        "lambda_1": (0, 700),
        "lambda_2": (0, 1500),
    }

    # ET-Triangle vs ET-Triangle+CE (source-frame masses + component Lambdas):
    make_et_comparison(
        et_npz="../referee/3G_reruns/et/outdir/ET_gw231109_injection_alignedspin_result_posterior.npz",
        et_label=r"ET-$\Delta$",
        et_ce_npz="../referee/3G_reruns/et_ce/outdir/ETCE_gw231109_injection_alignedspin_result_posterior.npz",
        et_ce_label=r"ET-$\Delta$+CE",
        save_name="./figures/GW_PE/comparison_new_ET_vs_ET_CE_src.pdf",
        dummy_normalization_indices=[1, 1, 1, 1],
        parameters=parameters_src,
        truths=truths_src,
        ranges=ranges_src,
    )
    # ET-2L vs ET-2L+CE (source-frame masses + component Lambdas):
    make_et_comparison(
        et_npz="../referee/3G_reruns/et_2l/outdir/ET2L_gw231109_injection_alignedspin_result_posterior.npz",
        et_label="ET-2L",
        et_ce_npz="../referee/3G_reruns/et_2l_ce/outdir/ET2LCE_gw231109_injection_alignedspin_result_posterior.npz",
        et_ce_label="ET-2L+CE",
        save_name="./figures/GW_PE/comparison_new_ET2L_vs_ET2L_CE_src.pdf",
        dummy_normalization_indices=[1, 1, 1, 1],
        parameters=parameters_src,
        truths=truths_src,
        ranges=ranges_src,
    )

    # ====== COMPARISON 5: Low spin prior with default vs Gaussian chirp mass prior ======
    print("\n" + "=" * 60)
    print("COMPARISON 5: Low spin prior with default vs Gaussian chirp mass prior")
    print("=" * 60)

    # Parameters to include in comparison 5
    parameters_5 = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_1",
        "lambda_2",
        "lambda_tilde"
    ]

    filepaths_5 = [
        os.path.join(base_path, "prod_BW_XP_s005_l5000_default.npz"),
        os.path.join(base_path, "prod_BW_XP_s005_l5000_gaussian.npz"),
    ]

    labels_5 = [
        r"Default",
        r"Gaussian",
    ]

    colors_5 = [ORANGE, BLUE]

    zorders_5 = [0, 1]  # Gaussian on top

    # Use default ranges
    ranges_5 = {param: DEFAULT_RANGES[param] for param in parameters_5}
    ranges_5["lambda_1"] = (0, 5000)
    ranges_5["lambda_2"] = (0, 5000)

    # Use Gaussian dataset (index 1) for normalization on all parameters
    dummy_indices_5 = [1] * len(parameters_5)

    success_5 = create_comparison_cornerplot(
        filepaths=filepaths_5,
        parameters=parameters_5,
        labels=labels_5,
        colors=colors_5,
        ranges=ranges_5,
        zorders=zorders_5,
        save_name="./figures/GW_PE/comparison_s005_l5000_default_vs_gaussian.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_5
    )

    if success_5:
        print("✓ Successfully created comparison 5: comparison_s005_l5000_default_vs_gaussian.pdf")
    else:
        print("✗ Failed to create comparison 5")

    # ====== COMPARISON 6: Low spin prior with default vs double_gaussian chirp mass prior ======
    print("\n" + "=" * 60)
    print("COMPARISON 6: Low spin prior with default vs double_gaussian chirp mass prior")
    print("=" * 60)

    # Parameters to include in comparison 6
    parameters_6 = [
        "chirp_mass",
        "mass_ratio",
        "chi_eff",
        "lambda_1",
        "lambda_2",
        "lambda_tilde"
    ]

    filepaths_6 = [
        os.path.join(base_path, "prod_BW_XP_s005_l5000_default.npz"),
        os.path.join(base_path, "prod_BW_XP_s005_l5000_double_gaussian.npz"),
    ]

    labels_6 = [
        r"Default",
        r"Double Gaussian",
    ]

    colors_6 = [ORANGE, GREEN]

    zorders_6 = [0, 1]  # Double Gaussian on top

    # Use default ranges
    ranges_6 = {param: DEFAULT_RANGES[param] for param in parameters_6}
    ranges_6["lambda_1"] = (0, 5000)
    ranges_6["lambda_2"] = (0, 5000)

    # Use Double Gaussian dataset (index 1) for normalization on all parameters
    dummy_indices_6 = [1] * len(parameters_6)

    success_6 = create_comparison_cornerplot(
        filepaths=filepaths_6,
        parameters=parameters_6,
        labels=labels_6,
        colors=colors_6,
        ranges=ranges_6,
        zorders=zorders_6,
        save_name="./figures/GW_PE/comparison_s005_l5000_default_vs_double_gaussian.pdf",
        overwrite=True,
        dummy_normalization_indices=dummy_indices_6
    )

    if success_6:
        print("✓ Successfully created comparison 6: comparison_s005_l5000_default_vs_double_gaussian.pdf")
    else:
        print("✗ Failed to create comparison 6")


if __name__ == "__main__":
    main()
