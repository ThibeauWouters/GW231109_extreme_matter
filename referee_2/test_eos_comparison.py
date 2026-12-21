"""Check the JSD of plot_eos_comparison.py against analytic values."""

import numpy as np

from plot_eos_comparison import INJECTION_FILE, jsd_bits, load_injection, load_injection_parameters, sound_speed


def test_jsd_known_values():
    one = np.ones(4)
    low, high = np.full(4, 0.25), np.full(4, 0.75)
    half = np.array([0.25, 0.25, 0.75, 0.75])
    assert np.isclose(jsd_bits(low, one, low, one, (0.0, 1.0), bins=2), 0.0)
    assert np.isclose(jsd_bits(low, one, high, one, (0.0, 1.0), bins=2), 1.0)  # disjoint: 1 bit, not ln(2)
    # (1, 0) against (1/2, 1/2): 1 - 3/4 log2(4/3) - ... = 0.311278 bits
    assert np.isclose(jsd_bits(low, one, half, one, (0.0, 1.0), bins=2), 0.3112781)
    # Weights: all the weight on the low samples of `half` gives (1, 0) again
    assert np.isclose(jsd_bits(half, np.array([1.0, 1.0, 0.0, 0.0]), half, one, (0.0, 1.0), bins=2), 0.3112781)


def test_jsd_flat_against_triangular():
    # p = 1, q = 2x on [0, 1], by direct numerical integration
    x = (np.arange(200_000) + 0.5) / 200_000
    p, q = np.ones_like(x), 2 * x
    m = 0.5 * (p + q)
    expected = 0.5 * np.mean(p * np.log2(p / m)) + 0.5 * np.mean(q * np.log2(q / m))
    rng = np.random.default_rng(0)
    flat, triangular = rng.uniform(size=1_000_000), np.sqrt(rng.uniform(size=1_000_000))
    one = np.ones(1_000_000)
    assert np.isclose(jsd_bits(flat, one, triangular, one, limits=(0.0, 1.0)), expected, atol=2e-3)


def test_sound_speed_from_table():
    # cs2 = dp/de of posterior samples must match the cs2 saved by jester
    import h5py

    from plot_eos_posteriors import CS2_GRID, FM3_TO_M3, NSAT, RUN_DIR
    with h5py.File(f"{RUN_DIR}/3G/et_2l_ce/outdir/results.h5") as f:
        n, p, e, cs2 = (np.asarray(f[f"posterior/derived_eos/{key}"])[:200] for key in ("n", "p", "e", "cs2"))
    n = n / FM3_TO_M3 / NSAT
    errors = [np.abs(sound_speed(*eos[:3]) - np.interp(CS2_GRID, eos[0], eos[3])) for eos in zip(n, p, e, cs2)]
    assert np.median(errors) < 1e-3 and np.quantile(errors, 0.99) < 0.02


def test_injection_is_the_eos_of_the_paper_without_join_artifact():
    data = np.load(INJECTION_FILE)
    assert abs(np.interp(1.4, data["masses_EOS"], data["Lambdas_EOS"]) - 399) < 0.51  # value quoted in the paper
    cs2 = load_injection()
    # The raw table has dp/de = 1 at 1.46 nsat, where the metamodel and the extension are joined
    assert np.all(cs2 > 0) and np.max(np.abs(np.diff(cs2))) < 0.05


def test_injected_parameters():
    # Found with an independent prototype of the fit in verify_injection_eos.py
    expected = {"E_sym": 43.66969, "L_sym": 104.97352, "K_sym": -181.05770, "K_sat": 171.58706, "nbreak": 1.4621655,
                "Q_sat": 0.0, "Z_sat": 0.0, "Q_sym": 0.0, "Z_sym": 0.0}
    parameters = load_injection_parameters()
    assert parameters.keys() == expected.keys()
    for key, value in expected.items():
        assert abs(parameters[key] - value) < 1e-4, key
