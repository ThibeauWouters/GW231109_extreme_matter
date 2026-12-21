"""Check the prior samples of plot_cornerplots_with_prior.py against independent expectations."""

import numpy as np
from bilby.core.prior import PriorDict
from bilby.gw.conversion import luminosity_distance_to_redshift
from scipy.stats import ks_2samp

from plot_cornerplots_with_prior import EOS_DIR, fast_redshift, lambdas_from_eos, load_eos_set, sample_prior


def test_lambdas_match_direct_file_interpolation():
    masses, Lambdas, weights = load_eos_set()
    assert len(masses) == len(weights) == 4145
    index, m1, m2 = np.array([4144, 0, 4144, 2000]), np.array([1.5, 1.6, 5.0, 1.4]), np.array([1.2, 1.1, 1.3, 1.4])
    lambda_1, lambda_2 = lambdas_from_eos(index, m1, m2, masses, Lambdas)
    for i, a, b, l1, l2 in zip(index, m1, m2, lambda_1, lambda_2):
        _, m, lam = np.loadtxt(f"{EOS_DIR}/MRL_sorted/{i + 1}.dat", usecols=[0, 1, 2]).T
        assert np.isclose(l1, np.interp(a, m, lam) if a <= m.max() else 0)
        assert np.isclose(l2, np.interp(b, m, lam))
    assert lambda_1[2] == 0


def test_prior_matches_bilby_prior_file_of_the_run():
    for a_max, run in [(0.05, "s005"), (0.4, "s040")]:
        ours = sample_prior(a_max, eos=False, n=20000)
        ref = PriorDict(f"{EOS_DIR}/prod_BW_XP_{run}_leos_default/online.prior").sample(20000)
        q = ref["mass_ratio"]
        ref["chi_eff"] = (ref["a_1"] * np.cos(ref["tilt_1"]) + q * ref["a_2"] * np.cos(ref["tilt_2"])) / (1 + q)
        for key in ("chirp_mass", "mass_ratio", "chi_eff"):
            assert ks_2samp(ours[key], ref[key]).pvalue > 1e-3, key


def test_eos_prior_is_physical():
    prior = sample_prior(0.05, eos=True, n=20000)
    masses, _, _ = load_eos_set()
    assert np.all(prior["lambda_1"] > 0) and np.all(prior["lambda_1"] <= prior["lambda_2"])
    assert prior["mass_1_source"].max() <= max(m.max() for m in masses)


def test_fast_redshift_matches_exact():
    distance = np.random.default_rng(0).uniform(1, 1000, size=300)
    assert np.allclose(fast_redshift(distance), luminosity_distance_to_redshift(distance), rtol=0, atol=1e-6)
