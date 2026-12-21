"""
Verify which EOS was injected in the 3G runs, and recover its parameters. Results are saved to verify_injection_eos.npz,
which plot_eos_comparison.py uses to mark the injection. Every check below is an assert: the script stops if one fails.

Background
----------
The injected EOS is only stored as a table (n, p, e and masses, radii, Lambdas) in
    referee/jester_reruns/3G/jester_GW170817_maxL_EOS.npz.
It has no cs2 and no nuclear empirical parameters (NEPs). It was written by figures/get_EOS_and_check_it.py from
jester/outdir_radio/eos_samples.npz, which is not on the laptop.

What is checked, and how
------------------------
1. Provenance. All 3G jester logs load this table, and the bns_mb.py scripts compute the injected Lambdas from it. Despite
   its name, it is NOT an EOS from the GW170817 run: its masses, radii, and Lambdas are identical to those of the sample
   with the highest log_prob of the original run with only heavy pulsars (jester/posterior_samples/radio.npz). This agrees
   with the text of the paper, as does Lambda_1.4 = 399.
2. Join artifact. dp/de of the table equals 1 in a single interval. This is not physical: jester adds the same 1e-6 to p
   and e where the metamodel is joined to the speed-of-sound extension ("to avoid problems with duplicates"). The point
   after the jump is the first of the extension, and its density is nbreak.
3. Parameters. Below nbreak, the table is a noise-free output of the metamodel. According to its log, the original run
   fixed E_sat = -16 MeV and Q_sat = Z_sat = Q_sym = Z_sym = 0, so that E_sym, L_sym, K_sym, and K_sat are the only
   unknowns, for 110 values of p and 110 of e. They follow from a least-squares fit of the metamodel to the table.
   The metamodel was changed later (April/May 2026: proton fraction and density grid), so the fit must use the jester code
   at the time of the run (7 October 2025, 19:42), i.e., commit 74f996e. It is extracted from the git history of the local
   jester repository to a temporary directory; the repository itself is not touched.
   The solution is trusted because (a) it reproduces the table to machine precision, (b) all random starting points that
   reach this precision give the same solution, and (c) the same fit recovers the parameters of mock EOSs for which we
   know the truth. Note that the parameters are nearly degenerate: a fit without the prior bounds can also end at, e.g.,
   E_sym = 32.6, L_sym = 92.4, K_sym = 42.2, K_sat = 47.8 MeV, which deviates from the table by only 3e-6. This is not the
   injected EOS, since K_sat is outside the prior of the original run and the deviation is 1e9 times too large. It does
   show that E_sym, L_sym, K_sym, and K_sat cannot be measured separately from the EOS in practice.
4. Jester versions. The 3G reruns recovered the injection with a later version of the metamodel (commit 19ccec0). The same NEPs
   then give a different EOS: the pressure between 0.8 nsat and nbreak is 7-15% higher than in the injection. The injected
   NEPs are therefore not exactly the `true' ones for the reruns, and one should not expect the posteriors to be centered
   on them. The injected n, p, e, cs2, masses, radii, and Lambdas do not depend on the jester version.

What is not checked: the original eos_samples.npz itself. On 21 December 2026 it was not on the laptop, in the git history,
or on Snellius in the home directory (including the copy of this repository, where outdir_radio only has logs and plots) or
/projects/prjs1678. The search of /scratch-shared/twouters2 timed out before finishing. If the file turns up, the parameters
of sample 3593 should be identical to the ones found here. The injection table on Snellius has the same md5sum as the local
one (9cbd917e5b40cf0c34534c78fab8af70).

Usage:
    python verify_injection_eos.py [path to the jester git repository]
"""

import functools
import glob
import importlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile

import jax
import numpy as np
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
RUNS_3G = os.path.join(REPO, "referee", "jester_reruns", "3G")
TABLE = os.path.join(RUNS_3G, "jester_GW170817_maxL_EOS.npz")
OUTPUT = os.path.join(HERE, "verify_injection_eos.npz")
JESTER_REPO = "/Users/Woute029/Documents/Code/projects/jester_review/jester"
JESTER_COMMIT = "74f996e"  # last commit before the original heavy PSRs run
RERUN_COMMIT = "19ccec0"  # used for the 3G reruns, see their log.out

NSAT = 0.16  # fm^-3
FM3_TO_M3 = 1e45
FIXED = {"E_sat": -16.0, "Q_sat": 0.0, "Z_sat": 0.0, "Q_sym": 0.0, "Z_sym": 0.0}
FITTED = {"E_sym": (28.0, 45.0), "L_sym": (10.0, 200.0), "K_sym": (-400.0, 200.0), "K_sat": (150.0, 300.0)}  # priors
NDAT_METAMODEL = 100
PRECISION = 1e-12  # largest relative deviation in p and e of a fit that reproduces the table exactly


def import_metamodel(jester_repo: str, commit: str, directory: str):
    """The metamodel class of jester at the given commit, extracted to a directory."""
    path = os.path.join(directory, commit)
    archive = subprocess.run(["git", "-C", jester_repo, "archive", commit, "jesterTOV"], check=True,
                             capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(path, filter="data")
    for name in [name for name in sys.modules if name.split(".")[0] == "jesterTOV"]:
        del sys.modules[name]
    sys.path.insert(0, path)
    try:
        is_package = os.path.isdir(os.path.join(path, "jesterTOV", "eos"))
        module = importlib.import_module("jesterTOV.eos.metamodel.base" if is_package else "jesterTOV.eos")
    finally:
        sys.path.remove(path)
    assert os.path.realpath(str(module.__file__)).startswith(os.path.realpath(path)), module.__file__
    return module.MetaModel_EOS_model


def make_metamodel(metamodel_class, nbreak: float):
    """Function from (E_sym, L_sym, K_sym, K_sat) to log(p), log(e) of the metamodel (no crust), and its density grid."""
    model = metamodel_class(nmax_nsat=nbreak / NSAT, ndat=NDAT_METAMODEL, crust_name="DH")

    def evaluate(x):
        output = model.construct_eos({**FIXED, **dict(zip(FITTED, x)), "nbreak": nbreak})
        # The current version returns an object instead of a tuple
        n, p, e = (output.ns, output.ps, output.es) if hasattr(output, "ns") else (output[0], output[1], output[3])
        return n, jax.numpy.log(p), jax.numpy.log(e)

    return jax.jit(evaluate)


@functools.cache
def residual_model(metamodel, size: int):
    """The last `size` values of log(p) and log(e) as a single array, and its Jacobian (cached to compile only once)."""

    def model(x):
        _, log_p, log_e = metamodel(x)
        return jax.numpy.concatenate([log_p[-size:], log_e[-size:]])

    return jax.jit(model), jax.jit(jax.jacfwd(model))


def fit_from_random_starts(metamodel, log_p: np.ndarray, log_e: np.ndarray, rng, n_starts: int):
    """Solutions (and their residuals) that reach machine precision, and the residuals of the other starting points."""
    lower, upper = np.array(list(FITTED.values())).T
    fits = [fit_parameters(metamodel, log_p, log_e, rng.uniform(lower, upper)) for _ in range(n_starts)]
    exact = [(x, residual) for x, residual in fits if residual < PRECISION]
    return exact, [residual for _, residual in fits if residual >= PRECISION]


def fit_parameters(metamodel, log_p: np.ndarray, log_e: np.ndarray, start: np.ndarray):
    """Fit the metamodel to the last len(log_p) points of a table that ends at the last point of the metamodel."""
    model, jacobian = residual_model(metamodel, len(log_p))
    target = np.concatenate([log_p, log_e])
    fit = least_squares(lambda x: np.asarray(model(x)) - target, start, jac=lambda x: np.asarray(jacobian(x)),  # pyright: ignore
                        bounds=np.array(list(FITTED.values())).T, x_scale=[1, 10, 50, 20], xtol=1e-15, ftol=1e-15,
                        gtol=1e-15)
    return fit.x, np.abs(fit.fun).max()


def check_provenance(table) -> None:
    print("1. Provenance")
    logs = glob.glob(os.path.join(RUNS_3G, "*", "outdir", "log.out"))
    for log in logs:
        with open(log) as f:
            assert "Loaded injection EOS from ../jester_GW170817_maxL_EOS.npz" in f.read(), log
    scripts = glob.glob(os.path.join(REPO, "referee", "3G_reruns", "*", "bns_mb.py"))
    for script in scripts:
        with open(script) as f:
            assert "jester_reruns/3G/jester_GW170817_maxL_EOS.npz" in f.read(), script
    assert len(logs) == 6 and len(scripts) == 4
    print(f"   {len(logs)} jester logs and {len(scripts)} injection scripts use the table")

    radio = np.load(os.path.join(REPO, "jester", "posterior_samples", "radio.npz"))
    best = int(np.argmax(radio["log_prob"]))
    for key in ("masses_EOS", "radii_EOS", "Lambdas_EOS"):
        assert np.array_equal(radio[key][best], table[key]), key
    print(f"   identical to sample {best} of the original heavy PSRs run, which has the highest log_prob")
    lambda_14 = np.interp(1.4, table["masses_EOS"], table["Lambdas_EOS"])
    assert round(lambda_14) == 399
    print(f"   Lambda_1.4 = {lambda_14:.1f} (paper: 399), M_TOV = {table['masses_EOS'].max():.2f} Msun")


def find_join(table) -> int:
    """Index of the first point of the speed-of-sound extension."""
    print("2. Join artifact")
    n, p, e = table["n"] / FM3_TO_M3 / NSAT, table["p"], table["e"]
    cs2 = np.diff(p) / np.diff(e)
    jumps = np.where((np.diff(e) < 1e-6 * e[1:]) & (n[1:] > 0.75))[0]
    assert len(jumps) == 1 and np.isclose(cs2[jumps[0]], 1.0, atol=1e-6)
    i = int(jumps[0])
    print(f"   dp/de = {cs2[i]:.6f} between n = {n[i]:.4f} and {n[i + 1]:.4f} nsat, but {cs2[i - 1]:.4f} and "
          f"{cs2[i + 1]:.4f} in the neighboring intervals")
    print(f"   nbreak = {n[i + 1]:.4f} nsat")
    return i + 1


def recover_parameters(metamodel_class, table, join: int) -> np.ndarray:
    print(f"3. Parameters, with jester {JESTER_COMMIT}")
    nbreak = table["n"][join] / FM3_TO_M3
    metamodel = make_metamodel(metamodel_class, nbreak)
    lower, upper = np.array(list(FITTED.values())).T
    rng = np.random.default_rng(0)

    n = np.asarray(metamodel(0.5 * (lower + upper))[0])
    assert len(n) == join and np.allclose(n, table["n"][:join], rtol=1e-12)
    print("   density grid (crust and metamodel) is identical to that of the table")

    # Also use the 10 points that connect the crust to the metamodel, as they depend on the parameters as well
    points = slice(join - NDAT_METAMODEL - 10, join)
    log_p, log_e = np.log(table["p"][points]), np.log(table["e"][points])
    exact, other = fit_from_random_starts(metamodel, log_p, log_e, rng, n_starts=15)
    assert len(exact) >= 3
    solutions = np.array([x for x, _ in exact])
    spread = np.max(np.ptp(solutions, axis=0))
    print(f"   {len(exact)} of 15 random starting points reproduce the table, with largest relative deviation "
          f"{max(residual for _, residual in exact):.1e}; spread of these solutions {spread:.1e} MeV")
    if other:
        print(f"   the other {len(other)} end in a local minimum that does not (smallest deviation {min(other):.1e})")
    assert spread < 1e-6
    assert np.all((solutions[0] > lower) & (solutions[0] < upper)), "outside the prior of the original run"

    errors = []
    for _ in range(5):
        truth = rng.uniform(lower, upper)
        _, mock_p, mock_e = metamodel(truth)
        mocks, _ = fit_from_random_starts(metamodel, np.asarray(mock_p)[points], np.asarray(mock_e)[points], rng, 5)
        assert mocks, truth
        errors += [np.abs(x - truth).max() for x, _ in mocks]
    print(f"   blind test on 5 mock EOSs ({len(errors)} fits that reproduce them): largest error {max(errors):.1e} MeV")
    assert max(errors) < 1e-6
    return solutions[0]


def compare_versions(original, rerun, x: np.ndarray, nbreak: float) -> None:
    print(f"4. Jester {RERUN_COMMIT} (3G reruns) versus {JESTER_COMMIT} (injection), for the same parameters")
    grid = np.linspace(0.8, 0.99 * nbreak / NSAT, 50)
    curves = []
    for metamodel_class in (original, rerun):
        n, log_p, _ = (np.asarray(a) for a in make_metamodel(metamodel_class, nbreak)(x))
        curves.append(np.exp(np.interp(grid, n / FM3_TO_M3 / NSAT, log_p)))
    difference = curves[1] / curves[0] - 1
    print(f"   relative difference in pressure between 0.8 nsat and nbreak: {difference.min():+.1%} to "
          f"{difference.max():+.1%}")


def main(jester_repo: str = JESTER_REPO) -> None:
    table = np.load(TABLE)
    check_provenance(table)
    join = find_join(table)
    nbreak = float(table["n"][join] / FM3_TO_M3)
    with tempfile.TemporaryDirectory() as directory:
        original = import_metamodel(jester_repo, JESTER_COMMIT, directory)
        x = recover_parameters(original, table, join)
        compare_versions(original, import_metamodel(jester_repo, RERUN_COMMIT, directory), x, nbreak)

    parameters = {**FIXED, **dict(zip(FITTED, x)), "nbreak": nbreak / NSAT}
    np.savez(OUTPUT, **{key: np.array(value) for key, value in parameters.items()})  # pyright: ignore
    print("\nInjected parameters (MeV; nbreak in nsat)")
    for key, value in parameters.items():
        print(f"   {key:6s} = {value:.4f}" + ("   (fixed in the original run)" if key in FIXED else ""))
    print(f"All checks passed. Saved {OUTPUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
