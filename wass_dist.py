"""Estimate Wasserstein distances for exchangeable Bernoulli portfolios.

Y uses a Gaussian copula with parameter rho_Y; X uses a Student-t copula
with parameter rho_X and nu degrees of freedom. Both have default probability p.
"""

import numpy as np
from scipy.stats import norm, t


def wasserstein_gaussian_t(
    n,
    p,
    rho_Y,
    rho_X,
    nu,
    mc_size=1_000_000,
    seed=45,
    batch_size=100_000,
):
    """Return distance estimates and both empirical count distributions.

    Parameters
    ----------
    n : int
        Number of customers, with one unit of loss per default.
    p : float
        Common marginal default probability, strictly between zero and one.
    rho_Y, rho_X : float
        Gaussian and Student-t copula parameters, respectively, in [0, 1).
        For nu <= 2, rho_X is a copula parameter, not a Pearson correlation
        of Student-t latent variables, whose variances do not exist.
    nu : float
        Positive number of degrees of freedom of the Student-t copula.
    mc_size : int
        Number of jointly simulated portfolio pairs.
    seed : int
        Seed for NumPy's random number generator.
    batch_size : int
        Number of portfolio pairs processed at once.

    Returns
    -------
    dict
        ``w1`` and ``w2`` are estimates of the normalized Wasserstein distances;
        here ``w2**2 == w1`` up to rounding. The ``gaussian_pmf``,
        ``student_t_pmf``, ``gaussian_cdf`` and ``student_t_cdf`` arrays contain
        probabilities for counts 0, ..., n. The two ``*_default_probability``
        entries are the simulated mean default rates. 
    """
    # Check the model parameters and the sizes used to allocate arrays.
    for name, value in (("n", n), ("mc_size", mc_size), ("batch_size", batch_size)):
        if not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1.")
    if not (0 <= rho_Y < 1 and 0 <= rho_X < 1):
        raise ValueError("rho_Y and rho_X must lie in [0, 1).")
    if not 0 < nu < np.inf:
        raise ValueError("nu must be positive and finite.")

    # Setting the random number generator.
    rng = np.random.default_rng(seed)

    # These thresholds and factor loadings are constant across all simulations.
    gaussian_threshold = norm.ppf(p)
    student_t_quantile = t.ppf(p, df=nu)
    gaussian_loading = np.sqrt(rho_Y)
    student_t_loading = np.sqrt(rho_X)
    gaussian_residual_scale = np.sqrt(1 - rho_Y)
    student_t_residual_scale = np.sqrt(1 - rho_X)

    # Entry k counts how often exactly k of the n customers defaulted.
    gaussian_frequencies = np.zeros(n + 1, dtype=np.int64)
    student_t_frequencies = np.zeros(n + 1, dtype=np.int64)

    for start in range(0, mc_size, batch_size):
        end = min(start + batch_size, mc_size)
        current_batch_size = end - start

        # Draw the shared Gaussian factor R and the independent chi-square S.
        common_factor = rng.standard_normal(current_batch_size)
        chi_square_scale = np.sqrt(rng.chisquare(nu, current_batch_size) / nu)

        # Conditional default probabilities P_Y and P_X from the remark.
        gaussian_probability = norm.cdf(
            (gaussian_threshold - gaussian_loading * common_factor)
            / gaussian_residual_scale
        )
        student_t_probability = norm.cdf(
            (student_t_quantile * chi_square_scale
             - student_t_loading * common_factor)
            / student_t_residual_scale
        )

        # D_both counts customers defaulting in both models.
        both_probability = np.minimum(gaussian_probability, student_t_probability)
        defaults_both = rng.binomial(n, both_probability)

        # Among the remaining customers, D_one counts defaults in only one model.
        # The guarded division also covers probabilities rounded to exactly one.
        one_probability = np.divide(
            np.abs(student_t_probability - gaussian_probability),
            1 - both_probability,
            out=np.zeros(current_batch_size),
            where=both_probability < 1,
        )
        one_probability = np.clip(one_probability, 0, 1)
        defaults_one = rng.binomial(n - defaults_both, one_probability)

        # All additional defaults belong to the model with the larger probability.
        gaussian_counts = defaults_both + defaults_one * (
            gaussian_probability > student_t_probability
        )
        student_t_counts = defaults_both + defaults_one * (
            student_t_probability > gaussian_probability
        )

        # Retain the two histograms; the individual counts can be discarded.
        gaussian_frequencies += np.bincount(gaussian_counts, minlength=n + 1)
        student_t_frequencies += np.bincount(student_t_counts, minlength=n + 1)

    # Divide cumulative integer counts only once to obtain the empirical CDFs.
    gaussian_pmf = gaussian_frequencies / mc_size
    student_t_pmf = student_t_frequencies / mc_size
    gaussian_cdf = np.cumsum(gaussian_frequencies) / mc_size
    student_t_cdf = np.cumsum(student_t_frequencies) / mc_size

    # The k=n term is zero, so only entries 0, ..., n-1 are needed.
    w1 = float(np.abs(student_t_cdf[:-1] - gaussian_cdf[:-1]).sum() / n)
    w2 = float(np.sqrt(w1))

    default_fractions = np.arange(n + 1) / n
    return {
        "w1": w1,
        "w2": w2,
        "gaussian_pmf": gaussian_pmf,
        "student_t_pmf": student_t_pmf,
        "gaussian_cdf": gaussian_cdf,
        "student_t_cdf": student_t_cdf,
        "gaussian_default_probability": float(default_fractions @ gaussian_pmf),
        "student_t_default_probability": float(default_fractions @ student_t_pmf),
    }


if __name__ == "__main__":
    result = wasserstein_gaussian_t(
        n=500, p=0.01, rho_Y=0.1, rho_X=0.1, nu=20,
        mc_size=1_000_000, seed=45, batch_size=100_000,
    )
    print(f"Estimated W1: {result['w1']:.8f}")
    print(f"Estimated W2: {result['w2']:.8f}")
    print(f"Gaussian mean default rate: {result['gaussian_default_probability']:.6f}")
    print(f"Student-t mean default rate: {result['student_t_default_probability']:.6f}")
