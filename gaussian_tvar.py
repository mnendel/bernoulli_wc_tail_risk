"""TVaR for Gaussian and Student-t portfolios, and worst-case TVaR."""

import numpy as np

from gaussian_var import portfolio_var


def portfolio_tvar(count_cdf, alpha=0.99):
    """Return TVaR from either portfolio's count CDF, including atoms.

    Pass result["gaussian_cdf"] or result["student_t_cdf"] from
    wasserstein_gaussian_t. If v is the lower alpha-quantile, then
    TVaR = v + sum_{k=v}^{n-1} (1-F(k)) / (1-alpha).
    """
    quantile = portfolio_var(count_cdf, alpha)

    # Sum survival probabilities; this accounts for the atom at the quantile.
    expected_excess = np.sum(1 - np.asarray(count_cdf)[quantile:-1])
    return float(quantile + expected_excess / (1 - alpha))


def worst_case_tvar(gaussian_cdf, p, epsilon, alpha=0.99):
    """Worst-case TVaR with Bernoulli(p) marginals in the normalized W2 ball."""
    n = len(gaussian_cdf) - 1
    reference_tvar = portfolio_tvar(gaussian_cdf, alpha)

    # This is the sum of the n marginal Bernoulli TVaRs.
    unrestricted_tvar = n * min(p / (1 - alpha), 1)

    # The risk increases linearly in epsilon squared until the marginal bound.
    return min(
        unrestricted_tvar,
        reference_tvar + n * epsilon**2 / (2 * (1 - alpha)),
    )
