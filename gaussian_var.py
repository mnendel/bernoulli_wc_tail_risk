"""VaR for Gaussian and Student-t portfolios, and worst-case VaR."""

import numpy as np


def portfolio_var(count_cdf, alpha=0.999):
    """Return the lower quantile inf{k: F(k) >= alpha}.

    Pass either result["gaussian_cdf"] or result["student_t_cdf"] from
    wasserstein_gaussian_t. The CDF entries correspond to counts 0, ..., n.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")

    # 'left' implements the lower-quantile convention, including at atoms.
    return int(np.searchsorted(count_cdf, alpha, side="left"))


def worst_case_var(gaussian_cdf, p, epsilon, alpha=0.999):
    """Worst-case VaR with Bernoulli(p) marginals in the normalized W2 ball."""
    gaussian_cdf = np.asarray(gaussian_cdf)
    n = len(gaussian_cdf) - 1
    reference_var = portfolio_var(gaussian_cdf, alpha)
    target_losses = np.arange(1, n + 1)

    # Entry k-1 equals d_alpha(k) = (2/n) sum_{j=0}^{k-1} (F(j)-alpha)_+.
    required_squared_radii = (2 / n) * np.cumsum(
        np.maximum(gaussian_cdf[:-1] - alpha, 0)
    )

    # Both inequalities are strict for the paper's lower-quantile VaR.
    attainable = (
        (target_losses > reference_var)
        & (n * p > target_losses * (1 - alpha))
        & (required_squared_radii < epsilon**2)
    )

    # The original Gaussian law is always admissible, including at radius zero.
    return max(reference_var, int(target_losses[attainable].max(initial=0)))
