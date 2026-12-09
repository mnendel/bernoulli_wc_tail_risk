"""Compatible confidence levels, rounded upward to five decimal places."""

import numpy as np


def compatible_gamma(gaussian_cdf, p, epsilon):
    """Return gamma_hidden and gamma_star for a normalized W2 radius."""
    if not 0 < p < 1:
        raise ValueError("p must be strictly between 0 and 1.")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative.")

    # Remove F(n)=1: only F(0), ..., F(n-1) enter the distance formulas.
    cdf = np.asarray(gaussian_cdf)[:-1]
    n = len(cdf)

    # Section 5.2: 2(1-gamma)(1-p) <= epsilon**2, with gamma >= 1-p.
    gamma_hidden = max(1 - p, 1 - epsilon**2 / (2 * (1 - p)))

    # Invert (2/n) sum_k (F(k)-gamma)_+ <= epsilon**2 explicitly.
    number_of_terms = np.arange(1, n + 1)
    sums_of_largest = np.cumsum(cdf[::-1])
    gamma_star = max(
        1 - p,
        float(np.max((sums_of_largest - n * epsilon**2 / 2) / number_of_terms)),
    )

    # VaR needs the next grid point even if its boundary is already on the grid.
    gamma_hidden = float(np.ceil(gamma_hidden * 100_000) / 100_000)
    gamma_star = float((np.floor(gamma_star * 100_000) + 1) / 100_000)
    if max(gamma_hidden, gamma_star) >= 1:
        raise ValueError("No compatible five-decimal confidence level below 1.")

    return {"gamma_hidden": gamma_hidden, "gamma_star": gamma_star}
