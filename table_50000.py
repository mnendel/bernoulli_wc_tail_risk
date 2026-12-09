"""Print the large-portfolio table with Article 153 correlations."""

import numpy as np
from scipy.stats import norm

from compatible_gamma import compatible_gamma
from gaussian_var import portfolio_var, worst_case_var
from wass_dist import wasserstein_gaussian_t


if __name__ == "__main__":
    # Change the inputs here to run a different experiment.
    n = 50_000
    nu = 20
    default_probabilities = [0.0075, 0.01, 0.0125]
    alpha_var = 0.999
    mc_size = 5_000_000
    seed = 45
    batch_size = 100_000

    print(f"n={n:,}, nu={nu}, alpha={alpha_var}")
    print(f"MC pairs per row: {mc_size:,}; base seed: {seed}; batch size: {batch_size:,}")
    print(
        f"{'p':>8} {'R(p)':>10} {'epsilon':>12} {'gamma_star':>12}"
        f" {'Gaussian VaR MC':>18} {'Underestimation (%)':>22}"
    )

    for row_number, p in enumerate(default_probabilities):
        # Base corporate correlation in CRR, Article 153(1)(iii).
        weight = np.expm1(-50 * p) / np.expm1(-50)
        rho = 0.12 * weight + 0.24 * (1 - weight)

        # Use the same correlation in both models and one simulation per row.
        result = wasserstein_gaussian_t(
            n, p, rho, rho, nu, mc_size, seed + row_number, batch_size
        )
        gaussian_cdf = result["gaussian_cdf"]
        epsilon = result["w2"]
        levels = compatible_gamma(gaussian_cdf, p, epsilon)
        var_mc = portfolio_var(gaussian_cdf, alpha_var)
        var_worst = worst_case_var(gaussian_cdf, p, epsilon, alpha_var)

        # Vasicek's large-portfolio approximation, in units of default counts.
        var_vasicek = n * norm.cdf(
            (norm.ppf(p) + np.sqrt(rho) * norm.ppf(alpha_var)) / np.sqrt(1 - rho)
        )

        # The default rows have worst-case VaR=n, giving 100*n/VaR_Vasicek.
        underestimation_ratio = 100 * var_worst / var_vasicek

        print(
            f"{p:8.4f} {rho:10.6f} {epsilon:12.6f} {levels['gamma_star']:12.5f}"
            f" {var_mc:18d} {underestimation_ratio:22.2f}"
        )
