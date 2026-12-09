"""Print the radius, TVaR and VaR tables for 500 customers."""

from compatible_gamma import compatible_gamma
from gaussian_tvar import portfolio_tvar, worst_case_tvar
from gaussian_var import portfolio_var, worst_case_var
from wass_dist import wasserstein_gaussian_t


if __name__ == "__main__":
    # Change the inputs here to run a different experiment.
    n = 500
    p = 0.01
    rho_Y = 0.10
    rho_X = 0.10
    degrees_of_freedom = [3, 5, 10, 20]
    alpha_var = 0.999
    alpha_tvar = 0.99
    mc_size = 5_000_000
    seed = 45
    batch_size = 100_000

    rows = []
    for row_number, nu in enumerate(degrees_of_freedom):
        # One joint simulation supplies the distance and both count CDFs.
        result = wasserstein_gaussian_t(
            n, p, rho_Y, rho_X, nu, mc_size, seed + row_number, batch_size
        )
        gaussian_cdf = result["gaussian_cdf"]
        student_t_cdf = result["student_t_cdf"]
        epsilon = result["w2"]
        levels = compatible_gamma(gaussian_cdf, p, epsilon)

        # Reuse both distributions; no further Monte Carlo simulation is needed.
        rows.append({
            "nu": nu,
            "epsilon": epsilon,
            **levels,
            "tvar_gaussian": portfolio_tvar(gaussian_cdf, alpha_tvar),
            "tvar_student": portfolio_tvar(student_t_cdf, alpha_tvar),
            "tvar_worst": worst_case_tvar(gaussian_cdf, p, epsilon, alpha_tvar),
            "var_gaussian": portfolio_var(gaussian_cdf, alpha_var),
            "var_student": portfolio_var(student_t_cdf, alpha_var),
            "var_worst": worst_case_var(gaussian_cdf, p, epsilon, alpha_var),
        })

    print(f"n={n}, p={p}, rho_Y={rho_Y}, rho_X={rho_X}")
    print(f"MC pairs per row: {mc_size:,}; base seed: {seed}; batch size: {batch_size:,}")

    print("\nWasserstein radius and compatible confidence levels")
    print(f"{'nu':>4} {'W2 radius':>12} {'gamma_star':>12} {'gamma_hidden':>14}")
    for row in rows:
        print(
            f"{row['nu']:4d} {row['epsilon']:12.6f}"
            f" {row['gamma_star']:12.5f} {row['gamma_hidden']:14.5f}"
        )

    print(f"\nTVaR at alpha={alpha_tvar}")
    print(f"{'nu':>4} {'Gaussian TVaR':>16} {'Student-t TVaR':>16} {'Worst-case TVaR':>18}")
    for row in rows:
        print(
            f"{row['nu']:4d} {row['tvar_gaussian']:16.4f}"
            f" {row['tvar_student']:16.4f} {row['tvar_worst']:18.4f}"
        )

    print(f"\nVaR at alpha={alpha_var}")
    print(f"{'nu':>4} {'Gaussian VaR':>16} {'Student-t VaR':>16} {'Worst-case VaR':>18}")
    for row in rows:
        print(
            f"{row['nu']:4d} {row['var_gaussian']:16d}"
            f" {row['var_student']:16d} {row['var_worst']:18d}"
        )
