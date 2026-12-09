# Hidden Dependence and Aggregate Tail Risk

Python code for the credit-portfolio examples in [*Hidden Dependence and Aggregate Tail Risk*](https://arxiv.org/abs/2606.30193), by Corrado De Vecchi, Max Nendel, and Steven Vanduffel.

## Requirements

Use Python 3.11 or later. NumPy and SciPy are the only dependencies.

```bash
python -m pip install -r requirements.txt
```

## Run the tables

From the project directory, run:

```bash
python table_500.py
python table_50000.py
```

The tables are printed directly in the terminal. Change the parameters at the beginning of each script's `if __name__ == "__main__":` block.

The Gaussian reference portfolio corresponds to the random vector `Y` and the Student-t alternative to the random vector `X` in the paper. Both have Bernoulli marginals with default probability `p`. Each default produces one unit of loss.

| Script | Default inputs | Printed tables |
| --- | --- | --- |
| `table_500.py` | 500 customers, `p=0.01`, both correlations `0.1`, `nu=3,5,10,20` | Radius and compatible levels; Gaussian, Student-t and worst-case TVaR; Gaussian, Student-t and worst-case VaR. |
| `table_50000.py` | 50,000 customers, `p=0.0075,0.01,0.0125`, correlation `R(p)` from CRR (Regulation (EU) No 575/2013), Article 153(1)(iii), p. 97, `nu=20` | Default probability, correlation, radius, `gamma_star`, Gaussian Monte Carlo VaR and underestimation ratio according to Vasicek. |

The confidence levels are `alpha_var=0.999` and `alpha_tvar=0.99`. The radius is always the normalized Wasserstein-2 distance from the Gaussian portfolio to the Student-t alternative.

## Routines

| File | Functions |
| --- | --- |
| `wass_dist.py` | `wasserstein_gaussian_t`: jointly simulates both default counts and returns the distances and empirical distributions. |
| `gaussian_var.py` | `portfolio_var`: VaR of either portfolio; `worst_case_var`: worst-case VaR over the ball with fixed Bernoulli marginals. |
| `gaussian_tvar.py` | `portfolio_tvar`: TVaR of either portfolio; `worst_case_tvar`: worst-case TVaR over the same ball. |
| `compatible_gamma.py` | `compatible_gamma`: returns `gamma_hidden` and `gamma_star`, rounded upward to five decimal places. |

## Reproducibility

Each row uses one joint simulation, reused for all its calculations. The row seed is `seed + row_number`, starting at row zero. Keep the simulation size, seed, batch size and dependency versions fixed to reproduce the output. The Gaussian estimates can differ slightly across rows because for each `nu` a different seed is used for the joint simulations.

The formulas are exact for the population distributions. Substituting empirical CDFs gives Monte Carlo estimates: in particular, the empirical mean need not equal `n*p` exactly.

## References

- De Vecchi, C., Nendel, M., and Vanduffel, S. (2026). [*Hidden Dependence and Aggregate Tail Risk*](https://arxiv.org/abs/2606.30193).
- European Parliament and Council (2013). [Regulation (EU) No 575/2013](https://www.legislation.gov.uk/eur/2013/575/pdfs/eur_20130575_adopted_en.pdf).
- Vasicek, O. A. (2002). *The distribution of loan portfolio value*. Risk, 15(12), 160–162.
