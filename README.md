# Option Pricing Numerical Methods

A modular computational framework for analytic, stochastic, and numerical option pricing methods, with emphasis on model validation, convergence analysis, and implied volatility structure.

The repository develops pricing and sensitivity calculations under the Black–Scholes framework using:
- analytic closed-form solutions,
- Monte Carlo simulation,
- finite-difference methods,
- implied volatility inversion,
- and empirical volatility surface construction from market option data.

The project is structured as a numerical methods and validation study rather than a production trading system, with focus placed on convergence behavior, estimator stability, and quantitative consistency across multiple pricing approaches.

---

## Features

### Analytic Black–Scholes Pricing
- European call and put pricing
- Closed-form Greeks
- Put–call parity verification
- Price and sensitivity surface visualization

### Numerical Greeks and Validation
- Central finite-difference Delta and Gamma estimation
- Volatility-direction Vega estimation
- Convergence studies against analytic benchmarks
- Maximum absolute deviation diagnostics

### Monte Carlo Simulation
- Geometric Brownian motion path generation
- Risk-neutral option pricing
- Pathwise convergence analysis
- Empirical recovery of drift and volatility
- Finite-difference Monte Carlo Greek estimation
- Error scaling with simulation count

### Finite-Difference PDE Methods
- Crank–Nicolson option pricing solver
- Sparse matrix implementation
- Boundary-conditioned pricing grids
- Time-stepping evolution of option surfaces

### Implied Volatility and Surface Construction
- Black–Scholes implied volatility inversion via Brent root finding
- Liquidity-aware filtering of option chain data
- Empirical implied volatility skew analysis
- Realized vs implied volatility comparison
- Interpolated implied volatility surface visualization

---

## Example Results

### Monte Carlo Convergence Toward Analytic Black–Scholes Pricing

![Monte Carlo Convergence](figures/mc_convergence.png)

Monte Carlo European call prices converge toward analytic Black–Scholes values as simulation count increases, illustrating stochastic estimator stabilization and reduction of sampling noise.

---

### Implied Volatility Skew Structure

![Implied Volatility Skews](figures/iv_skews.png)

Empirical SPY implied volatility skews across maturities. Shorter maturities exhibit steeper downside skew and elevated implied volatility for lower strikes, consistent with well-known equity index option market structure.

---

### Interpolated Implied Volatility Surface

![Implied Volatility Surface](figures/iv_surface.png)

Interpolated implied volatility surface constructed from filtered SPY option chain data using Black–Scholes implied volatility inversion and SciPy interpolation methods.

---

## Repository Structure

```text
option-pricing-numerical-methods/
│
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
│
├── notebooks/
│   ├── _setup.py
│   ├── 01_black_scholes_baseline.ipynb
│   ├── 02_monte_carlo_validation.ipynb
│   └── 03_implied_volatility.ipynb
│
├── src/
│   └── option_pricing/
│        ├── __init__.py
│        ├── black_scholes.py
│        ├── greeks.py
│        ├── payoffs.py
│        ├── pde.py
│        └── monte_carlo.py
│
└── figures/
     ├── iv_skews.png
     ├── iv_surface.png
     └── mc_convergence.png
```

### `src/option_pricing/`

Core pricing and numerical implementations:
- Black–Scholes analytic pricing
- Greeks and finite-difference sensitivity estimation
- Monte Carlo simulation infrastructure
- Finite-difference PDE solvers
- Standard option payoff utilities

### `notebooks/`

Validation and analysis workflows:
- `01_black_scholes_baseline.ipynb`
  - Analytic pricing validation
  - Put–call parity verification
  - Numerical Greek convergence studies

- `02_monte_carlo_validation.ipynb`
  - Geometric Brownian motion simulation
  - Monte Carlo pricing convergence
  - Finite-difference MC Greeks (common random numbers)
  - Sampling-noise analysis

- `03_implied_volatility.ipynb`
  - Market option chain acquisition
  - Implied volatility inversion
  - Liquidity-aware filtering
  - Empirical volatility skew analysis
  - Interpolated implied volatility surface construction

---

## Numerical Methods

### Black–Scholes Framework

Under the Black–Scholes model, the underlying asset follows geometric Brownian motion,

$$
dS_t = rS_tdt + \sigma S_t dW_t,
$$

with constant volatility and risk-free rate.

Closed-form solutions serve as analytic baselines for:
- pricing validation,
- finite-difference sensitivity studies,
- and Monte Carlo convergence analysis.

---

### Monte Carlo Pricing

Option prices are estimated through discounted terminal payoffs under simulated risk-neutral trajectories.

Numerical experiments examine:
- estimator convergence,
- finite-sample fluctuations,
- and stability of sensitivity estimates.

The repository includes reusable stochastic path-generation infrastructure for geometric Brownian motion under configurable volatility and drift parameters.

---

### Finite-Difference PDE Methods

The repository includes a Crank–Nicolson finite-difference solver for European option pricing under the Black–Scholes PDE.

The implementation uses:
- sparse matrix operators,
- iterative backward time stepping,
- and explicit boundary conditions

to study numerical convergence and pricing-surface evolution.

---

### Implied Volatility Inversion

Implied volatility is computed numerically by solving

$$
C_{BS}(\sigma) = C_{\text{market}}
$$

using Brent root finding over bounded volatility intervals.

Raw option chain data is filtered using:
- minimum open interest,
- relative bid/ask spread thresholds,
- minimum extrinsic value,
- and restricted moneyness ranges

to reduce instability from illiquid or poorly conditioned contracts.

The resulting implied volatility curves exhibit:
- persistent downside skew,
- maturity-dependent flattening,
- and implied volatility levels exceeding realized volatility estimates,
consistent with empirical equity index option market structure.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Acouvertier/option-pricing-numerical-methods.git
cd option-pricing-numerical-methods
```

Install the package together with the extra dependencies the notebooks use (pandas, yfinance, Jupyter):

```bash
pip install -e ".[notebooks]"
```

To install only the core library (numpy, scipy, matplotlib):

```bash
pip install -e .
```

Alternatively, `pip install -r requirements.txt` installs all dependencies without installing the package. The notebooks add `src/` to the import path through `notebooks/_setup.py`, so they run either way.

---

## Current Scope

Current implementations focus on:
- European options,
- Black–Scholes dynamics,
- finite-difference validation,
- Monte Carlo simulation,
- and empirical implied volatility analysis.

The repository emphasizes:
- transparency of numerical methods,
- convergence behavior,
- and reproducible computational workflows.

---

## Planned Extensions

Planned future additions include:
- Heston stochastic volatility modeling
- Implied volatility surface calibration
- Local volatility methods
- Variance reduction techniques
- Surface arbitrage diagnostics
- Historical surface evolution analysis
- Additional PDE schemes and stability studies

---

## Disclaimer

This repository is intended for educational, numerical-methods, and research purposes. The implementations are designed to study pricing behavior, convergence properties, and volatility structure rather than to serve as production trading or risk-management infrastructure.