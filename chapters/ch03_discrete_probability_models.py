"""Chapter 03: Discrete Probability Models (Binomial & Poisson)

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_03_01():
    """Chapter 03, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    n_trials, theta = 50, 0.90

    # Single run vs. five runs (stochastic variability around E[X] = 45)
    print("1 simulated session:", stats.binom.rvs(n=n_trials, p=theta, size=1, random_state=rng))
    print("5 simulated sessions:", stats.binom.rvs(n=n_trials, p=theta, size=5, random_state=rng))

    # 10,000 simulated sessions: Monte Carlo vs. exact analytical formulas
    x_sim = stats.binom.rvs(n=n_trials, p=theta, size=10_000, random_state=np.random.default_rng(42))
    print(f"\nSimulated  -> mean = {x_sim.mean():.3f}, sd = {x_sim.std(ddof=1):.3f}")
    print(f"Analytical -> mean = {n_trials * theta:.3f}, sd = {np.sqrt(n_trials * theta * (1 - theta)):.3f}")

    # Exact PMF, CDF, Survival Function (SF), and 95% outcome range (PPF)
    print(f"\nP(X = 45)  -> exact: {stats.binom.pmf(45, n_trials, theta):.4f} | sim: {(x_sim == 45).mean():.4f}")
    print(f"P(X <= 40) -> exact: {stats.binom.cdf(40, n_trials, theta):.4f} | sim: {(x_sim <= 40).mean():.4f}")
    print(f"P(X >= 48) -> exact: {stats.binom.sf(47, n_trials, theta):.4f} | sim: {(x_sim >= 48).mean():.4f}")
    ci_95 = stats.binom.ppf([0.025, 0.975], n=n_trials, p=theta)
    print(f"Central 95% outcome range (PPF): [{int(ci_95[0])}, {int(ci_95[1])}] correct words")

def listing_03_02():
    """Chapter 03, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    lam = 3.0
    print(f"P(X = 0)  = {stats.poisson.pmf(0, mu=lam):.6f}")
    print(f"P(X = 2)  = {stats.poisson.pmf(2, mu=lam):.6f}  (tied mode at lambda - 1)")
    print(f"P(X = 3)  = {stats.poisson.pmf(3, mu=lam):.6f}  (tied mode at lambda)")
    print(f"P(X = 10) = {stats.poisson.pmf(10, mu=lam):.6f}")
    print(f"P(X >= 5) = {stats.poisson.sf(4, mu=lam):.6f}")
    print(f"95th / 99th percentiles: {stats.poisson.ppf([0.95, 0.99], mu=lam)}")

    acc_sim = stats.poisson.rvs(mu=lam, size=10_000, random_state=np.random.default_rng(42))
    print(f"\n10,000-day sim -> mean = {acc_sim.mean():.3f}, var = {acc_sim.var(ddof=1):.3f}")
    print(f"Simulated P(X = 0) = {(acc_sim == 0).mean():.4f} | P(X >= 5) = {(acc_sim >= 5).mean():.4f}")

def listing_03_03():
    """Chapter 03, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Benchmark Binomial(100, 0.75) variance = 18.75
    var_binom = 100 * 0.75 * 0.25
    thetas_fatigue = np.linspace(0.95, 0.55, 100)
    var_fatigue = np.sum(thetas_fatigue * (1 - thetas_fatigue))

    theta_subj = rng.choice([0.55, 0.95], size=10_000)
    scores_het = stats.binom.rvs(n=100, p=theta_subj, random_state=rng)

    print(f"Benchmark Binomial(100, 0.75) var  = {var_binom:.2f}")
    print(f"Within-subject fatigue drift var   = {var_fatigue:.2f}  (UNDERdispersed)")
    print(f"Between-subject heterogeneity var  = {scores_het.var(ddof=1):.2f} (OVERdispersed)")

    # Overdispersed Kanpur days (75% lambda=1.5, 25% lambda=7.5 -> mean=3.0)
    rng_od = np.random.default_rng(42)
    lam_day = np.where(rng_od.binomial(1, 0.25, size=10_000) == 1, 7.5, 1.5)
    daily_counts = stats.poisson.rvs(mu=lam_day, random_state=rng_od)
    print(f"\nMixed Kanpur -> mean={daily_counts.mean():.3f}, var={daily_counts.var(ddof=1):.3f}, ratio={daily_counts.var(ddof=1)/daily_counts.mean():.2f}")
    print(f"P(X >= 8) -> Mixed: {(daily_counts >= 8).mean():.4f} vs Pure Poisson(3): {stats.poisson.sf(7, 3.0):.4f}")

def listing_03_04():
    """Chapter 03, Code Listing 4."""
    import numpy as np
    from scipy import stats

    # Buggy code — DO NOT RUN AS IS
    sims = stats.binom.rvs(n=5000, p=0.80, size=50)
    p_mid = stats.binom.cdf(45, n=50, p=0.80) - stats.binom.cdf(35, n=50, p=0.80)
    p_high = stats.binom.sf(45, n=50, p=0.80)

def listing_03_05():
    """Chapter 03, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    sims = stats.binom.rvs(n=50, p=0.80, size=5_000, random_state=rng)
    p_mid = stats.binom.cdf(45, n=50, p=0.80) - stats.binom.cdf(34, n=50, p=0.80)
    p_high = stats.binom.sf(44, n=50, p=0.80)
    print(f"Sim mean = {sims.mean():.2f}, P(35 <= X <= 45) = {p_mid:.4f}, P(X >= 45) = {p_high:.4f}")

def listing_03_06():
    """Chapter 03, Code Listing 6."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    lam, x = 4.0, np.arange(0, 21)
    pois_pmf = stats.poisson.pmf(x, mu=lam)

    for n in [10, 50, 1_000]:
        theta = lam / n
        max_diff = np.max(np.abs(stats.binom.pmf(x, n=n, p=theta) - pois_pmf))
        print(f"n = {n:4d}, theta = {theta:.4f} -> max |Binom - Pois| = {max_diff:.6f}")

if __name__ == "__main__":
    print("Chapter 03: Discrete Probability Models (Binomial & Poisson) — 6 verified Python listings available.")
    print("Available functions:", ['listing_03_01', 'listing_03_02', 'listing_03_03', 'listing_03_04', 'listing_03_05', 'listing_03_06'])
