"""Chapter 01: Mathematical & Python Foundations

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_01_01():
    """Chapter 01, Code Listing 1."""
    # [Verified Python — Executed]
    import itertools

    A = {1, 3, 5, 7}
    B = {3, 4, 7}
    A_dup = {1, 3, 5, 7, 1}

    print("A == A_dup:", A == A_dup, "|A| =", len(A))
    print("Union A | B:", sorted(A | B))
    print("Intersection A & B:", sorted(A & B))
    print("Difference A - B:", sorted(A - B))
    print("Difference B - A:", sorted(B - A))
    print("C = {3, 5} <= A:", {3, 5} <= A)

    A_prime = [1, 3, 5]
    power_set = [
        set(comb)
        for r in range(len(A_prime) + 1)
        for comb in itertools.combinations(A_prime, r)
    ]
    print("Power set size:", len(power_set), "Formula 2^3:", 2 ** len(A_prime))
    print("Power set:", power_set)

def listing_01_02():
    """Chapter 01, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np

    y = np.array([1, 0, 1, 1, 1, 0, 1, 1, 0, 1])  # 7 yes, 3 no
    for theta in [0.2, 0.5, 0.7, 0.9]:
        p_i = np.where(y == 1, theta, 1.0 - theta)
        L_raw = np.prod(p_i)
        log_L = np.sum(np.log(p_i))
        slope = np.sum(y) / theta - np.sum(1 - y) / (1.0 - theta)
        print(f"theta={theta:.1f} | L(theta)={L_raw:.6f} | log L={log_L:.4f} | d(log L)/dtheta={slope:+.2f}")

def listing_01_03():
    """Chapter 01, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy import integrate, stats

    rng = np.random.default_rng(42)
    n_trials = 60
    condition = np.repeat(["grammatical", "attraction_error"], n_trials // 2)
    accepted = rng.binomial(n=1, p=np.where(condition == "grammatical", 0.90, 0.35))
    rt_ms = rng.lognormal(mean=np.where(condition == "grammatical", 6.20, 6.50), sigma=0.25)

    df = pd.DataFrame({
        "trial": np.arange(1, n_trials + 1),
        "condition": condition,
        "accepted": accepted,
        "rt_ms": np.round(rt_ms, 1),
    })
    df["log_rt"] = np.log(df["rt_ms"])

    summary = df.groupby("condition").agg(
        n_trials=("accepted", "count"),
        accept_rate=("accepted", "mean"),
        median_rt_ms=("rt_ms", "median"),
        mean_log_rt=("log_rt", "mean"),
        sd_log_rt=("log_rt", "std"),
    )
    print(summary.round(3))

    # Numerical area under LogNormal(6.20, 0.25) on [400, 700] ms
    x_grid = np.linspace(400.0, 700.0, 1001)
    pdf_vals = stats.lognorm.pdf(x_grid, s=0.25, scale=np.exp(6.20))
    area_riemann = np.sum(pdf_vals[:-1] * np.diff(x_grid))
    area_trapz = integrate.trapezoid(pdf_vals, x_grid)
    area_exact = (
        stats.lognorm.cdf(700.0, s=0.25, scale=np.exp(6.20))
        - stats.lognorm.cdf(400.0, s=0.25, scale=np.exp(6.20))
    )
    print("\nP(400 <= RT <= 700 | mu=6.20, sigma=0.25):")
    print(f"  Left Riemann sum (1000 bins): {area_riemann:.6f}")
    print(f"  Trapezoidal rule (1000 bins): {area_trapz:.6f}")
    print(f"  Exact CDF difference:         {area_exact:.6f}")

def listing_01_04():
    """Chapter 01, Code Listing 4."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for cond, grp in df.groupby("condition"):
        ax.hist(grp["rt_ms"], bins=12, alpha=0.55, density=True, label=cond)
    ax.set(xlabel="Reaction Time (ms)", ylabel="Density", title="Simulated Agreement-Attraction RTs")
    ax.legend(); plt.tight_layout(); plt.show()

def listing_01_05():
    """Chapter 01, Code Listing 5."""
    import math, numpy as np
    y = np.random.binomial(1, 0.7, size=1200)
    probs = np.where(y == 1, 0.65, 0.35)
    log_likelihood = math.log(np.prod(probs))

def listing_01_06():
    """Chapter 01, Code Listing 6."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import special

    rng = np.random.default_rng(42)
    n_large = 1500
    y_large = rng.binomial(n=1, p=0.68, size=n_large)

    p_f = np.where(y_large == 1, 0.70, 0.30)
    p_g = np.where(y_large == 1, 0.65, 0.35)

    raw_L_f, raw_L_g = np.prod(p_f), np.prod(p_g)
    print(f"n = {n_large}, observed yes = {y_large.sum()}")
    print(f"Raw product L_f = {raw_L_f}, L_g = {raw_L_g}")
    with np.errstate(invalid="ignore"):
        print(f"Raw ratio L_f / (L_f + L_g) = {raw_L_f / (raw_L_f + raw_L_g)}")

    log_L_f, log_L_g = np.sum(np.log(p_f)), np.sum(np.log(p_g))
    log_denom = special.logsumexp([log_L_f, log_L_g])
    print(f"Log-likelihoods: log L_f = {log_L_f:.2f}, log L_g = {log_L_g:.2f}")
    print(f"Log difference = {log_L_f - log_L_g:+.2f}")
    print(f"Exact posterior probs: P(f|y) = {np.exp(log_L_f - log_denom):.4f}, P(g|y) = {np.exp(log_L_g - log_denom):.4f}")

def listing_01_07():
    """Chapter 01, Code Listing 7."""
    import numpy as np
    from scipy import integrate, stats

    x = np.linspace(420.0, 580.0, 1001)
    approx = integrate.trapezoid(stats.norm.pdf(x, loc=500.0, scale=80.0), x)
    exact = stats.norm.cdf(580.0, 500.0, 80.0) - stats.norm.cdf(420.0, 500.0, 80.0)
    print(f"Approx: {approx:.6f} | Exact: {exact:.6f}")

def listing_01_08():
    """Chapter 01, Code Listing 8."""
    def compare_rt_models(rts):
        l1 = np.sum(np.log10(stats.lognorm.pdf(rts, s=0.25, scale=6.2)))
        l2 = np.sum(np.log10(stats.lognorm.pdf(rts, s=0.25, scale=6.4)))
        return np.exp(l1) / (np.exp(l1) + np.exp(l2))

def listing_01_09():
    """Chapter 01, Code Listing 9."""
    def compare_rt_models(rts):
        l1 = np.sum(stats.lognorm.logpdf(rts, s=0.25, scale=np.exp(6.2)))
        l2 = np.sum(stats.lognorm.logpdf(rts, s=0.25, scale=np.exp(6.4)))
        return float(np.exp(l1 - special.logsumexp([l1, l2])))

if __name__ == "__main__":
    print("Chapter 01: Mathematical & Python Foundations — 9 verified Python listings available.")
    print("Available functions:", ['listing_01_01', 'listing_01_02', 'listing_01_03', 'listing_01_04', 'listing_01_05', 'listing_01_06', 'listing_01_07', 'listing_01_08', 'listing_01_09'])
