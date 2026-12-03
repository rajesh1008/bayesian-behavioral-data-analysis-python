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

def listing_03_07():
    """Chapter 03, Code Listing 7."""
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib.pyplot as plt

    # 1. Define fixed target rate lambda = n * theta = 4.0 and evaluation grid
    lam = 4.0
    n_values = [8, 20, 50, 200, 1000, 10000]
    k_grid = np.arange(0, 40)  # Captures > 99.9999999% of Poisson(4.0) mass

    pois_pmf = stats.poisson.pmf(k_grid, lam)
    pois_p0 = stats.poisson.pmf(0, lam)
    pois_p4 = stats.poisson.pmf(4, lam)
    pois_tail = stats.poisson.sf(7, lam)  # Exact P(X >= 8) = 1 - CDF(7)

    rows = []
    for n in n_values:
        theta = lam / n
        binom_pmf = stats.binom.pmf(k_grid, n, theta)
        max_err = np.max(np.abs(binom_pmf - pois_pmf))
        tvd = 0.5 * np.sum(np.abs(binom_pmf - pois_pmf))
        le_cam_bound = n * (theta ** 2)
        rows.append({
            "n": n,
            "theta": theta,
            "P(X=0)": stats.binom.pmf(0, n, theta),
            "P(X=4)": stats.binom.pmf(4, n, theta),
            "P(X>=8)": stats.binom.sf(7, n, theta),
            "Var_Ratio": 1.0 - theta,
            "Max_PMF_Err": max_err,
            "Exact_TVD": tvd,
            "LeCam_Bound": le_cam_bound,
        })

    rows.append({
        "n": np.inf, "theta": 0.0, "P(X=0)": pois_p0, "P(X=4)": pois_p4,
        "P(X>=8)": pois_tail, "Var_Ratio": 1.0,
        "Max_PMF_Err": 0.0, "Exact_TVD": 0.0, "LeCam_Bound": 0.0,
    })

    df_lab1 = pd.DataFrame(rows)
    print(df_lab1.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # Optional diagnostic log-log plot of TVD convergence (O(1/n) decay)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    finite = df_lab1[np.isfinite(df_lab1["n"])]
    ax.loglog(finite["n"], finite["Exact_TVD"], "o-", label="Exact TVD")
    ax.loglog(finite["n"], finite["LeCam_Bound"], "--s", label=r"Le Cam Upper Bound ($n\theta^2$)")
    ax.set_xlabel("Number of Trials n (with θ = 4/n)")
    ax.set_ylabel("Distribution Error")
    ax.set_title("Binomial-to-Poisson Convergence Rate (λ = 4.0)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    # fig.savefig("lab_03_01_tvd_convergence.png", dpi=150)

def listing_03_08():
    """Chapter 03, Code Listing 8."""
    import numpy as np
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(42)
    n_trials, theta_true = 20, 0.25

    # Exact analytical benchmarks
    exact_mean = n_trials * theta_true
    exact_var = n_trials * theta_true * (1.0 - theta_true)
    exact_sd = np.sqrt(exact_var)
    exact_p_ge7 = stats.binom.sf(6, n_trials, theta_true)  # Exact P(X >= 7)

    mc_rows = []
    for M in [50, 500, 5000, 50000]:
        samples = rng.binomial(n=n_trials, p=theta_true, size=M)
        emp_mean = np.mean(samples)
        emp_var = np.var(samples, ddof=1)
        emp_p_ge7 = np.mean(samples >= 7)
        mcse_mean = exact_sd / np.sqrt(M)
        mcse_p = np.sqrt(exact_p_ge7 * (1.0 - exact_p_ge7) / M)
        mc_rows.append({
            "M": M,
            "Emp_Mean": emp_mean,
            "Mean_Err": abs(emp_mean - exact_mean),
            "MCSE_Mean": mcse_mean,
            "Emp_Var": emp_var,
            "Emp_P(X>=7)": emp_p_ge7,
            "Prob_Err": abs(emp_p_ge7 - exact_p_ge7),
            "MCSE_Prob": mcse_p,
        })

    df_mc = pd.DataFrame(mc_rows)
    print(f"Exact Binomial(20, 0.25): Mean={exact_mean:.4f}, Var={exact_var:.4f}, P(X>=7)={exact_p_ge7:.6f}\n")
    print(df_mc.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    print("\n--- Discrete Boundary Audit for Binomial(n=20, theta=0.25) ---")
    p_ge7_correct_sf = stats.binom.sf(6, n_trials, theta_true)
    p_ge7_correct_cdf = 1.0 - stats.binom.cdf(6, n_trials, theta_true)
    p_ge7_buggy_cdf = 1.0 - stats.binom.cdf(7, n_trials, theta_true)
    p_eq7 = stats.binom.pmf(7, n_trials, theta_true)
    q95 = int(stats.binom.ppf(0.95, n_trials, theta_true))
    print(f"Correct P(X >= 7) via sf(6)       = {p_ge7_correct_sf:.6f}")
    print(f"Correct P(X >= 7) via 1 - cdf(6)  = {p_ge7_correct_cdf:.6f}")
    print(f"BUGGY   1 - cdf(7) [= P(X >= 8)]  = {p_ge7_buggy_cdf:.6f}")
    print(f"Missing boundary mass P(X = 7)    = {p_eq7:.6f}")
    print(f"95th Quantile ppf(0.95)           = {q95}  (CDF({q95-1})={stats.binom.cdf(q95-1, n_trials, theta_true):.4f}, CDF({q95})={stats.binom.cdf(q95, n_trials, theta_true):.4f})")

def listing_03_09():
    """Chapter 03, Code Listing 9."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    J = 5000

    # --- PART A: Bounded 20-Trial Behavioral Models (ALL share true Mean = 10.0) ---
    # 1. Homogeneous Binomial(20, 0.50): exact Bernoulli conditions hold
    y_homog = rng.binomial(n=20, p=0.50, size=J)

    # 2. Mixed-Difficulty Items (TE-3.3): 10 easy (0.90) + 10 hard (0.10)
    y_under = rng.binomial(n=10, p=0.90, size=J) + rng.binomial(n=10, p=0.10, size=J)

    # 3. Heterogeneous Participants (Beta-Binomial): theta_j ~ Beta(2, 2)
    theta_j = rng.beta(a=2.0, b=2.0, size=J)
    y_over = rng.binomial(n=20, p=theta_j)

    # --- PART B: Unbounded Count Models (ALL share true Mean = 1.0) ---
    # 4a. Pure Homogeneous Poisson(lambda = 1.0)
    y_pois = rng.poisson(lam=1.0, size=J)

    # 4b. Zero-Inflated Poisson (TE-3.4): 75% structural zero, 25% Poisson(4.0)
    is_active = rng.binomial(n=1, p=0.25, size=J)
    y_zip = is_active * rng.poisson(lam=4.0, size=J)

    def summarize_bounded(name, y, n=20):
        m = np.mean(y)
        v = np.var(y, ddof=1)
        p_hat = m / n
        bin_var = n * p_hat * (1.0 - p_hat)
        return {
            "Generative_Mechanism": name,
            "Mean": m,
            "Var": v,
            "Ref_Var": bin_var,
            "Dispersion_Ratio": v / bin_var,
            "P(Y>=14)": np.mean(y >= 14),
        }

    df_bounded = pd.DataFrame([
        summarize_bounded("1. Homogeneous Binomial(20, 0.50)", y_homog),
        summarize_bounded("2. Mixed-Difficulty Items (TE-3.3)", y_under),
        summarize_bounded("3. Heterogeneous Subjects Beta(2,2)", y_over),
    ])
    print("--- Bounded Trial Models (n = 20, Target Mean = 10.0) ---")
    print(df_bounded.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    def summarize_counts(name, y):
        m = np.mean(y)
        v = np.var(y, ddof=1)
        return {
            "Generative_Mechanism": name,
            "Mean": m,
            "Var": v,
            "Index_Disp(V/M)": v / m,
            "Zero_Frac": np.mean(y == 0),
            "P(Y>=4)": np.mean(y >= 4),
        }

    df_counts = pd.DataFrame([
        summarize_counts("4a. Pure Poisson(lambda=1.0)", y_pois),
        summarize_counts("4b. Zero-Inflated Poisson (TE-3.4)", y_zip),
    ])
    print("\n--- Unbounded Count Models (Target Mean = 1.0) ---")
    print(df_counts.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

def listing_03_10():
    """Chapter 03, Code Listing 10."""
    import numpy as np
    from scipy import stats

    # Task 1: Exact probability of 3 successes in n=10 trials with theta=0.20
    p_exact_3 = stats.binom.pmf(3, 0.20, 10)
    print("Task 1 P(X = 3):", p_exact_3)

    # Task 2: Exact probability of AT LEAST 4 pauses when lambda = 2.5
    p_at_least_4 = 1 - stats.poisson.cdf(4, 2.5)
    print("Task 2 P(Y >= 4):", p_at_least_4)

    # Task 3: Reproducible simulation of 2000 pauses and equidispersion check
    sim_pauses = np.random.poisson(lam=2.5, size=2000)
    # Simulated mixture: 1000 healthy (lam=1.0) + 1000 clinical (lam=4.0)
    mixed_pauses = np.concatenate([
        np.random.poisson(1.0, 1000),
        np.random.poisson(4.0, 1000),
    ])
    print("Mixed sample mean:", np.mean(mixed_pauses))
    # Student claims: "Since mean is 2.5, variance must also be ~2.5!"
    expected_var = np.mean(mixed_pauses)
    print("Student's assumed variance:", expected_var)

def listing_03_11():
    """Chapter 03, Code Listing 11."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Task 1 (FIXED): Explicit n=10, p=0.20 order
    p_exact_3 = stats.binom.pmf(k=3, n=10, p=0.20)
    print(f"Task 1 P(X = 3)      : {p_exact_3:.6f}")   # 0.201327

    # Task 2 (FIXED): P(Y >= 4) = P(Y > 3) via sf(3)
    p_at_least_4 = stats.poisson.sf(3, mu=2.5)
    print(f"Task 2 P(Y >= 4)     : {p_at_least_4:.6f}") # 0.242424

    # Task 3 (FIXED): Seeded simulation & true empirical dispersion audit
    mixed_pauses = np.concatenate([
        rng.poisson(lam=1.0, size=1000),
        rng.poisson(lam=4.0, size=1000),
    ])
    emp_mean = np.mean(mixed_pauses)
    emp_var = np.var(mixed_pauses, ddof=1)
    disp_index = emp_var / emp_mean
    print(f"Mixed Mean           : {emp_mean:.4f}")     # ~2.50
    print(f"Mixed Empirical Var  : {emp_var:.4f}")      # ~4.75 (NOT 2.50!)
    print(f"Dispersion Index V/M : {disp_index:.4f}")   # ~1.90 -> Overdispersed!

def listing_03_12():
    """Chapter 03, Code Listing 12."""
    import numpy as np
    from scipy import stats

    def preregistered_lapse_audit(trial_matrix, n=100, theta0=0.04):
        """Audit a (J participants x n trials) binary lapse matrix against Binomial(n, theta0)."""
        totals = trial_matrix.sum(axis=1)
        early = trial_matrix[:, : n // 2].sum(axis=1)
        late = trial_matrix[:, n // 2 :].sum(axis=1)

        emp_mean = totals.mean()
        emp_var = totals.var(ddof=1)
        null_var = n * theta0 * (1.0 - theta0)
        disp_ratio = emp_var / null_var

        # 1. Between-subject heterogeneity check (flag if disp_ratio > 1.35)
        # 2. Within-subject fatigue drift check (compare late vs early half)
        # 3. Upper-tail extreme check vs Binomial(100, 0.04) exact sf(7) = 0.0475
        return {
            "mean_lapses": round(float(emp_mean), 3),
            "var_lapses": round(float(emp_var), 3),
            "dispersion_vs_null": round(float(disp_ratio), 3),
            "early_mean": round(float(early.mean()), 3),
            "late_mean": round(float(late.mean()), 3),
            "frac_ge_8": round(float(np.mean(totals >= 8)), 4),
            "null_P_ge_8": round(float(stats.binom.sf(7, n, theta0)), 4),
        }

    # Verify pre-data on M=10,000 simulated null runs (seed=42)
    rng = np.random.default_rng(42)
    sim_null = rng.binomial(1, 0.04, size=(10000, 100))
    print("Null Simulation Audit:", preregistered_lapse_audit(sim_null))

if __name__ == "__main__":
    print("Chapter 03: Discrete Probability Models (Binomial & Poisson) — 12 verified Python listings available.")
    print("Available functions:", ['listing_03_01', 'listing_03_02', 'listing_03_03', 'listing_03_04', 'listing_03_05', 'listing_03_06', 'listing_03_07', 'listing_03_08', 'listing_03_09', 'listing_03_10', 'listing_03_11', 'listing_03_12'])
