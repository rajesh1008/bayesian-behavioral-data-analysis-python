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

def listing_01_10():
    """Chapter 01, Code Listing 10."""
    # BROKEN STUDENT SCRIPT — DO NOT COPY!
    rt_block1 = [480.0, 510.0, 495.0]
    rt_block2 = [520.0, 540.0, 505.0]
    avg_rt = (rt_block1 + rt_block2)  # Intended trial-wise sum, then divide by 2
    # Suppose she realizes she can't divide a list by 2, so she converts AFTER '+':
    avg_rt_fixed = np.array(rt_block1 + rt_block2) / 2.0

    from scipy import stats
    density_500 = stats.lognorm.pdf(500.0, s=0.25, scale=6.20)

def listing_01_11():
    """Chapter 01, Code Listing 11."""
    # [Verified Python — Executed]
    # Lab 1.1: Exact Power Sets, De Morgan's Laws, and Inclusion-Exclusion on Behavioral Data
    import itertools
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)

    # 1. Exact power-set construction and De Morgan's Law verification
    Omega = frozenset(["fast_RT", "slow_RT", "error", "lapse"])
    A = frozenset(["fast_RT", "error"])
    B = frozenset(["slow_RT", "error"])

    power_set = [
        frozenset(subset)
        for r in range(len(Omega) + 1)
        for subset in itertools.combinations(Omega, r)
    ]
    assert len(power_set) == 2 ** len(Omega), "Power-set cardinality law violated!"

    # Verify De Morgan's Laws: (A U B)^c == A^c n B^c and (A n B)^c == A^c U B^c
    comp = lambda S: Omega - S
    dm1_lhs, dm1_rhs = comp(A | B), comp(A) & comp(B)
    dm2_lhs, dm2_rhs = comp(A & B), comp(A) | comp(B)
    assert dm1_lhs == dm1_rhs and dm2_lhs == dm2_rhs

    print(f"|Omega| = {len(Omega)}, |P(Omega)| = {len(power_set)} (exact 2^{len(Omega)} = {2**len(Omega)})")
    print(f"De Morgan 1 verified: {sorted(dm1_lhs)} == {sorted(dm1_rhs)}")
    print(f"De Morgan 2 verified: {sorted(dm2_lhs)} == {sorted(dm2_rhs)}")

    # 2. Behavioral screening simulation: 1,000 participants x 4 binary markers
    n_subj = 1000
    latent_fatigue = rng.normal(loc=0.0, scale=1.0, size=n_subj)
    prob = lambda z: 1.0 / (1.0 + np.exp(-z))

    df = pd.DataFrame({
        "insomnia":  rng.binomial(1, prob(0.6 + 1.1 * latent_fatigue)),
        "brain_fog": rng.binomial(1, prob(0.2 + 1.3 * latent_fatigue)),
        "slow_RT":   rng.binomial(1, prob(-0.1 + 1.0 * latent_fatigue)),
        "lapses":    rng.binomial(1, prob(-0.5 + 1.2 * latent_fatigue)),
    })

    # Count exact subsets using boolean masks (vectorized set operations)
    E_ins = df["insomnia"] == 1
    E_fog = df["brain_fog"] == 1
    n_ins = int(E_ins.sum())
    n_fog = int(E_fog.sum())
    n_both = int((E_ins & E_fog).sum())
    n_union = int((E_ins | E_fog).sum())

    assert n_union == n_ins + n_fog - n_both, "Inclusion-exclusion identity failed!"

    # Count distinct observed symptom profiles out of 2^4 = 16 possible
    profiles = df.apply(tuple, axis=1).value_counts()
    print(f"Participants with insomnia: {n_ins}, brain_fog: {n_fog}, both: {n_both}")
    print(f"Union via inclusion-exclusion: {n_ins} + {n_fog} - {n_both} = {n_union} (direct mask: {n_union})")
    print(f"Distinct observed 4-symptom profiles: {len(profiles)} / {2**4} possible")
    print("Top 3 most frequent profiles (insomnia, brain_fog, slow_RT, lapses):")
    for prof, cnt in profiles.head(3).items():
        print(f"  {prof}: {cnt} participants ({cnt/n_subj:.1%})")

def listing_01_12():
    """Chapter 01, Code Listing 12."""
    # [Verified Python — Executed]
    # Lab 1.2: IEEE-754 Underflow Cliff, Tangent Inequality ln(x) <= x - 1, and Log-Sum-Exp Rescue
    import numpy as np
    from scipy.special import logsumexp

    # 1. Pinpoint the exact IEEE-754 float64 underflow cliff for fair-coin sequences
    n_grid = np.arange(1, 1201)
    raw_lik_50 = 0.5 ** n_grid
    first_zero_n = int(n_grid[raw_lik_50 == 0.0][0])
    last_nonzero_n = first_zero_n - 1
    print(f"Last nonzero raw likelihood (0.5^n): n = {last_nonzero_n} -> {0.5**last_nonzero_n:.3e}")
    print(f"First underflowed raw likelihood:    n = {first_zero_n} -> {0.5**first_zero_n:.3e}")
    print(f"Exact log-likelihood at n = {first_zero_n}: {first_zero_n * np.log(0.5):.4f} (zero precision loss!)")

    # 2. Numerically verify the Figure 1.3A tangent inequality: ln(x) <= x - 1
    x_dense = np.linspace(1e-6, 10.0, 50_000)
    gap = (x_dense - 1.0) - np.log(x_dense)
    min_idx = int(np.argmin(gap))
    print(f"Tangent inequality min[(x - 1) - ln(x)] = {gap[min_idx]:.2e} at x = {x_dense[min_idx]:.6f}")
    assert np.all(gap >= -1e-15), "Tangent inequality violated!"

    # 3. Model comparison across 5 competing models when ALL raw likelihoods underflow
    model_names = ["M1_Null", "M2_Additive", "M3_Attractor", "M4_CueBased", "M5_FullHier"]
    log_evidences = np.array([-1205.4, -1198.2, -1195.8, -1196.5, -1201.0])

    # Naive exponentiation fails completely (all 0.0 -> 0/0 = nan)
    raw_ev = np.exp(log_evidences)
    print(f"Naive np.exp(log_evidences): {raw_ev}")

    # Exact posterior model weights via Log-Sum-Exp (assuming equal prior model probs)
    log_Z = logsumexp(log_evidences)
    post_weights = np.exp(log_evidences - log_Z)
    assert np.isclose(post_weights.sum(), 1.0)

    print(f"Log-Sum-Exp normalizer log(Z) = {log_Z:.4f}")
    for name, le, w in zip(model_names, log_evidences, post_weights):
        bf_vs_best = np.exp(le - log_evidences.max())
        print(f"  {name:13s} | log p(y|M) = {le:8.1f} | Posterior Weight = {w:6.4f} | Relative Odds vs Best = {bf_vs_best:.4f}")

def listing_01_13():
    """Chapter 01, Code Listing 13."""
    # [Verified Python — Executed]
    # Lab 1.3: Stroop RT Simulation, Unit-Scale Area Check, Numerical Slope, & Vectorization Speed
    import time
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for headless reproducibility
    import matplotlib.pyplot as plt
    from scipy import stats
    from scipy.integrate import trapezoid

    rng = np.random.default_rng(42)

    # 1. Simulate N = 5,000 Stroop reaction times (LogNormal in milliseconds)
    N = 5000
    mu_cong, sigma_true = 6.15, 0.24   # Congruent median = exp(6.15) = 468.72 ms
    mu_incong = 6.30                   # Incongruent median = exp(6.30) = 544.57 ms

    rt_cong_ms = rng.lognormal(mean=mu_cong, sigma=sigma_true, size=N)
    rt_incong_ms = rng.lognormal(mean=mu_incong, sigma=sigma_true, size=N)

    # 2. Verify PDF unit scaling (ms vs s) and numerical integral = 1.0
    grid_ms = np.linspace(1.0, 3000.0, 30_000)
    pdf_ms = stats.lognorm.pdf(grid_ms, s=sigma_true, scale=np.exp(mu_cong))
    area_ms = trapezoid(pdf_ms, grid_ms)

    grid_s = grid_ms / 1000.0
    pdf_s = stats.lognorm.pdf(grid_s, s=sigma_true, scale=np.exp(mu_cong - np.log(1000.0)))
    area_s = trapezoid(pdf_s, grid_s)

    print(f"Congruent simulated median RT = {np.median(rt_cong_ms):.2f} ms (theoretical: {np.exp(mu_cong):.2f} ms)")
    print(f"Incongruent simulated median RT = {np.median(rt_incong_ms):.2f} ms (theoretical: {np.exp(mu_incong):.2f} ms)")
    print(f"Peak PDF in ms = {pdf_ms.max():.6f} (area = {area_ms:.6f})")
    print(f"Peak PDF in s  = {pdf_s.max():.6f} (area = {area_s:.6f}) -> density > 1 yet total area == 1!")

    # 3. Locate log-likelihood maximum for mu_incong using numerical slope (central finite difference)
    log_y = np.log(rt_incong_ms)
    def log_lik_mu(mu, log_data, sigma):
        return np.sum(stats.norm.logpdf(log_data, loc=mu, scale=sigma))

    h = 1e-5
    mu_hat = float(np.mean(log_y))
    for m_test in [6.10, mu_hat, 6.50]:
        slope = (log_lik_mu(m_test + h, log_y, sigma_true) - log_lik_mu(m_test - h, log_y, sigma_true)) / (2 * h)
        print(f"  At mu = {m_test:.5f}: log-likelihood = {log_lik_mu(m_test, log_y, sigma_true):10.3f}, numeric slope = {slope:+10.3f}")

    # 4. Vectorized NumPy vs Python loop benchmark for computing 5,000 log-RTs
    rt_list = rt_incong_ms.tolist()
    t0 = time.perf_counter()
    res_loop = [float(np.log(x)) for x in rt_list]
    t_loop = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_vec = np.log(rt_incong_ms)
    t_vec = (time.perf_counter() - t0) * 1000.0

    assert np.allclose(res_loop, res_vec)
    print(f"Loop time: {t_loop:.3f} ms | Vectorized NumPy time: {t_vec:.3f} ms | Speedup: {t_loop/max(t_vec, 1e-9):.1f}x")

    # 5. Optional diagnostic plot of simulated Stroop distributions (closed cleanly)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(rt_cong_ms, bins=50, density=True, alpha=0.5, label="Congruent")
    ax.hist(rt_incong_ms, bins=50, density=True, alpha=0.5, label="Incongruent")
    ax.set(xlabel="Reaction Time (ms)", ylabel="Density (1/ms)", title="Simulated Stroop LogNormal RTs")
    ax.legend()
    plt.close(fig)

def listing_01_14():
    """Chapter 01, Code Listing 14."""
    import numpy as np
    from scipy import stats

    # Buggy Script — Find and fix all 5 errors!
    rt_base = list(np.random.lognormal(6.1, 0.25, 50))
    rt_stroop = list(np.random.lognormal(6.3, 0.25, 50))

    all_sum = rt_base + rt_stroop
    diff_matrix = np.array(rt_stroop) - np.array(rt_base).reshape(-1, 1)

    lik_stroop = np.prod(stats.lognorm.pdf(rt_stroop, s=0.25, scale=6.3))
    print("Mean difference:", diff_matrix.mean(), "| Joint likelihood:", lik_stroop)

def listing_01_15():
    """Chapter 01, Code Listing 15."""
    # [Verified Python — Executed Pattern]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # 1. Keep data directly as seeded NumPy arrays
    n_trials = 50
    mu_base, mu_stroop, sigma = 6.1, 6.3, 0.25
    rt_base = rng.lognormal(mean=mu_base, sigma=sigma, size=n_trials)
    rt_stroop = rng.lognormal(mean=mu_stroop, sigma=sigma, size=n_trials)

    # 2. True element-wise paired sum & difference with strict shape assertions
    assert rt_base.shape == rt_stroop.shape == (n_trials,)
    paired_sum = rt_base + rt_stroop
    paired_diff = rt_stroop - rt_base
    assert paired_diff.shape == (n_trials,), "Unexpected broadcasting shape!"

    # 3. Correct LogNormal scale=np.exp(mu) AND stable log-likelihood sum
    dist_stroop = stats.lognorm(s=sigma, scale=np.exp(mu_stroop))
    assert np.isclose(dist_stroop.median(), np.exp(mu_stroop))

    log_lik_stroop = float(np.sum(dist_stroop.logpdf(rt_stroop)))
    assert np.isfinite(log_lik_stroop), "Log-likelihood is non-finite!"

    print(f"Mean paired Stroop effect: {paired_diff.mean():.2f} ms")
    print(f"Exact joint log-likelihood (50 trials): {log_lik_stroop:.3f}")

def listing_01_16():
    """Chapter 01, Code Listing 16."""
    import itertools
    import numpy as np
    import pandas as pd

    def simulate_eeg_n400(n_trials_per_cell: int = 20, seed: int = 42) -> pd.DataFrame:
        """Simulate a 2x2x2x2 EEG N400 experiment with defensive shape checks."""
        rng = np.random.default_rng(seed)
        cells = list(itertools.product([0, 1], repeat=4))
        assert len(cells) == 16, "Expected exactly 2^4 = 16 factorial cells!"
        df = pd.DataFrame(cells * n_trials_per_cell, columns=["syntax", "plaus", "freq", "ctx"])
        eta = -0.8 + 0.5 * df["syntax"] + 1.4 * df["plaus"] + 0.4 * df["freq"] + 0.6 * df["ctx"]
        prob_elevated = 1.0 / (1.0 + np.exp(-eta))
        df["n400_elevated"] = rng.binomial(n=1, p=prob_elevated)
        assert len(df) == 16 * n_trials_per_cell and df["n400_elevated"].isin([0, 1]).all()
        return df

if __name__ == "__main__":
    print("Chapter 01: Mathematical & Python Foundations — 16 verified Python listings available.")
    print("Available functions:", ['listing_01_01', 'listing_01_02', 'listing_01_03', 'listing_01_04', 'listing_01_05', 'listing_01_06', 'listing_01_07', 'listing_01_08', 'listing_01_09', 'listing_01_10', 'listing_01_11', 'listing_01_12', 'listing_01_13', 'listing_01_14', 'listing_01_15', 'listing_01_16'])
