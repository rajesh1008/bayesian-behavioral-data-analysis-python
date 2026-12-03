"""Chapter 04: Continuous Probability Models (Normal, LogNormal, Beta)

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_04_01():
    """Chapter 04, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    mu, sigma = 300.0, 50.0
    for n_strips in [10, 100, 1000]:
        edges = np.linspace(200.0, 400.0, n_strips + 1)
        dx = edges[1] - edges[0]
        mids = 0.5 * (edges[:-1] + edges[1:])
        area = np.sum(stats.norm.pdf(mids, loc=mu, scale=sigma) * dx)
        print(f"N = {n_strips:4d} (dx={dx:5.2f} ms) -> Riemann Area = {area:.6f}")

    exact = stats.norm.cdf(400.0, loc=mu, scale=sigma) - stats.norm.cdf(200.0, loc=mu, scale=sigma)
    print(f"Exact CDF F(400) - F(200)          = {exact:.6f}")

def listing_04_02():
    """Chapter 04, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    for name, mu, sd in [("P1", 0.0, 0.5), ("P2", 0.0, 1.5), ("P3", -2.0, 1.5)]:
        d = stats.norm(loc=mu, scale=sd)
        print(f"{name} Normal({mu:4.1f}, {sd}): P(|X|<=0.5)={d.cdf(0.5)-d.cdf(-0.5):.4f}, P(0.5<X<=1.5)={d.cdf(1.5)-d.cdf(0.5):.4f}")

    rt = stats.norm(loc=300.0, scale=50.0)
    print(f"\nNormal(300, 50): pdf(300)={rt.pdf(300):.6f}, pdf(400)={rt.pdf(400):.6f}")
    print(f"P(300 < RT <= 400) = {rt.cdf(400) - rt.cdf(300):.4f}")
    print(f"Exact 95% quantiles = {np.round(rt.ppf([0.025, 0.975]), 4)} ms")

    rng = np.random.default_rng(42)
    sim = rt.rvs(size=10_000, random_state=rng)
    print(f"10,000 draws -> mean={sim.mean():.2f}, sd={sim.std(ddof=1):.2f}")

def listing_04_03():
    """Chapter 04, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    mu_ln, sigma_ln = 5.8, 0.38
    ln_dist = stats.lognorm(s=sigma_ln, scale=np.exp(mu_ln))

    print(f"LogNormal(5.8, 0.38) -> Mode={np.exp(mu_ln-sigma_ln**2):.1f}, Median={np.exp(mu_ln):.1f}, Mean={np.exp(mu_ln+0.5*sigma_ln**2):.1f}, SD={ln_dist.std():.1f} ms")
    print(f"95% interval         -> {np.round(ln_dist.ppf([0.025, 0.975]), 1)} ms | P(RT>800)={1-ln_dist.cdf(800):.4f}")

    norm_fit = stats.norm(loc=352.0, scale=140.0)
    print(f"Normal(352, 140)     -> P(RT<0)={norm_fit.cdf(0):.4f} (impossible!) | P(RT>800)={1-norm_fit.cdf(800):.4f}")

    rng = np.random.default_rng(42)
    sim_rts = ln_dist.rvs(size=500, random_state=rng)
    log_rts = np.log(sim_rts)
    print(f"500 Simon RTs        -> min={sim_rts.min():.1f}, median={np.median(sim_rts):.1f}, mean={sim_rts.mean():.1f}, max={sim_rts.max():.1f} ms")
    print(f"log(RT) recovery     -> mean={log_rts.mean():.3f} (5.8), sd={log_rts.std(ddof=1):.3f} (0.38)")

def listing_04_04():
    """Chapter 04, Code Listing 4."""
    # [Verified Python — Executed]
    from scipy import stats

    for a, b in [(1, 1), (2, 2), (6, 4), (20, 20), (9, 1)]:
        bd = stats.beta(a, b)
        lo, hi = bd.ppf([0.025, 0.975])
        print(f"Beta({a:2d}, {b:2d}) | mean={bd.mean():.3f} | sd={bd.std():.3f} | pdf(0.5)={bd.pdf(0.5):.3f} | 95%=[{lo:.3f}, {hi:.3f}]")

    print(f"Beta(9, 1) P(theta>=0.8) = {1-stats.beta(9,1).cdf(0.8):.4f} | Beta(6, 4) P(0.4<=theta<=0.8) = {stats.beta(6,4).cdf(0.8)-stats.beta(6,4).cdf(0.4):.4f}")

    # Careful: SciPy uniform takes loc=lower, scale=(upper - lower)!
    u = stats.uniform(loc=2.0, scale=5.0 - 2.0)
    print(f"Uniform(2, 5): pdf(3.5)={u.pdf(3.5):.4f}, P(2.5<=X<=4.0)={u.cdf(4.0)-u.cdf(2.5):.4f}")

def listing_04_05():
    """Chapter 04, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    hn = stats.halfnorm(loc=0.0, scale=0.5)
    gam = stats.gamma(a=6.0, scale=1.0 / 2.0)  # Gamma(alpha_g=6, beta_g=2)
    print(f"HalfNormal(0.5)  -> median={hn.median():.3f}, 95th pct={hn.ppf(0.95):.3f}")
    print(f"Gamma(6, rate=2) -> mean={gam.mean():.3f}, sd={gam.std():.3f}, 95%={np.round(gam.ppf([0.025, 0.975]), 3)}")

    rng = np.random.default_rng(7)
    clean = stats.lognorm(s=0.30, scale=np.exp(5.7)).rvs(size=49, random_state=rng)
    lapsed = np.append(clean, 2200.0)
    print(f"\nClean (n=49)     -> Normal({clean.mean():.1f}, {clean.std(ddof=1):.1f}) | LogNormal med={np.exp(np.log(clean).mean()):.1f}")
    print(f"With 1 lapse(50) -> Normal({lapsed.mean():.1f}, {lapsed.std(ddof=1):.1f}) | LogNormal med={np.exp(np.log(lapsed).mean()):.1f}")
    print(f"Normal P(RT < 0) after 1 lapse = {stats.norm.cdf(0, lapsed.mean(), lapsed.std(ddof=1)):.4f} (12.92% impossible!)")

def listing_04_06():
    """Chapter 04, Code Listing 6."""
    import numpy as np
    from scipy import stats
    rt_draws = stats.lognorm(s=0.4, loc=5.5).rvs(size=1000)
    p_int = stats.norm.pdf(400, loc=300, scale=2500) - stats.norm.pdf(200, loc=300, scale=2500)
    print(np.median(rt_draws), p_int)

def listing_04_07():
    """Chapter 04, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    rt_draws = stats.lognorm(s=0.4, scale=np.exp(5.5)).rvs(size=1000, random_state=rng)
    p_int = stats.norm.cdf(400, loc=300, scale=50) - stats.norm.cdf(200, loc=300, scale=50)
    print(f"Median RT = {np.median(rt_draws):.2f} ms, P(200 <= X <= 400) = {p_int:.4f}")

def listing_04_08():
    """Chapter 04, Code Listing 8."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(42)

    # 1. Midpoint Riemann convergence for Normal(300, 50) on [250, 350]
    mu_ms, sd_ms = 300.0, 50.0
    exact_prob = stats.norm.cdf(350.0, mu_ms, sd_ms) - stats.norm.cdf(250.0, mu_ms, sd_ms)

    rows = []
    for n_strips in [2, 4, 10, 50, 500]:
        edges = np.linspace(250.0, 350.0, n_strips + 1)
        dx = (350.0 - 250.0) / n_strips
        mids = 0.5 * (edges[:-1] + edges[1:])
        approx = np.sum(stats.norm.pdf(mids, mu_ms, sd_ms) * dx)
        rows.append({
            "N_strips": n_strips,
            "dx_ms": dx,
            "Riemann_Area": round(approx, 6),
            "Abs_Error": f"{abs(approx - exact_prob):.2e}",
        })

    print("--- Lab 4.1A: Midpoint Riemann Convergence ---")
    print(f"Exact CDF probability P(250 <= X <= 350) = {exact_prob:.6f}")
    print(pd.DataFrame(rows).to_string(index=False))

    # 2. Density > 1 on narrow supports + Unit-Conversion Jacobian Check
    u_narrow = stats.uniform(loc=0.40, scale=0.20)  # support [0.40, 0.60]
    y_sec_peak = stats.norm.pdf(0.400, loc=0.400, scale=0.050)
    y_ms_peak = stats.norm.pdf(400.0, loc=400.0, scale=50.0)

    print("\n--- Lab 4.1B: Density > 1 & Unit-Scale Invariance ---")
    print(f"Uniform(0.40, 0.60) density f(0.50) = {u_narrow.pdf(0.50):.2f} (> 1!), total area = {u_narrow.pdf(0.50) * 0.20:.2f}")
    print(f"Normal(0.400s, 0.050s) peak density = {y_sec_peak:.6f} per second")
    print(f"Normal(400ms, 50ms)   peak density  = {y_ms_peak:.6f} per millisecond")
    print(f"Ratio f_sec / f_ms = {y_sec_peak / y_ms_peak:.1f} (exact Jacobian |dy_ms / dy_sec| = 1000.0)")

    # 3. Log-Likelihood Jacobian Verification: LogNormal(y) vs Normal(ln y) - sum(ln y)
    rt_sample = stats.lognorm(s=0.30, scale=np.exp(6.0)).rvs(size=200, random_state=rng)
    mu_hat = np.mean(np.log(rt_sample))
    sd_hat = np.std(np.log(rt_sample), ddof=0)

    ll_lognorm_direct = np.sum(stats.lognorm.logpdf(rt_sample, s=sd_hat, scale=np.exp(mu_hat)))
    ll_norm_on_log_raw = np.sum(stats.norm.logpdf(np.log(rt_sample), loc=mu_hat, scale=sd_hat))
    jacobian_term = -np.sum(np.log(rt_sample))

    print("\n--- Lab 4.1C: Why You Cannot Drop the Jacobian ---")
    print(f"Naive Normal log-lik on ln(y) [WRONG scale]: {ll_norm_on_log_raw:.4f}")
    print(f"Jacobian adjustment -sum(ln y)             : {jacobian_term:.4f}")
    print(f"Adjusted Normal(ln y) - sum(ln y)          : {ll_norm_on_log_raw + jacobian_term:.4f}")
    print(f"Exact LogNormal log-lik on y               : {ll_lognorm_direct:.4f}")
    print(f"Difference (must be ~0)                    : {abs((ll_norm_on_log_raw + jacobian_term) - ll_lognorm_direct):.2e}")

def listing_04_09():
    """Chapter 04, Code Listing 9."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(42)
    n_trials = 50_000

    # Generative Physics 1: 5 additive stages around 400 ms (each stage adds Normal(0, 35) ms)
    rt_additive = 400.0 + rng.normal(0.0, 35.0, size=(n_trials, 5)).sum(axis=1)

    # Generative Physics 2: 5 multiplicative stages around 400 ms (each scales by exp(Normal(0, 0.14)))
    log_stages = rng.normal(0.0, 0.14, size=(n_trials, 5)).sum(axis=1)
    rt_multiplicative = 400.0 * np.exp(log_stages)

    # Fit Normal and LogNormal to the multiplicative RTs via MLE
    m_norm, s_norm = stats.norm.fit(rt_multiplicative)
    # CRITICAL: floc=0 pins support strictly to (0, inf), matching Bayesian LogNormal(mu, sigma)
    s_ln, loc_ln, scale_ln = stats.lognorm.fit(rt_multiplicative, floc=0)
    mu_ln = np.log(scale_ln)

    dist_norm_fit = stats.norm(loc=m_norm, scale=s_norm)
    dist_ln_fit = stats.lognorm(s=s_ln, scale=scale_ln)

    summary = pd.DataFrame([
        {
            "Model / Process": "Empirical Additive (5 stages)",
            "Mean_ms": np.mean(rt_additive),
            "Median_ms": np.median(rt_additive),
            "SD_ms": np.std(rt_additive),
            "Skewness": stats.skew(rt_additive),
            "P(RT < 0)": np.mean(rt_additive < 0),
            "P(RT < 150)": np.mean(rt_additive < 150),
            "P(RT > 800)": np.mean(rt_additive > 800),
        },
        {
            "Model / Process": "Empirical Multiplicative (5 stages)",
            "Mean_ms": np.mean(rt_multiplicative),
            "Median_ms": np.median(rt_multiplicative),
            "SD_ms": np.std(rt_multiplicative),
            "Skewness": stats.skew(rt_multiplicative),
            "P(RT < 0)": np.mean(rt_multiplicative < 0),
            "P(RT < 150)": np.mean(rt_multiplicative < 150),
            "P(RT > 800)": np.mean(rt_multiplicative > 800),
        },
        {
            "Model / Process": f"Normal Fit ({m_norm:.1f}, {s_norm:.1f})",
            "Mean_ms": dist_norm_fit.mean(),
            "Median_ms": dist_norm_fit.median(),
            "SD_ms": dist_norm_fit.std(),
            "Skewness": 0.0,
            "P(RT < 0)": dist_norm_fit.cdf(0),
            "P(RT < 150)": dist_norm_fit.cdf(150),
            "P(RT > 800)": 1.0 - dist_norm_fit.cdf(800),
        },
        {
            "Model / Process": f"LogNormal Fit (mu={mu_ln:.3f}, s={s_ln:.3f})",
            "Mean_ms": dist_ln_fit.mean(),
            "Median_ms": dist_ln_fit.median(),
            "SD_ms": dist_ln_fit.std(),
            "Skewness": float(dist_ln_fit.stats(moments="s")),
            "P(RT < 0)": dist_ln_fit.cdf(0),
            "P(RT < 150)": dist_ln_fit.cdf(150),
            "P(RT > 800)": 1.0 - dist_ln_fit.cdf(800),
        },
    ])

    print("--- Lab 4.2: Additive vs. Multiplicative RT Physics ---")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    ll_norm = np.sum(dist_norm_fit.logpdf(rt_multiplicative))
    ll_ln = np.sum(dist_ln_fit.logpdf(rt_multiplicative))
    print(f"\nLog-likelihood on 50,000 multiplicative RTs:")
    print(f"  Normal fit    : {ll_norm:,.1f}")
    print(f"  LogNormal fit : {ll_ln:,.1f}")
    print(f"  Advantage (LogNormal - Normal): {ll_ln - ll_norm:+,.1f} nats")

    # Diagnostic figure (render cleanly in non-interactive environments)
    fig, ax = plt.subplots(figsize=(8, 4))
    grid = np.linspace(-50, 1100, 600)
    ax.hist(rt_multiplicative, bins=90, range=(0, 1100), density=True, alpha=0.35, label="Multiplicative RTs")
    ax.plot(grid, dist_norm_fit.pdf(grid), lw=2, ls="--", label="Normal Fit (leaks < 0 ms)")
    ax.plot(grid, dist_ln_fit.pdf(grid), lw=2, label="LogNormal Fit (strictly > 0 ms)")
    ax.axvline(0, color="crimson", ls=":", lw=1.5, label="Physical 0 ms wall")
    ax.set_xlabel("Reaction Time (ms)")
    ax.set_ylabel("Probability Density (per ms)")
    ax.legend()
    plt.close(fig)
    print("Diagnostic plot rendered cleanly via matplotlib.")

def listing_04_10():
    """Chapter 04, Code Listing 10."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy import stats

    rng = np.random.default_rng(42)

    # Part 1: Canonical Beta(a, b) Shape & Concentration Table
    specs = [
        (0.5, 0.5, "Jeffreys U-shape"),
        (1.0, 1.0, "Flat Uniform"),
        (2.0, 2.0, "Weakly Regularizing Arch"),
        (8.0, 2.0, "High-Accuracy Skew"),
        (20.0, 20.0, "Strong Chance-Level"),
        (1.0, 5.0, "Boundary Pile-Up at 0"),
    ]
    beta_rows = []
    for a, b, label in specs:
        d = stats.beta(a, b)
        draws = d.rvs(size=20_000, random_state=rng)
        beta_rows.append({
            "Prior": f"Beta({a:g}, {b:g})",
            "Role": label,
            "Kappa": a + b,
            "Exact_Mean": round(d.mean(), 4),
            "MC_Mean": round(float(np.mean(draws)), 4),
            "Exact_SD": round(d.std(), 4),
            "ETI_95_Low": round(d.ppf(0.025), 3),
            "ETI_95_High": round(d.ppf(0.975), 3),
            "PDF_at_0.001": round(float(d.pdf(0.001)), 3),
        })

    print("--- Lab 4.3A: Canonical Beta(a, b) Shape Audit ---")
    print(pd.DataFrame(beta_rows).to_string(index=False))

    # Part 2: Support-Violation Audit across 3 Behavioral Datasets
    n = 300
    ds_rt = stats.lognorm(s=0.45, scale=np.exp(5.8)).rvs(size=n, random_state=rng)
    ds_prop = stats.beta(18.0, 2.0).rvs(size=n, random_state=rng)
    ds_zdiff = stats.norm(loc=-0.35, scale=1.15).rvs(size=n, random_state=rng)

    audit_rows = []
    # 1) RT dataset
    m_rt, s_rt = stats.norm.fit(ds_rt)
    s_ln, _, sc_ln = stats.lognorm.fit(ds_rt, floc=0)
    audit_rows.append({
        "Dataset": "Stroop RTs (0, inf)",
        "Normal_LL": round(np.sum(stats.norm.logpdf(ds_rt, m_rt, s_rt)), 1),
        "Matched_LL": round(np.sum(stats.lognorm.logpdf(ds_rt, s=s_ln, scale=sc_ln)), 1),
        "Matched_Family": "LogNormal",
        "Normal_Leakage_%": round(100.0 * stats.norm.cdf(0.0, m_rt, s_rt), 2),
    })

    # 2) Bounded Proportion dataset
    m_pr, s_pr = stats.norm.fit(ds_prop)
    a_b, b_b, _, _ = stats.beta.fit(ds_prop, floc=0, fscale=1)
    leak_prop = stats.norm.cdf(0.0, m_pr, s_pr) + (1.0 - stats.norm.cdf(1.0, m_pr, s_pr))
    audit_rows.append({
        "Dataset": "CBT Remission (0, 1)",
        "Normal_LL": round(np.sum(stats.norm.logpdf(ds_prop, m_pr, s_pr)), 1),
        "Matched_LL": round(np.sum(stats.beta.logpdf(ds_prop, a_b, b_b)), 1),
        "Matched_Family": "Beta",
        "Normal_Leakage_%": round(100.0 * leak_prop, 2),
    })

    # 3) Unbounded Z-difference dataset
    m_z, s_z = stats.norm.fit(ds_zdiff)
    audit_rows.append({
        "Dataset": "Z-Score Diffs (-inf, inf)",
        "Normal_LL": round(np.sum(stats.norm.logpdf(ds_zdiff, m_z, s_z)), 1),
        "Matched_LL": round(np.sum(stats.norm.logpdf(ds_zdiff, m_z, s_z)), 1),
        "Matched_Family": "Normal",
        "Normal_Leakage_%": 0.00,
    })

    print("\n--- Lab 4.3B: Support-Violation & Likelihood Audit ---")
    print(pd.DataFrame(audit_rows).to_string(index=False))

    # Part 3: Exact-Boundary Explosion Demo on Beta
    print("\n--- Lab 4.3C: Beta Boundary Edge Case (Exact 0 or 1) ---")
    for x_val in [0.99, 0.9999, 1.0]:
        print(f"  Beta(18, 2) logpdf({x_val:<6}) = {stats.beta.logpdf(x_val, 18, 2)}")
    for x_val in [0.01, 0.0001, 0.0]:
        print(f"  Beta(0.5, 0.5) pdf({x_val:<6}) = {stats.beta.pdf(x_val, 0.5, 0.5)}")

def listing_04_11():
    """Chapter 04, Code Listing 11."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)

    # Fix 1: scale = exp(mu), loc = 0 (default)
    rt_draws = stats.lognorm(s=0.25, scale=np.exp(6.0)).rvs(size=5000, random_state=rng)

    # Fix 2: scale = upper - lower = 600.0
    u_pdf_500 = stats.uniform(loc=200.0, scale=800.0 - 200.0).pdf(500.0)

    # Fix 3: scale = 1 / beta_rate = 2.0
    g_mean = stats.gamma(a=2.0, scale=1.0 / 0.5).mean()

    # Fix 4: Include exact Jacobian -sum(ln y) for fair comparison on raw RT scale
    m_n, s_n = stats.norm.fit(rt_draws)
    m_l, s_l = np.mean(np.log(rt_draws)), np.std(np.log(rt_draws), ddof=0)
    ll_normal = np.sum(stats.norm.logpdf(rt_draws, loc=m_n, scale=s_n))
    ll_lognormal = (
        np.sum(stats.norm.logpdf(np.log(rt_draws), loc=m_l, scale=s_l))
        - np.sum(np.log(rt_draws))
    )

    print(f"LogNormal sample median = {np.median(rt_draws):.2f} ms (theoretical exp(6.0) = {np.exp(6.0):.2f} ms)")
    print(f"Uniform(200, 800) pdf(500) = {u_pdf_500:.6f} (exact 1/600 = {1/600:.6f})")
    print(f"Gamma(alpha=2, rate=0.5) mean = {g_mean:.2f} (exact alpha/beta = 4.00)")
    print(f"Fair LL comparison -> Normal: {ll_normal:.1f} vs. LogNormal: {ll_lognormal:.1f} (Delta = {ll_lognormal - ll_normal:+.1f})")

if __name__ == "__main__":
    print("Chapter 04: Continuous Probability Models (Normal, LogNormal, Beta) — 11 verified Python listings available.")
    print("Available functions:", ['listing_04_01', 'listing_04_02', 'listing_04_03', 'listing_04_04', 'listing_04_05', 'listing_04_06', 'listing_04_07', 'listing_04_08', 'listing_04_09', 'listing_04_10', 'listing_04_11'])
