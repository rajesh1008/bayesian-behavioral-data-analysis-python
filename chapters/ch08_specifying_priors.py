"""Chapter 08: The Art and Science of Specifying Priors

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_08_01():
    """Chapter 08, Code Listing 1."""
    # [Verified Python — Executed]
    import numpy as np

    rng = np.random.default_rng(42)

    print("=== 1. Logit-Scale Priors Mapped to Accuracy Probability p ===")
    for sd in [1.5, 5.0, 10.0]:
        alpha = rng.normal(0.0, sd, size=100_000)
        p = 1.0 / (1.0 + np.exp(-alpha))
        extreme = np.mean((p < 0.05) | (p > 0.95))
        moderate = np.mean((p >= 0.25) & (p <= 0.75))
        print(f"Normal(0, {sd:>4.1f}) -> P(extreme <5% or >95%) = {extreme:.3f}, "
              f"P(25% <= p <= 75%) = {moderate:.3f}")

    print("\n=== 2. LogNormal-Scale Priors Mapped to Median RT exp(mu) ===")
    for label, mu0, sd0 in [
        ("Calibrated  Normal(6, 0.5)", 6.0, 0.5),
        ("Mismatched  Normal(10, 1.0)", 10.0, 1.0),
    ]:
        mu_draws = rng.normal(mu0, sd0, size=50_000)
        med_rt = np.exp(mu_draws)
        q05, q50, q95 = np.quantile(med_rt, [0.05, 0.50, 0.95])
        plausible = np.mean((med_rt >= 100) & (med_rt <= 1000))
        print(f"{label}: median = {q50:7.1f} ms, 90% = [{q05:6.1f}, {q95:8.1f}] ms, "
              f"P(100-1000 ms) = {plausible:.3f}")

    print(f"Raw-scale blunder Normal(300, 50): exp(300) = {np.exp(300):.2e} ms "
          f"(age of universe ~ 4.35e+20 ms)")

def listing_08_02():
    """Chapter 08, Code Listing 2."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    import pymc as pm
    import arviz as az

    # 1. Fixed-effect inverse-variance precision pooling (exact closed form)
    studies = pd.DataFrame({
        "study": ["Study A (small)", "Study B (small)", "Study C (large)", "Study D (mod)"],
        "n":     [18, 22, 160, 65],
        "y_bar": [-5.0, 55.0, 32.0, 38.0],
        "se":    [18.0, 22.0, 6.0, 10.0],
    })

    kappa_0 = 1.0 / (100.0 ** 2)  # Weakly informative baseline Normal(0, 100)
    precisions = 1.0 / (studies["se"].to_numpy() ** 2)
    studies["precision"] = np.round(precisions, 5)
    studies["weight_pct"] = np.round(100.0 * precisions / np.sum(precisions), 2)

    kappa_post = kappa_0 + np.sum(precisions)
    mu_fe = np.sum(precisions * studies["y_bar"].to_numpy()) / kappa_post
    sd_fe = np.sqrt(1.0 / kappa_post)

    print(studies.to_string(index=False))
    print(f"\nFixed-Effect Posterior: mean = {mu_fe:.2f} ms, SD = {sd_fe:.2f} ms, "
          f"95% CrI = [{mu_fe - 1.96*sd_fe:.2f}, {mu_fe + 1.96*sd_fe:.2f}] ms")

    # 2. Hierarchical random-effects meta-analysis in PyMC 6.4
    y_obs = studies["y_bar"].to_numpy()
    se_obs = studies["se"].to_numpy()

    with pm.Model() as meta_model:
        mu = pm.Normal("mu", mu=0.0, sigma=50.0)
        tau = pm.HalfNormal("tau", sigma=20.0)
        # Non-centered parameterization avoids funnel geometry as tau -> 0
        z = pm.Normal("z", mu=0.0, sigma=1.0, shape=len(y_obs))
        theta = pm.Deterministic("theta", mu + tau * z)
        y = pm.Normal("y", mu=theta, sigma=se_obs, observed=y_obs)

        # Predictive prior for a brand-new study #5
        z_new = pm.Normal("z_new", mu=0.0, sigma=1.0)
        theta_new = pm.Deterministic("theta_new", mu + tau * z_new)

        idata = pm.sample(
            draws=1000, tune=1500, chains=4, cores=1,
            target_accept=0.99, random_seed=42, progressbar=False
        )

    print("\nDivergences:", int(idata.sample_stats["diverging"].sum()))
    print(az.summary(idata, var_names=["mu", "tau", "theta_new"], ci_prob=0.95))

def listing_08_03():
    """Chapter 08, Code Listing 3."""
    # [Verified Python — Executed]
    import numpy as np
    import pandas as pd
    from scipy import stats

    beta_grid = np.linspace(-100.0, 120.0, 22_001)
    db = beta_grid[1] - beta_grid[0]

    def run_sensitivity_audit(y_bar: float, se: float) -> pd.DataFrame:
        priors = {
            "Uninformative / Flat: Normal(0, 100)":        stats.norm.pdf(beta_grid, 0.0, 100.0),
            "Weakly Informative / Skeptic: Normal(0, 30)": stats.norm.pdf(beta_grid, 0.0, 30.0),
            "Literature / Theory: Normal(35, 12)":         stats.norm.pdf(beta_grid, 35.0, 12.0),
            "Adversarial Opponent: Normal(-15, 12)":       stats.norm.pdf(beta_grid, -15.0, 12.0),
            "Positive Skeptic (L25): Normal+(0, 20)":      np.where(
                beta_grid >= 0.0, 2.0 * stats.norm.pdf(beta_grid, 0.0, 20.0), 0.0
            ),
        }
        likelihood = stats.norm.pdf(y_bar, loc=beta_grid, scale=se)

        rows = []
        for name, prior_pdf in priors.items():
            unnorm = likelihood * prior_pdf
            post = unnorm / (np.sum(unnorm) * db)
            post_mean = np.sum(beta_grid * post) * db
            post_sd = np.sqrt(np.sum(((beta_grid - post_mean) ** 2) * post) * db)
            cdf = np.cumsum(post) * db
            q025, q975 = np.interp([0.025, 0.975], cdf, beta_grid)
            prob_pos = np.sum(post[beta_grid > 0.0]) * db
            rows.append({
                "Prior Strategy": name,
                "Mean": round(post_mean, 2),
                "SD": round(post_sd, 2),
                "95% CrI": f"[{q025:.2f}, {q975:.2f}]",
                "P(beta>0|y)": round(prob_pos, 4),
            })
        return pd.DataFrame(rows)

    print("=== Moderate Sample: n = 40 (y_bar = 22.0 ms, SE = 9.0 ms) ===")
    print(run_sensitivity_audit(22.0, 9.0).to_string(index=False))

    print("\n=== High-Powered Sample: n = 400 (y_bar = 22.0 ms, SE = 2.85 ms) ===")
    print(run_sensitivity_audit(22.0, 2.85).to_string(index=False))

def listing_08_04():
    """Chapter 08, Code Listing 4."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    beta_grid = np.linspace(-20.0, 60.0, 16_001)
    db = beta_grid[1] - beta_grid[0]
    likelihood = stats.norm.pdf(32.0, loc=beta_grid, scale=3.0)

    # Trap: hard Uniform(0, 20) prior (zero density above 20 ms!)
    p_hard = np.where((beta_grid >= 0.0) & (beta_grid <= 20.0), 1.0 / 20.0, 0.0)
    post_hard = (likelihood * p_hard) / (np.sum(likelihood * p_hard) * db)
    mean_hard = np.sum(beta_grid * post_hard) * db
    q025_h, q975_h = np.interp([0.025, 0.975], np.cumsum(post_hard) * db, beta_grid)

    # Remedy: soft Normal(10, 5) prior (same ~95% prior interval [0, 20] ms)
    p_soft = stats.norm.pdf(beta_grid, loc=10.0, scale=5.0)
    post_soft = (likelihood * p_soft) / (np.sum(likelihood * p_soft) * db)
    mean_soft = np.sum(beta_grid * post_soft) * db
    q025_s, q975_s = np.interp([0.025, 0.975], np.cumsum(post_soft) * db, beta_grid)

    print(f"Hard Uniform(0, 20) -> Post Mean = {mean_hard:.2f} ms, 95% CrI = [{q025_h:.2f}, {q975_h:.2f}] ms")
    print(f"Soft Normal(10, 5)  -> Post Mean = {mean_soft:.2f} ms, 95% CrI = [{q025_s:.2f}, {q975_s:.2f}] ms")

def listing_08_05():
    """Chapter 08, Code Listing 5."""
    # [Verified Python — Executed]
    import numpy as np
    from scipy import stats

    y_bar, se = 18.0, 10.0
    prec_data = 1.0 / (se ** 2)

    for label, mu0, sd0 in [
        ("Enthusiast Normal(30, 10)", 30.0, 10.0),
        ("Skeptic    Normal(0,  10)",  0.0, 10.0),
    ]:
        prec_prior = 1.0 / (sd0 ** 2)
        post_prec = prec_prior + prec_data
        post_mean = (prec_prior * mu0 + prec_data * y_bar) / post_prec
        post_sd = np.sqrt(1.0 / post_prec)
        prob_pos = 1.0 - stats.norm.cdf(0.0, loc=post_mean, scale=post_sd)
        print(f"{label} -> mean = {post_mean:5.2f} ms, SD = {post_sd:.2f} ms, P(beta > 0 | y) = {prob_pos:.4f}")

def listing_08_06():
    """Chapter 08, Code Listing 6."""
    import numpy as np
    rng = np.random.default_rng(42)
    mu = rng.normal(400, 50, size=5000)      # Bug 1
    sigma = rng.normal(0.25, 0.15, size=5000) # Bug 2
    rt_pred = np.exp(rng.normal(mu, sigma))

def listing_08_07():
    """Chapter 08, Code Listing 7."""
    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(42)
    mu = rng.normal(6.0, 0.5, size=5000)
    sigma = stats.halfnorm.rvs(scale=0.3, size=5000, random_state=rng)
    rt_pred = np.exp(rng.normal(mu, sigma))
    print(f"Median RT = {np.median(rt_pred):.1f} ms, 90% = {np.quantile(rt_pred, [0.05, 0.95]).round(1)} ms")

if __name__ == "__main__":
    print("Chapter 08: The Art and Science of Specifying Priors — 7 verified Python listings available.")
    print("Available functions:", ['listing_08_01', 'listing_08_02', 'listing_08_03', 'listing_08_04', 'listing_08_05', 'listing_08_06', 'listing_08_07'])
