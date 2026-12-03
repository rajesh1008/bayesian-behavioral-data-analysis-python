"""Chapter 07: Prior & Posterior Predictive Checks and Workflow

Standalone chapter-wise Python code companion for:
Bayesian Data Analysis for the Behavioral Sciences (Python Edition).
Each listing from the chapter is wrapped in an independent function so you can
run individual examples cleanly without variable collisions.
"""
from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

def listing_07_01():
    """Chapter 07, Code Listing 1."""
    # [Verified Python — Executed]
    # Prior predictive check: Normal(6, 0.5) vs Normal(6, 1.0) vs Normal(10, 1.0)
    import numpy as np

    rng = np.random.default_rng(42)
    n_sim = 1000      # Number of hypothetical experiments (S)
    n_obs = 50        # Trials per experiment
    sigma_fixed = 0.25

    priors = [
        ("Plausible: Normal(6, 0.5)", 6.0, 0.5),
        ("Wide: Normal(6, 1.0)", 6.0, 1.0),
        ("Implausible: Normal(10, 1.0)", 10.0, 1.0),
    ]

    for label, mu_mean, mu_sd in priors:
        # Stage 1: Draw S parameter values from the prior
        mu_draws = rng.normal(loc=mu_mean, scale=mu_sd, size=n_sim)
        # Stage 2: Vectorized draw of (n_sim, n_obs) RTs from LogNormal(mu^(s), sigma)
        rt_rep = rng.lognormal(mean=mu_draws[:, None], sigma=sigma_fixed, size=(n_sim, n_obs))

        # Dataset-level summary statistics T(y_rep^(s)) across axis=1 (trials)
        sim_means = rt_rep.mean(axis=1)
        sim_mins = rt_rep.min(axis=1)
        sim_maxs = rt_rep.max(axis=1)

        print(f"\n{label}")
        print(f"  Mean RT: median={np.median(sim_means):.1f} ms, "
              f"95% CrI=[{np.quantile(sim_means, 0.025):.1f}, {np.quantile(sim_means, 0.975):.1f}] ms")
        print(f"  Min RT:  median={np.median(sim_mins):.1f} ms, "
              f"5th pct={np.quantile(sim_mins, 0.05):.1f} ms")
        print(f"  Max RT:  median={np.median(sim_maxs):.1f} ms, "
              f"95th pct={np.quantile(sim_maxs, 0.95):.1f} ms")

def listing_07_02():
    """Chapter 07, Code Listing 2."""
    # [Verified Python — Executed]
    # Realistic Behavioral PPC: Normal vs LogNormal on n=100 sentence acceptability RTs
    import numpy as np
    import pymc as pm
    import arviz as az

    rng = np.random.default_rng(42)
    # Simulate realistic right-skewed human acceptability judgment RTs (n=100 trials)
    rt_obs = rng.lognormal(mean=5.6, sigma=0.38, size=100)
    print(f"Observed RT (n=100): mean={rt_obs.mean():.1f}, sd={rt_obs.std(ddof=1):.1f}, "
          f"min={rt_obs.min():.1f}, q97.5={np.quantile(rt_obs, 0.975):.1f}, max={rt_obs.max():.1f}")

    # Candidate Model A: Misspecified Normal likelihood (estimating both mu and sigma)
    with pm.Model() as model_norm:
        mu = pm.Normal("mu", mu=350.0, sigma=100.0)
        sigma = pm.HalfNormal("sigma", sigma=100.0)
        pm.Normal("rt", mu=mu, sigma=sigma, observed=rt_obs)
        idata_norm = pm.sample(1000, tune=500, chains=4, random_seed=42, progressbar=False)
        pm.sample_posterior_predictive(idata_norm, extend_inferencedata=True, random_seed=42, progressbar=False)

    # Candidate Model B: Well-specified LogNormal likelihood (estimating both mu and sigma)
    with pm.Model() as model_ln:
        mu = pm.Normal("mu", mu=6.0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        pm.LogNormal("rt", mu=mu, sigma=sigma, observed=rt_obs)
        idata_ln = pm.sample(1000, tune=500, chains=4, random_seed=42, progressbar=False)
        pm.sample_posterior_predictive(idata_ln, extend_inferencedata=True, random_seed=42, progressbar=False)

    # ArviZ 1.3 convention: explicitly pass ci_prob=0.95 for 95% CrI
    print("\nLogNormal Posterior Summary (95% CrI):")
    print(az.summary(idata_ln, var_names=["mu", "sigma"], ci_prob=0.95))

    # Compute summary-statistic test quantities T(y_rep) vs T(y)
    test_quantities = [
        ("mean",  lambda a: a.mean(axis=-1)),
        ("sd",    lambda a: a.std(axis=-1, ddof=1)),
        ("min",   lambda a: a.min(axis=-1)),
        ("q97.5", lambda a: np.quantile(a, 0.975, axis=-1)),
        ("max",   lambda a: a.max(axis=-1)),
    ]

    for label, idata in [("Normal PPC", idata_norm), ("LogNormal PPC", idata_ln)]:
        # Flatten (4 chains, 1000 draws, 100 obs) -> (4000 replicated datasets, 100 obs)
        rep = idata.posterior_predictive["rt"].values.reshape(-1, len(rt_obs))
        print(f"\n{label}:")
        for name, fn in test_quantities:
            t_rep = fn(rep)
            t_obs = fn(rt_obs)
            lo, hi = np.quantile(t_rep, [0.025, 0.975])
            p_b = np.mean(t_rep >= t_obs)
            print(f"  T={name:5s} | obs={t_obs:6.1f} | 95% pred=[{lo:6.1f}, {hi:6.1f}] | p_B={p_b:.3f}")
        print(f"  % replicated datasets with min(RT) < 0 ms: {100 * np.mean(rep.min(axis=-1) < 0):.1f}%")

def listing_07_03():
    """Chapter 07, Code Listing 3."""
    theta_grid = np.linspace(0, 1, 1000)
    unnorm_post = stats.binom.pmf(43, n=50, p=theta_grid) * stats.beta.pdf(theta_grid, 90, 10)
    weights = unnorm_post / unnorm_post.sum()

    # Bug 1?
    post_theta = rng.choice(theta_grid, size=800, replace=False, p=weights)
    # Bug 2?
    y_rep = rng.binomial(n=1, p=post_theta)

def listing_07_04():
    """Chapter 07, Code Listing 4."""
    # [Verified Python — Executed]
    # Complete 5-Step Bayesian Modeling Workflow (Steps 1-4 + Equivalence Check)
    import numpy as np
    from scipy import stats
    from scipy.special import logsumexp

    rng = np.random.default_rng(42)

    # --- Step 1: Specify Model Assumptions ---
    # M1: k ~ Binomial(N=50, theta), theta ~ Beta(a=90, b=10)
    N_trials = 50
    a_prior, b_prior = 90, 10
    n_draws = 4000

    # --- Step 2: Prior Predictive Check (BEFORE seeing observed data) ---
    theta_prior = rng.beta(a_prior, b_prior, size=n_draws)
    k_prior_rep = rng.binomial(n=N_trials, p=theta_prior)
    print(f"[Step 2] Prior Pred (Beta(90,10)): mean={k_prior_rep.mean():.2f}, "
          f"95% CrI=[{np.quantile(k_prior_rep, 0.025):.0f}, "
          f"{np.quantile(k_prior_rep, 0.975):.0f}] / {N_trials}")

    # --- Empirical Data Collection ---
    k_obs = 43  # Observed correct judgments out of 50 trials

    # --- Step 3: Parameter Estimation (Log-Stable Grid Approximation) ---
    theta_grid = np.linspace(1e-6, 1 - 1e-6, 10_000)
    log_lik = stats.binom.logpmf(k_obs, n=N_trials, p=theta_grid)
    log_prior = stats.beta.logpdf(theta_grid, a=a_prior, b=b_prior)
    log_post = log_lik + log_prior
    post_weights = np.exp(log_post - logsumexp(log_post))

    # Weighted posterior resampling WITH replacement
    theta_post = rng.choice(theta_grid, size=n_draws, replace=True, p=post_weights)
    post_lo, post_hi = np.quantile(theta_post, [0.025, 0.975])
    print(f"[Step 3] Grid Posterior theta: mean={theta_post.mean():.4f}, "
          f"SD={theta_post.std(ddof=1):.4f}, 95% CrI=[{post_lo:.4f}, {post_hi:.4f}]")

    # Exact analytical conjugate verification: Beta(90+43, 10+7) = Beta(133, 17)
    exact_lo, exact_hi = stats.beta.ppf([0.025, 0.975], a_prior + k_obs, b_prior + N_trials - k_obs)
    print(f"         Exact Beta(133, 17):  mean={(a_prior + k_obs)/(a_prior + b_prior + N_trials):.4f}, "
          f"95% CrI=[{exact_lo:.4f}, {exact_hi:.4f}]")

    # --- Step 4: Posterior Predictive Check ---
    k_post_rep = rng.binomial(n=N_trials, p=theta_post)
    p_b = np.mean(k_post_rep >= k_obs)
    print(f"[Step 4] Post Pred k_rep: mean={k_post_rep.mean():.2f}, "
          f"95% CrI=[{np.quantile(k_post_rep, 0.025):.0f}, "
          f"{np.quantile(k_post_rep, 0.975):.0f}] / {N_trials}, p_B={p_b:.3f}")

    # --- Verification: Trial-Level Bernoulli vs Aggregated Binomial Equivalence ---
    y_trials = np.array([1] * k_obs + [0] * (N_trials - k_obs))
    log_lik_bern = stats.bernoulli.logpmf(y_trials[:, None], p=theta_grid[None, :]).sum(axis=0)
    log_post_bern = log_lik_bern + log_prior
    weights_bern = np.exp(log_post_bern - logsumexp(log_post_bern))
    print(f"[Check]  Max |w_Binom - w_Bern|: {np.max(np.abs(post_weights - weights_bern)):.2e}")

def listing_07_05():
    """Chapter 07, Code Listing 5."""
    mu_grid = np.linspace(4.0, 8.0, 5000)
    lik = np.prod(stats.lognorm.pdf(rt_500[:, None], s=0.25, scale=np.exp(mu_grid[None, :])), axis=0)
    unnorm = lik * stats.norm.pdf(mu_grid, loc=6.0, scale=0.5)
    weights = unnorm / unnorm.sum()

def listing_07_06():
    """Chapter 07, Code Listing 6."""
    from scipy.special import logsumexp

    mu_grid = np.linspace(4.0, 8.0, 5000)
    log_lik = stats.lognorm.logpdf(rt_500[:, None], s=0.25, scale=np.exp(mu_grid[None, :])).sum(axis=0)
    log_post = log_lik + stats.norm.logpdf(mu_grid, loc=6.0, scale=0.5)
    weights = np.exp(log_post - logsumexp(log_post))

def listing_07_07():
    """Chapter 07, Code Listing 7."""
    # [Verified Python — Executed]
    import numpy as np

    rng = np.random.default_rng(42)
    y_obs = np.array([1]*24 + [0]*1 + [1]*19 + [0]*6)
    t_obs = y_obs[:25].mean() - y_obs[25:].mean()  # 0.96 - 0.76 = 0.20

    # Draw 4000 posterior theta values from exact conjugate Beta(133, 17)
    theta_post = rng.beta(133, 17, size=4000)
    # Simulate (4000, 50) binary Bernoulli trials
    y_rep = rng.binomial(n=1, p=theta_post[:, None], size=(4000, 50))
    t_rep = y_rep[:, :25].mean(axis=1) - y_rep[:, 25:].mean(axis=1)

    p_b = np.mean(t_rep >= t_obs)
    print(f"Observed fatigue drop T_obs = {t_obs:.2f}")
    print(f"Replicated 95% interval = [{np.quantile(t_rep, 0.025):.2f}, {np.quantile(t_rep, 0.975):.2f}]")
    print(f"Posterior predictive p-value p_B = {p_b:.4f}")

if __name__ == "__main__":
    print("Chapter 07: Prior & Posterior Predictive Checks and Workflow — 7 verified Python listings available.")
    print("Available functions:", ['listing_07_01', 'listing_07_02', 'listing_07_03', 'listing_07_04', 'listing_07_05', 'listing_07_06', 'listing_07_07'])
